from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scapy.all import PcapReader

from rdpg.morphing import ReversibleMorpher
from rdpg.pcap_io import FlowTracker, get_transport_payload, iter_capture_paths


@dataclass
class DatasetBundle:
    clean_features: np.ndarray
    morphed_features: np.ndarray
    labels: np.ndarray
    label_names: list[str]
    counts_per_class: dict[str, int]
    sample_ids: list[str]
    payload_lengths: np.ndarray
    value_changed_bytes: np.ndarray
    position_changed_bytes: np.ndarray
    touched_bytes: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            clean_features=self.clean_features,
            morphed_features=self.morphed_features,
            labels=self.labels,
            label_names=np.array(self.label_names, dtype="<U128"),
            sample_ids=np.array(self.sample_ids, dtype="<U512"),
            payload_lengths=self.payload_lengths,
            value_changed_bytes=self.value_changed_bytes,
            position_changed_bytes=self.position_changed_bytes,
            touched_bytes=self.touched_bytes,
            counts_json=json.dumps(self.counts_per_class, ensure_ascii=False),
        )

    @classmethod
    def load(cls, path: Path) -> "DatasetBundle":
        data = np.load(path, allow_pickle=False)
        return cls(
            clean_features=data["clean_features"],
            morphed_features=data["morphed_features"],
            labels=data["labels"],
            label_names=data["label_names"].tolist(),
            counts_per_class=json.loads(str(data["counts_json"])),
            sample_ids=data["sample_ids"].tolist(),
            payload_lengths=data["payload_lengths"],
            value_changed_bytes=data["value_changed_bytes"],
            position_changed_bytes=data["position_changed_bytes"],
            touched_bytes=data["touched_bytes"],
        )


def payload_to_vector(payload: bytes, fixed_length: int) -> np.ndarray:
    if fixed_length <= 0:
        raise ValueError("fixed_length must be positive")

    array = np.frombuffer(payload[:fixed_length], dtype=np.uint8)
    if len(array) < fixed_length:
        padded = np.zeros(fixed_length, dtype=np.uint8)
        padded[: len(array)] = array
        array = padded
    return array.astype(np.float32) / 255.0


def build_packet_dataset(
    dataset_root: Path,
    morpher: ReversibleMorpher,
    fixed_length: int = 1500,
    min_payload_bytes: int = 1,
    max_packets_per_class: int = 2000,
) -> DatasetBundle:
    clean_vectors: list[np.ndarray] = []
    morphed_vectors: list[np.ndarray] = []
    labels: list[str] = []
    sample_ids: list[str] = []
    payload_lengths: list[int] = []
    value_changed_bytes: list[int] = []
    position_changed_bytes: list[int] = []
    touched_bytes: list[int] = []
    counts: Counter[str] = Counter()
    source_files: defaultdict[str, list[Path]] = defaultdict(list)

    for capture_path in iter_capture_paths(dataset_root):
        label = capture_path.stem
        source_files[label].append(capture_path)

    for label in sorted(source_files):
        taken = 0
        for capture_path in sorted(source_files[label]):
            if taken >= max_packets_per_class:
                break

            tracker = FlowTracker()
            with PcapReader(str(capture_path)) as reader:
                for packet_index, packet in enumerate(reader):
                    if taken >= max_packets_per_class:
                        break

                    payload = get_transport_payload(packet)
                    if payload is None or len(payload) < min_payload_bytes:
                        continue

                    ctx = tracker.next_context(packet)
                    if ctx is None:
                        continue

                    morphed, metadata = morpher.transform_with_metadata(payload, ctx)
                    clean_vectors.append(payload_to_vector(payload, fixed_length))
                    morphed_vectors.append(payload_to_vector(morphed, fixed_length))
                    labels.append(label)
                    sample_ids.append(f"{capture_path}:{packet_index}")
                    payload_lengths.append(metadata.payload_length)
                    value_changed_bytes.append(metadata.value_changed_bytes)
                    position_changed_bytes.append(metadata.position_changed_bytes)
                    touched_bytes.append(metadata.touched_bytes)
                    counts[label] += 1
                    taken += 1

    if not labels:
        raise RuntimeError(f"no payload samples extracted from {dataset_root}")

    label_names = sorted(counts)
    label_to_index = {label: index for index, label in enumerate(label_names)}
    y = np.array([label_to_index[label] for label in labels], dtype=np.int64)
    x_clean = np.stack(clean_vectors).astype(np.float32)[..., np.newaxis]
    x_morphed = np.stack(morphed_vectors).astype(np.float32)[..., np.newaxis]

    return DatasetBundle(
        clean_features=x_clean,
        morphed_features=x_morphed,
        labels=y,
        label_names=label_names,
        counts_per_class=dict(counts),
        sample_ids=sample_ids,
        payload_lengths=np.array(payload_lengths, dtype=np.int32),
        value_changed_bytes=np.array(value_changed_bytes, dtype=np.int32),
        position_changed_bytes=np.array(position_changed_bytes, dtype=np.int32),
        touched_bytes=np.array(touched_bytes, dtype=np.int32),
    )
