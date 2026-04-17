from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scapy.layers.inet import IP, TCP
from scapy.layers.inet6 import IPv6
from scapy.packet import Raw
from tqdm import tqdm

from src.constants import CLASS_NAMES, CLASS_TO_INDEX
from src.crypto_sim import encrypt_payload
from src.labeling import infer_label
from src.pcap_utils import iter_ip_tcp_packets


def normalize_bytes(packet_bytes: bytes, packet_limit: int) -> tuple[np.ndarray, int]:
    clipped = packet_bytes[:packet_limit]
    length = len(clipped)
    arr = np.zeros(packet_limit, dtype=np.uint16)
    if length:
        arr[:length] = np.frombuffer(clipped, dtype=np.uint8).astype(np.uint16) + 1
    return arr, length


def rebuild_packet_with_encrypted_payload(packet_bytes: bytes, encrypted_payload: bytes) -> bytes:
    if packet_bytes and (packet_bytes[0] >> 4) == 4:
        pkt = IP(packet_bytes)
        ip_layer = pkt
    else:
        pkt = IPv6(packet_bytes)
        ip_layer = pkt

    tcp_layer = pkt[TCP]
    tcp_layer.remove_payload()
    tcp_layer.add_payload(Raw(load=encrypted_payload))

    if IP in pkt:
        if hasattr(ip_layer, "len"):
            del ip_layer.len
        if hasattr(ip_layer, "chksum"):
            del ip_layer.chksum
    else:
        if hasattr(ip_layer, "plen"):
            del ip_layer.plen

    if hasattr(tcp_layer, "chksum"):
        del tcp_layer.chksum

    return bytes(pkt)


def split_indices(n_samples: int, seed: int) -> dict[str, np.ndarray]:
    rng = random.Random(seed)
    indices = list(range(n_samples))
    rng.shuffle(indices)

    n_train = int(n_samples * 0.7)
    n_valid = int(n_samples * 0.15)
    train_idx = np.array(indices[:n_train], dtype=np.int64)
    valid_idx = np.array(indices[n_train:n_train + n_valid], dtype=np.int64)
    test_idx = np.array(indices[n_train + n_valid:], dtype=np.int64)
    return {"train": train_idx, "valid": valid_idx, "test": test_idx}


def build_dataset(input_dir: Path, output_dir: Path, packet_bytes: int, max_packets_per_file: int, seed: int) -> None:
    samples = []
    stats = defaultdict(Counter)

    pcap_files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in {".pcap", ".pcapng"}])
    for file_path in tqdm(pcap_files, desc="pcap files"):
        label_name = infer_label(file_path)
        if label_name is None:
            continue

        for packet_index, (packet_bytes_raw, payload) in enumerate(iter_ip_tcp_packets(file_path)):
            if packet_index >= max_packets_per_file:
                break
            encrypted_payload = encrypt_payload(payload, file_path.name, packet_index)
            packet_with_encrypted_payload = rebuild_packet_with_encrypted_payload(packet_bytes_raw, encrypted_payload)
            feature, length = normalize_bytes(packet_with_encrypted_payload, packet_bytes)
            samples.append((feature, CLASS_TO_INDEX[label_name], length, file_path.name))
            stats[label_name]["packets"] += 1
        stats[label_name]["files"] += 1

    if not samples:
        raise RuntimeError("No TCP packet samples were extracted from the input directory.")

    features = np.stack([item[0] for item in samples]).astype(np.uint16)
    labels = np.array([item[1] for item in samples], dtype=np.int64)
    lengths = np.array([item[2] for item in samples], dtype=np.int64)
    sources = np.array([item[3] for item in samples], dtype=f"<U{max(len(item[3]) for item in samples)}")

    split_map = split_indices(len(samples), seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    for split_name, indices in split_map.items():
        np.save(output_dir / f"x_{split_name}.npy", features[indices])
        np.save(output_dir / f"y_{split_name}.npy", labels[indices])
        np.save(output_dir / f"len_{split_name}.npy", lengths[indices])
        np.save(output_dir / f"src_{split_name}.npy", sources[indices])

    metadata = {
        "input_dir": str(input_dir),
        "packet_bytes": packet_bytes,
        "max_packets_per_file": max_packets_per_file,
        "seed": seed,
        "mode": "header_plus_encrypted_payload",
        "class_names": CLASS_NAMES,
        "num_samples": int(len(samples)),
        "class_distribution": {name: int(stats[name]["packets"]) for name in CLASS_NAMES},
        "file_distribution": {name: int(stats[name]["files"]) for name in CLASS_NAMES},
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build packet dataset with IP/TCP headers plus encrypted TCP payload.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--packet-bytes", type=int, default=256)
    parser.add_argument("--max-packets-per-file", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    build_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        packet_bytes=args.packet_bytes,
        max_packets_per_file=args.max_packets_per_file,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
