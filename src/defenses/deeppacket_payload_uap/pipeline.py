from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.constants import CLASS_NAMES
from src.models.deeppacket_cnn import DeepPacketCNN
from src.train_deeppacket import get_device


@dataclass
class SelectedOffset:
    payload_offset: int
    replacement_byte: int
    score: float
    coverage_ratio: float
    min_class_coverage_ratio: float
    global_mode_mass: float


def load_split_arrays(data_dir: Path, split: str) -> dict[str, np.ndarray]:
    return {
        "x": np.load(data_dir / f"x_{split}.npy"),
        "y": np.load(data_dir / f"y_{split}.npy"),
        "lengths": np.load(data_dir / f"len_{split}.npy"),
        "sources": np.load(data_dir / f"src_{split}.npy"),
    }


def packet_payload_start(packet_bytes: np.ndarray) -> int | None:
    if packet_bytes.size < 1:
        return None

    version = int(packet_bytes[0] >> 4)
    if version == 4:
        if packet_bytes.size < 20:
            return None
        ip_header_len = int(packet_bytes[0] & 0x0F) * 4
        if ip_header_len < 20 or packet_bytes.size < ip_header_len + 20:
            return None
        if int(packet_bytes[9]) != 6:
            return None
        tcp_header_len = int(packet_bytes[ip_header_len + 12] >> 4) * 4
        if tcp_header_len < 20:
            return None
        return ip_header_len + tcp_header_len

    if version == 6:
        if packet_bytes.size < 60:
            return None
        if int(packet_bytes[6]) != 6:
            return None
        tcp_header_len = int(packet_bytes[40 + 12] >> 4) * 4
        if tcp_header_len < 20:
            return None
        return 40 + tcp_header_len

    return None


def compute_payload_layout(x: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    payload_starts = np.full(x.shape[0], -1, dtype=np.int64)
    payload_lengths = np.zeros(x.shape[0], dtype=np.int64)

    for idx in range(x.shape[0]):
        packet_len = int(lengths[idx])
        if packet_len <= 0:
            continue
        encoded = x[idx, :packet_len].astype(np.int64)
        if encoded.size == 0:
            continue
        raw_bytes = (encoded - 1).clip(0, 255).astype(np.uint8)
        start = packet_payload_start(raw_bytes)
        if start is None or start >= packet_len:
            continue
        payload_starts[idx] = start
        payload_lengths[idx] = max(packet_len - start, 0)

    return payload_starts, payload_lengths


def normalize_inputs(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(x.astype(np.float32) / 256.0)


def build_loader(x: np.ndarray, y: np.ndarray, batch_size: int) -> DataLoader:
    dataset = TensorDataset(normalize_inputs(x), torch.from_numpy(y.astype(np.int64)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def evaluate_model(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    loader = build_loader(x, y, batch_size=batch_size)
    criterion = nn.CrossEntropyLoss()
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)

    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            preds = logits.argmax(dim=1)

            total_loss += loss.item() * batch_y.size(0)
            total_correct += (preds == batch_y).sum().item()
            total_count += batch_y.size(0)

            pred_np = preds.cpu().numpy()
            truth_np = batch_y.cpu().numpy()
            for truth, pred in zip(truth_np, pred_np):
                matrix[truth, pred] += 1

    return {
        "loss": total_loss / max(total_count, 1),
        "acc": total_correct / max(total_count, 1),
        "count": total_count,
        "confusion_matrix": matrix.tolist(),
    }


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = DeepPacketCNN(
        input_size=int(checkpoint["input_size"]),
        num_classes=len(checkpoint.get("class_names", CLASS_NAMES)),
        dropout=float(checkpoint.get("dropout", 0.05)),
        dense_dims=list(checkpoint.get("dense_dims", [600, 500, 400, 300, 200, 100, 50])),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
    mask = p > 0
    if not np.any(mask):
        return 0.0
    return float(np.sum(p[mask] * np.log2(p[mask] / np.maximum(q[mask], 1e-12))))


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    midpoint = 0.5 * (p + q)
    return 0.5 * kl_divergence(p, midpoint) + 0.5 * kl_divergence(q, midpoint)


def compute_distribution_scores(
    x: np.ndarray,
    y: np.ndarray,
    payload_starts: np.ndarray,
    payload_lengths: np.ndarray,
    min_coverage_ratio: float,
    min_class_coverage_ratio: float,
) -> list[SelectedOffset]:
    payload_packet_mask = payload_lengths > 0
    payload_packet_count = int(np.count_nonzero(payload_packet_mask))
    if payload_packet_count == 0:
        raise RuntimeError("No packet contains a parseable TCP payload.")

    class_packet_counts = np.bincount(y[payload_packet_mask], minlength=len(CLASS_NAMES)).astype(np.int64)
    max_payload_len = int(payload_lengths.max(initial=0))
    global_counts = np.zeros((max_payload_len, 256), dtype=np.int64)
    class_counts = np.zeros((len(CLASS_NAMES), max_payload_len, 256), dtype=np.int64)
    coverage = np.zeros(max_payload_len, dtype=np.int64)
    class_coverage = np.zeros((len(CLASS_NAMES), max_payload_len), dtype=np.int64)

    for idx in np.flatnonzero(payload_packet_mask):
        label = int(y[idx])
        start = int(payload_starts[idx])
        payload_len = int(payload_lengths[idx])
        raw_payload = (x[idx, start:start + payload_len].astype(np.int64) - 1).clip(0, 255).astype(np.uint8)

        coverage[:payload_len] += 1
        class_coverage[label, :payload_len] += 1
        positions = np.arange(payload_len, dtype=np.int64)
        global_counts[positions, raw_payload] += 1
        class_counts[label, positions, raw_payload] += 1

    selected: list[SelectedOffset] = []
    class_weight = class_packet_counts / np.maximum(class_packet_counts.sum(), 1)

    for payload_offset in range(max_payload_len):
        support = int(coverage[payload_offset])
        if support == 0:
            continue

        coverage_ratio = support / payload_packet_count
        class_coverage_ratio = np.divide(
            class_coverage[:, payload_offset],
            np.maximum(class_packet_counts, 1),
            out=np.zeros(len(CLASS_NAMES), dtype=np.float64),
            where=class_packet_counts > 0,
        )
        min_class_ratio = float(class_coverage_ratio.min())

        if coverage_ratio < min_coverage_ratio or min_class_ratio < min_class_coverage_ratio:
            continue

        global_dist = global_counts[payload_offset].astype(np.float64)
        global_dist /= np.maximum(global_dist.sum(), 1.0)
        if not np.any(global_dist):
            continue

        score = 0.0
        for class_idx in range(len(CLASS_NAMES)):
            class_hist = class_counts[class_idx, payload_offset].astype(np.float64)
            if class_hist.sum() == 0:
                continue
            class_hist /= class_hist.sum()
            score += float(class_weight[class_idx]) * js_divergence(class_hist, global_dist)

        replacement_byte = int(np.argmax(global_counts[payload_offset]))
        global_mode_mass = float(global_counts[payload_offset, replacement_byte] / np.maximum(support, 1))
        selected.append(
            SelectedOffset(
                payload_offset=payload_offset,
                replacement_byte=replacement_byte,
                score=score,
                coverage_ratio=coverage_ratio,
                min_class_coverage_ratio=min_class_ratio,
                global_mode_mass=global_mode_mass,
            )
        )

    selected.sort(
        key=lambda item: (
            -item.score,
            -item.coverage_ratio,
            -item.global_mode_mass,
            item.payload_offset,
        )
    )
    return selected


def apply_replacements(
    x: np.ndarray,
    payload_starts: np.ndarray,
    payload_lengths: np.ndarray,
    payload_offsets: list[int],
    replacement_bytes: list[int],
) -> np.ndarray:
    perturbed = x.copy()
    if not payload_offsets:
        return perturbed

    for idx in range(perturbed.shape[0]):
        start = int(payload_starts[idx])
        payload_len = int(payload_lengths[idx])
        if start < 0 or payload_len <= 0:
            continue
        for rel_offset, replacement_byte in zip(payload_offsets, replacement_bytes):
            if rel_offset >= payload_len:
                continue
            perturbed[idx, start + rel_offset] = int(replacement_byte) + 1
    return perturbed


def greedy_pick_offsets_for_impact(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    payload_starts: np.ndarray,
    payload_lengths: np.ndarray,
    batch_size: int,
    device: torch.device,
    ranked_offsets: list[SelectedOffset],
    num_bytes: int,
    candidate_pool_size: int,
) -> tuple[list[SelectedOffset], dict[str, object]]:
    pool = ranked_offsets[:candidate_pool_size]
    selected: list[SelectedOffset] = []
    current_x = x.copy()
    clean_metrics = evaluate_model(model, current_x, y, batch_size, device)
    history = [
        {
            "step": 0,
            "acc": float(clean_metrics["acc"]),
            "loss": float(clean_metrics["loss"]),
            "payload_offsets": [],
        }
    ]

    for step in range(num_bytes):
        best_item: SelectedOffset | None = None
        best_metrics: dict[str, object] | None = None
        best_trial_x: np.ndarray | None = None

        for item in pool:
            if any(existing.payload_offset == item.payload_offset for existing in selected):
                continue
            trial_x = apply_replacements(
                x=current_x,
                payload_starts=payload_starts,
                payload_lengths=payload_lengths,
                payload_offsets=[item.payload_offset],
                replacement_bytes=[item.replacement_byte],
            )
            trial_metrics = evaluate_model(model, trial_x, y, batch_size, device)
            trial_acc = float(trial_metrics["acc"])
            trial_loss = float(trial_metrics["loss"])

            if best_item is None:
                better = True
            else:
                best_acc = float(best_metrics["acc"])
                best_loss = float(best_metrics["loss"])
                better = (trial_acc < best_acc) or (np.isclose(trial_acc, best_acc) and trial_loss > best_loss)

            if better:
                best_item = item
                best_metrics = trial_metrics
                best_trial_x = trial_x

        if best_item is None or best_metrics is None or best_trial_x is None:
            break

        selected.append(best_item)
        current_x = best_trial_x
        history.append(
            {
                "step": step + 1,
                "acc": float(best_metrics["acc"]),
                "loss": float(best_metrics["loss"]),
                "payload_offsets": [item.payload_offset for item in selected],
            }
        )

    return selected, {"candidate_pool_size": candidate_pool_size, "history": history}


def summarize_selected_divergence(
    x: np.ndarray,
    y: np.ndarray,
    payload_starts: np.ndarray,
    payload_lengths: np.ndarray,
    payload_offsets: list[int],
) -> dict[str, float]:
    if not payload_offsets:
        return {"mean_js_divergence": 0.0}

    scores = []
    for rel_offset in payload_offsets:
        present = payload_lengths > rel_offset
        if not np.any(present):
            continue
        global_hist = np.zeros(256, dtype=np.int64)
        class_hists = np.zeros((len(CLASS_NAMES), 256), dtype=np.int64)

        for idx in np.flatnonzero(present):
            label = int(y[idx])
            start = int(payload_starts[idx])
            raw_value = int(x[idx, start + rel_offset]) - 1
            global_hist[raw_value] += 1
            class_hists[label, raw_value] += 1

        global_dist = global_hist.astype(np.float64)
        global_dist /= np.maximum(global_dist.sum(), 1.0)
        class_counts = np.bincount(y[present], minlength=len(CLASS_NAMES)).astype(np.int64)
        class_weight = class_counts / np.maximum(class_counts.sum(), 1)
        offset_score = 0.0
        for class_idx in range(len(CLASS_NAMES)):
            hist = class_hists[class_idx].astype(np.float64)
            if hist.sum() == 0:
                continue
            hist /= hist.sum()
            offset_score += float(class_weight[class_idx]) * js_divergence(hist, global_dist)
        scores.append(offset_score)

    return {"mean_js_divergence": float(np.mean(scores)) if scores else 0.0}


def export_dataset(
    input_dir: Path,
    output_dir: Path,
    split_cache: dict[str, dict[str, np.ndarray]],
    split_layouts: dict[str, tuple[np.ndarray, np.ndarray]],
    payload_offsets: list[int],
    replacement_bytes: list[int],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = input_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    metadata.update(
        {
            "base_dataset_dir": str(input_dir),
            "defense": "deeppacket_payload_uap_distribution_matching",
            "payload_offsets": payload_offsets,
            "replacement_bytes": replacement_bytes,
            "note": "The same payload-relative bytes are replaced with the same consensus bytes in every packet.",
        }
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for split in ("train", "valid", "test"):
        split_data = split_cache[split]
        payload_starts, payload_lengths = split_layouts[split]
        perturbed_x = apply_replacements(
            x=split_data["x"],
            payload_starts=payload_starts,
            payload_lengths=payload_lengths,
            payload_offsets=payload_offsets,
            replacement_bytes=replacement_bytes,
        )
        np.save(output_dir / f"x_{split}.npy", perturbed_x)
        np.save(output_dir / f"y_{split}.npy", split_data["y"])
        np.save(output_dir / f"len_{split}.npy", split_data["lengths"])
        np.save(output_dir / f"src_{split}.npy", split_data["sources"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a payload-only universal perturbation by matching class distributions."
    )
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "mps", "cpu"], default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--calibration-split", choices=["train", "valid"], default="train")
    parser.add_argument("--num-bytes", type=int, default=4)
    parser.add_argument("--min-coverage-ratio", type=float, default=0.95)
    parser.add_argument("--min-class-coverage-ratio", type=float, default=0.90)
    parser.add_argument("--candidate-pool-size", type=int, default=12)
    parser.add_argument(
        "--selection-strategy",
        choices=["distribution", "impact_greedy"],
        default="impact_greedy",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    model = load_model(args.checkpoint, device=device)

    split_cache: dict[str, dict[str, np.ndarray]] = {}
    split_layouts: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for split in ("train", "valid", "test"):
        split_cache[split] = load_split_arrays(args.data_dir, split)
        split_layouts[split] = compute_payload_layout(
            split_cache[split]["x"],
            split_cache[split]["lengths"],
        )

    calib_data = split_cache[args.calibration_split]
    calib_starts, calib_lengths = split_layouts[args.calibration_split]
    ranked_offsets = compute_distribution_scores(
        x=calib_data["x"],
        y=calib_data["y"],
        payload_starts=calib_starts,
        payload_lengths=calib_lengths,
        min_coverage_ratio=args.min_coverage_ratio,
        min_class_coverage_ratio=args.min_class_coverage_ratio,
    )
    if not ranked_offsets:
        raise RuntimeError("No payload-relative offsets satisfied the current coverage thresholds.")

    if args.selection_strategy == "impact_greedy":
        chosen, selection_info = greedy_pick_offsets_for_impact(
            model=model,
            x=calib_data["x"],
            y=calib_data["y"],
            payload_starts=calib_starts,
            payload_lengths=calib_lengths,
            batch_size=args.batch_size,
            device=device,
            ranked_offsets=ranked_offsets,
            num_bytes=args.num_bytes,
            candidate_pool_size=args.candidate_pool_size,
        )
    else:
        chosen = ranked_offsets[: args.num_bytes]
        selection_info = {"candidate_pool_size": args.candidate_pool_size, "history": []}

    payload_offsets = [item.payload_offset for item in chosen]
    replacement_bytes = [item.replacement_byte for item in chosen]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "perturbation.json").write_text(
        json.dumps(
            {
                "calibration_split": args.calibration_split,
                "num_bytes": args.num_bytes,
                "min_coverage_ratio": args.min_coverage_ratio,
                "min_class_coverage_ratio": args.min_class_coverage_ratio,
                "candidate_pool_size": args.candidate_pool_size,
                "selection_strategy": args.selection_strategy,
                "selected_offsets": [asdict(item) for item in chosen],
                "selection_info": selection_info,
                "top_ranked_offsets": [asdict(item) for item in ranked_offsets[: max(args.num_bytes * 4, 16)]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    export_dataset(
        input_dir=args.data_dir,
        output_dir=args.output_dir,
        split_cache=split_cache,
        split_layouts=split_layouts,
        payload_offsets=payload_offsets,
        replacement_bytes=replacement_bytes,
    )

    metrics: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "data_dir": str(args.data_dir),
        "device": str(device),
        "payload_offsets": payload_offsets,
        "replacement_bytes": replacement_bytes,
        "splits": {},
    }

    for split in ("train", "valid", "test"):
        split_data = split_cache[split]
        payload_starts, payload_lengths = split_layouts[split]
        perturbed_x = apply_replacements(
            x=split_data["x"],
            payload_starts=payload_starts,
            payload_lengths=payload_lengths,
            payload_offsets=payload_offsets,
            replacement_bytes=replacement_bytes,
        )
        clean_metrics = evaluate_model(model, split_data["x"], split_data["y"], args.batch_size, device)
        perturbed_metrics = evaluate_model(model, perturbed_x, split_data["y"], args.batch_size, device)
        clean_div = summarize_selected_divergence(
            split_data["x"], split_data["y"], payload_starts, payload_lengths, payload_offsets
        )
        perturbed_div = summarize_selected_divergence(
            perturbed_x, split_data["y"], payload_starts, payload_lengths, payload_offsets
        )

        metrics["splits"][split] = {
            "clean": clean_metrics,
            "perturbed": perturbed_metrics,
            "accuracy_drop": float(clean_metrics["acc"]) - float(perturbed_metrics["acc"]),
            "loss_increase": float(perturbed_metrics["loss"]) - float(clean_metrics["loss"]),
            "selected_offset_divergence": {
                "clean_mean_js_divergence": clean_div["mean_js_divergence"],
                "perturbed_mean_js_divergence": perturbed_div["mean_js_divergence"],
            },
        }

    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
