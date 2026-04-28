from __future__ import annotations

import csv
import json
from pathlib import Path
import statistics

from rdpg.deeppacket import run_deeppacket_experiment
from rdpg.saliency_defense import run_saliency_guided_experiment


SALIENCY_MODES = {"saliency-guided-xor-shuffle"}


def _parse_csv_ints(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _parse_csv_strings(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_csv_floats(value: str) -> list[float]:
    return [float(part.strip()) for part in value.split(",") if part.strip()]


def build_experiment_grid(
    seeds: list[int],
    modes: list[str],
    block_sizes: list[int],
    edit_fractions: list[float],
) -> list[dict]:
    grid = []
    for seed in seeds:
        for mode in modes:
            for block_size in block_sizes:
                for edit_fraction in edit_fractions:
                    grid.append(
                        {
                            "seed": seed,
                            "mode": mode,
                            "block_size": block_size,
                            "edit_fraction": edit_fraction,
                        }
                    )
    return grid


def _write_runs_csv(path: Path, runs: list[dict]) -> None:
    fieldnames = [
        "run_name",
        "seed",
        "mode",
        "block_size",
        "edit_fraction",
        "clean_accuracy",
        "clean_macro_f1",
        "morphed_accuracy",
        "morphed_macro_f1",
        "attack_success_rate",
        "clean_to_morphed_flip_rate",
        "value_change_ratio",
        "position_change_ratio",
        "touched_ratio",
        "train_size",
        "test_size",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for run in runs:
            writer.writerow(run)


def _group_key(run: dict) -> tuple[str, int, float]:
    return (run["mode"], int(run["block_size"]), float(run["edit_fraction"]))


def _build_aggregate_rows(runs: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, int, float], list[dict]] = {}
    for run in runs:
        grouped.setdefault(_group_key(run), []).append(run)

    rows = []
    for (mode, block_size, edit_fraction), items in sorted(grouped.items()):
        clean_accuracy = [float(item["clean_accuracy"]) for item in items]
        clean_macro_f1 = [float(item["clean_macro_f1"]) for item in items]
        morphed_accuracy = [float(item["morphed_accuracy"]) for item in items]
        morphed_macro_f1 = [float(item["morphed_macro_f1"]) for item in items]
        attack_success_rate = [float(item["attack_success_rate"]) for item in items]
        flip_rate = [float(item["clean_to_morphed_flip_rate"]) for item in items]
        value_change_ratio = [float(item["value_change_ratio"]) for item in items]
        position_change_ratio = [float(item["position_change_ratio"]) for item in items]
        touched_ratio = [float(item["touched_ratio"]) for item in items]

        def mean(values: list[float]) -> float:
            return float(statistics.mean(values))

        def stdev(values: list[float]) -> float:
            return float(statistics.stdev(values)) if len(values) > 1 else 0.0

        rows.append(
            {
                "mode": mode,
                "block_size": block_size,
                "edit_fraction": edit_fraction,
                "runs": len(items),
                "clean_accuracy_mean": mean(clean_accuracy),
                "clean_accuracy_std": stdev(clean_accuracy),
                "clean_macro_f1_mean": mean(clean_macro_f1),
                "clean_macro_f1_std": stdev(clean_macro_f1),
                "morphed_accuracy_mean": mean(morphed_accuracy),
                "morphed_accuracy_std": stdev(morphed_accuracy),
                "morphed_macro_f1_mean": mean(morphed_macro_f1),
                "morphed_macro_f1_std": stdev(morphed_macro_f1),
                "attack_success_rate_mean": mean(attack_success_rate),
                "attack_success_rate_std": stdev(attack_success_rate),
                "flip_rate_mean": mean(flip_rate),
                "flip_rate_std": stdev(flip_rate),
                "value_change_ratio_mean": mean(value_change_ratio),
                "value_change_ratio_std": stdev(value_change_ratio),
                "position_change_ratio_mean": mean(position_change_ratio),
                "position_change_ratio_std": stdev(position_change_ratio),
                "touched_ratio_mean": mean(touched_ratio),
                "touched_ratio_std": stdev(touched_ratio),
            }
        )
    return rows


def _write_aggregate_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "mode",
        "block_size",
        "edit_fraction",
        "runs",
        "clean_accuracy_mean",
        "clean_accuracy_std",
        "clean_macro_f1_mean",
        "clean_macro_f1_std",
        "morphed_accuracy_mean",
        "morphed_accuracy_std",
        "morphed_macro_f1_mean",
        "morphed_macro_f1_std",
        "attack_success_rate_mean",
        "attack_success_rate_std",
        "flip_rate_mean",
        "flip_rate_std",
        "value_change_ratio_mean",
        "value_change_ratio_std",
        "position_change_ratio_mean",
        "position_change_ratio_std",
        "touched_ratio_mean",
        "touched_ratio_std",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_aggregate_markdown(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Sweep Summary\n\n")
        handle.write(
            "| mode | block size | edit frac | runs | clean acc | morphed acc | ASR | touched ratio | value ratio | position ratio |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| `{row['mode']}` | {row['block_size']} | {row['edit_fraction']:.3f} | {row['runs']} | "
                f"{row['clean_accuracy_mean']:.4f}±{row['clean_accuracy_std']:.4f} | "
                f"{row['morphed_accuracy_mean']:.4f}±{row['morphed_accuracy_std']:.4f} | "
                f"{row['attack_success_rate_mean']:.4f}±{row['attack_success_rate_std']:.4f} | "
                f"{row['touched_ratio_mean']:.4f}±{row['touched_ratio_std']:.4f} | "
                f"{row['value_change_ratio_mean']:.4f}±{row['value_change_ratio_std']:.4f} | "
                f"{row['position_change_ratio_mean']:.4f}±{row['position_change_ratio_std']:.4f} |\n"
            )


def run_sweep(
    dataset_root: Path,
    output_dir: Path,
    key: str,
    seeds: list[int],
    modes: list[str],
    block_sizes: list[int],
    edit_fractions: list[float] | None = None,
    fixed_length: int = 1500,
    min_payload_bytes: int = 1,
    max_packets_per_class: int = 2000,
    epochs: int = 8,
    batch_size: int = 64,
    test_size: float = 0.2,
) -> dict:
    if edit_fractions is None:
        edit_fractions = [1.0]
    output_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = output_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = output_dir / "dataset_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    grid = build_experiment_grid(
        seeds=seeds,
        modes=modes,
        block_sizes=block_sizes,
        edit_fractions=edit_fractions,
    )
    run_rows: list[dict] = []

    for item in grid:
        run_name = (
            f"mode-{item['mode']}_block-{item['block_size']}_"
            f"efrac-{item['edit_fraction']}_seed-{item['seed']}"
        )
        run_output_dir = runs_dir / run_name
        cache_name = (
            f"dataset_mode-{item['mode']}_block-{item['block_size']}_"
            f"efrac-{item['edit_fraction']}_flen-{fixed_length}_maxpkts-{max_packets_per_class}.npz"
        )
        dataset_cache_path = cache_dir / cache_name
        if item["mode"] in SALIENCY_MODES:
            metrics = run_saliency_guided_experiment(
                dataset_root=dataset_root,
                output_dir=run_output_dir,
                key=key,
                block_size=item["block_size"],
                edit_fraction=item["edit_fraction"],
                fixed_length=fixed_length,
                min_payload_bytes=min_payload_bytes,
                max_packets_per_class=max_packets_per_class,
                epochs=epochs,
                batch_size=batch_size,
                test_size=test_size,
                seed=item["seed"],
            )
        else:
            metrics = run_deeppacket_experiment(
                dataset_root=dataset_root,
                output_dir=run_output_dir,
                key=key,
                mode=item["mode"],
                block_size=item["block_size"],
                edit_fraction=item["edit_fraction"],
                fixed_length=fixed_length,
                min_payload_bytes=min_payload_bytes,
                max_packets_per_class=max_packets_per_class,
                epochs=epochs,
                batch_size=batch_size,
                test_size=test_size,
                seed=item["seed"],
                dataset_cache_path=dataset_cache_path,
            )
        run_rows.append(
            {
                "run_name": run_name,
                "seed": item["seed"],
                "mode": item["mode"],
                "block_size": item["block_size"],
                "edit_fraction": item["edit_fraction"],
                "clean_accuracy": metrics["clean_test"]["accuracy"],
                "clean_macro_f1": metrics["clean_test"]["macro_f1"],
                "morphed_accuracy": metrics["morphed_test"]["accuracy"],
                "morphed_macro_f1": metrics["morphed_test"]["macro_f1"],
                "attack_success_rate": metrics["attack_success_rate"],
                "clean_to_morphed_flip_rate": metrics["clean_to_morphed_flip_rate"],
                "value_change_ratio": metrics["perturbation_cost"]["test"]["value_change_ratio_mean"],
                "position_change_ratio": metrics["perturbation_cost"]["test"]["position_change_ratio_mean"],
                "touched_ratio": metrics["perturbation_cost"]["test"]["touched_ratio_mean"],
                "train_size": metrics["train_size"],
                "test_size": metrics["test_size"],
            }
        )

    aggregate_rows = _build_aggregate_rows(run_rows)
    _write_runs_csv(output_dir / "runs.csv", run_rows)
    _write_aggregate_csv(output_dir / "aggregate.csv", aggregate_rows)
    _write_aggregate_markdown(output_dir / "aggregate.md", aggregate_rows)

    summary = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "seeds": seeds,
        "modes": modes,
        "block_sizes": block_sizes,
        "edit_fractions": edit_fractions,
        "runs": run_rows,
        "aggregate": aggregate_rows,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    return summary


__all__ = [
    "_parse_csv_floats",
    "_parse_csv_ints",
    "_parse_csv_strings",
    "run_sweep",
]
