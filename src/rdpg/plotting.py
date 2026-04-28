from __future__ import annotations

import csv
from pathlib import Path


def _load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_tradeoff(
    aggregate_csv: Path,
    output_path: Path,
    metric: str = "morphed_accuracy_mean",
) -> None:
    import matplotlib.pyplot as plt

    rows = _load_rows(aggregate_csv)
    if not rows:
        raise RuntimeError(f"no rows found in {aggregate_csv}")

    series: dict[str, list[tuple[float, float, float]]] = {}
    for row in rows:
        mode = row["mode"]
        touched_ratio = float(row["touched_ratio_mean"])
        metric_value = float(row[metric])
        metric_std_key = metric.replace("_mean", "_std")
        metric_std = float(row.get(metric_std_key, "0") or 0.0)
        series.setdefault(mode, []).append((touched_ratio, metric_value, metric_std))

    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for mode, points in sorted(series.items()):
        points.sort(key=lambda item: item[0])
        x = [item[0] for item in points]
        y = [item[1] for item in points]
        yerr = [item[2] for item in points]
        plt.errorbar(
            x,
            y,
            yerr=yerr,
            marker="o",
            linewidth=2,
            capsize=3,
            label=mode,
        )

    ylabel = {
        "morphed_accuracy_mean": "Morphed Accuracy",
        "attack_success_rate_mean": "Attack Success Rate",
        "flip_rate_mean": "Prediction Flip Rate",
    }[metric]
    plt.xlabel("Touched Ratio")
    plt.ylabel(ylabel)
    plt.title(f"Effect-Cost Tradeoff ({ylabel} vs Touched Ratio)")
    plt.grid(True, linestyle="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


__all__ = ["plot_tradeoff"]
