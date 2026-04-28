#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_ROOT = Path("/Users/lipingfan/研究生/实验/RDPG")


def _default_metrics() -> dict[str, Path]:
    return {
        "deep_saliency": DEFAULT_ROOT
        / "out/ustc_highacc_compare_seed42/runs/mode-saliency-guided-xor-shuffle_block-16_efrac-0.25_seed-42/metrics.json",
        "deep_pad": DEFAULT_ROOT
        / "out/ustc_highacc_compare_seed42/runs/mode-sparse-pad_block-16_efrac-0.25_seed-42/metrics.json",
        "deep_xor": DEFAULT_ROOT
        / "out/ustc_highacc_compare_seed42/runs/mode-sparse-xor-shuffle_block-16_efrac-0.25_seed-42/metrics.json",
        "et_saliency": DEFAULT_ROOT / "out/et_bert_attack_saliency_mini_seed42/metrics.json",
        "et_pad": DEFAULT_ROOT / "out/et_bert_attack_sparse_pad_mini_seed42/metrics.json",
        "et_xor": DEFAULT_ROOT / "out/et_bert_attack_sparse_xor_mini_seed42/metrics.json",
    }


def _load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _metric_row(label: str, payload: dict) -> dict[str, float | str]:
    perturb = payload["perturbation_cost"]["test"]
    return {
        "defense": label,
        "clean_acc": float(payload["clean_test"]["accuracy"]),
        "morphed_acc": float(payload["morphed_test"]["accuracy"]),
        "asr": float(payload["attack_success_rate"]),
        "touched_ratio": float(perturb["touched_ratio_mean"]),
        "value_ratio": float(perturb["value_change_ratio_mean"]),
        "position_ratio": float(perturb["position_change_ratio_mean"]),
    }


def _fmt(value: float) -> str:
    return f"{value:.4f}"


def _table(rows: list[dict[str, float | str]]) -> str:
    lines = [
        "| Defense Method | Clean Acc | Morphed Acc | ASR | Touched Ratio | Value Ratio | Position Ratio |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {defense} | {clean_acc} | {morphed_acc} | {asr} | {touched_ratio} | {value_ratio} | {position_ratio} |".format(
                defense=row["defense"],
                clean_acc=_fmt(row["clean_acc"]),
                morphed_acc=_fmt(row["morphed_acc"]),
                asr=_fmt(row["asr"]),
                touched_ratio=_fmt(row["touched_ratio"]),
                value_ratio=_fmt(row["value_ratio"]),
                position_ratio=_fmt(row["position_ratio"]),
            )
        )
    return "\n".join(lines)


def _build_long_markdown(deep_rows: list[dict], et_rows: list[dict], source_paths: dict[str, Path]) -> str:
    return "\n".join(
        [
            "# Attack Model Summary",
            "",
            "## Metric Definition",
            "",
            "- `clean accuracy`: classifier accuracy on clean payload inputs.",
            "- `morphed accuracy`: classifier accuracy on perturbed payload inputs.",
            "- `ASR`: attack success rate. It is the fraction of samples that were correctly classified in the clean setting but become misclassified after perturbation.",
            "- `touched ratio`: fraction of payload bytes that are touched by the defense.",
            "- `value ratio`: fraction of payload bytes whose values change.",
            "- `position ratio`: fraction of payload bytes whose positions change due to shuffle.",
            "",
            "## DeepPacket",
            "",
            f"Sources:",
            f"- [{source_paths['deep_saliency'].name}]({source_paths['deep_saliency']})",
            f"- [{source_paths['deep_pad'].name}]({source_paths['deep_pad']})",
            f"- [{source_paths['deep_xor'].name}]({source_paths['deep_xor']})",
            "",
            _table(deep_rows),
            "",
            "## ET-BERT (`mini_config.json`)",
            "",
            f"Sources:",
            f"- [{source_paths['et_saliency'].name}]({source_paths['et_saliency']})",
            f"- [{source_paths['et_pad'].name}]({source_paths['et_pad']})",
            f"- [{source_paths['et_xor'].name}]({source_paths['et_xor']})",
            "",
            _table(et_rows),
            "",
            "## Short Takeaway",
            "",
            "- After switching ET-BERT to the larger `mini_config.json`, clean accuracy remains high at `0.9515`.",
            "- Under both attack models, `saliency-guided-xor-shuffle` remains much stronger than the two random sparse baselines at nearly the same perturbation cost.",
            "- ET-BERT `mini` is harder to fool than the previous `tiny` setting, but the proposed method still drives morphed accuracy down to `0.1155`, while both baselines stay around `0.843`.",
            "",
        ]
    )


def _build_table_markdown(deep_rows: list[dict], et_rows: list[dict]) -> str:
    return "\n".join(
        [
            "# Attack Model Results Table",
            "",
            "## Metric Note",
            "",
            "- `morphed accuracy`: accuracy of the attack model on perturbed payload inputs. Lower is better for the defense.",
            "- `ASR`: attack success rate. It measures how many originally correct clean predictions become wrong after perturbation. Higher is better for the defense.",
            "",
            "## DeepPacket",
            "",
            _table(deep_rows),
            "",
            "## ET-BERT (`mini_config.json`)",
            "",
            _table(et_rows),
            "",
            "## Summary",
            "",
            "- With ET-BERT upgraded from `tiny` to `mini`, the overall conclusion is unchanged: the saliency-guided reversible defense is still far stronger than the two sparse random baselines at nearly identical perturbation cost.",
            "",
        ]
    )


def _write_pdf(output_path: Path, deep_rows: list[dict], et_rows: list[dict]) -> None:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    doc = SimpleDocTemplate(str(output_path), pagesize=A4, leftMargin=36, rightMargin=36, topMargin=36, bottomMargin=36)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Attack Model Results Table", styles["Title"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph("ET-BERT results below use mini_config.json.", styles["BodyText"]))
    story.append(Spacer(1, 12))

    def build_pdf_table(title: str, rows: list[dict]) -> list:
        data = [
            ["Defense", "Clean", "Morphed", "ASR", "Touched", "Value", "Position"],
        ]
        for row in rows:
            data.append(
                [
                    str(row["defense"]),
                    _fmt(row["clean_acc"]),
                    _fmt(row["morphed_acc"]),
                    _fmt(row["asr"]),
                    _fmt(row["touched_ratio"]),
                    _fmt(row["value_ratio"]),
                    _fmt(row["position_ratio"]),
                ]
            )
        table = Table(data, repeatRows=1)
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE6F2")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.whitesmoke, colors.HexColor("#F7FAFC")]),
                ]
            )
        )
        return [Paragraph(title, styles["Heading2"]), table, Spacer(1, 14)]

    story.extend(build_pdf_table("DeepPacket", deep_rows))
    story.extend(build_pdf_table("ET-BERT (mini_config.json)", et_rows))
    story.append(
        Paragraph(
            "Saliency-guided XOR+shuffle stays clearly ahead of the sparse random baselines under both attack models.",
            styles["BodyText"],
        )
    )
    doc.build(story)


def parse_args() -> argparse.Namespace:
    defaults = _default_metrics()
    parser = argparse.ArgumentParser(description="Build markdown and PDF summary tables for attack-model comparison.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "out")
    parser.add_argument("--deep-saliency", type=Path, default=defaults["deep_saliency"])
    parser.add_argument("--deep-pad", type=Path, default=defaults["deep_pad"])
    parser.add_argument("--deep-xor", type=Path, default=defaults["deep_xor"])
    parser.add_argument("--et-saliency", type=Path, default=defaults["et_saliency"])
    parser.add_argument("--et-pad", type=Path, default=defaults["et_pad"])
    parser.add_argument("--et-xor", type=Path, default=defaults["et_xor"])
    parser.add_argument("--skip-pdf", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    source_paths = {
        "deep_saliency": args.deep_saliency,
        "deep_pad": args.deep_pad,
        "deep_xor": args.deep_xor,
        "et_saliency": args.et_saliency,
        "et_pad": args.et_pad,
        "et_xor": args.et_xor,
    }

    deep_rows = [
        _metric_row("saliency-guided-xor-shuffle", _load_json(args.deep_saliency)),
        _metric_row("sparse-pad", _load_json(args.deep_pad)),
        _metric_row("sparse-xor-shuffle", _load_json(args.deep_xor)),
    ]
    et_rows = [
        _metric_row("saliency-guided-xor-shuffle", _load_json(args.et_saliency)),
        _metric_row("sparse-pad", _load_json(args.et_pad)),
        _metric_row("sparse-xor-shuffle", _load_json(args.et_xor)),
    ]

    summary_md = args.output_dir / "attack_model_summary.md"
    table_md = args.output_dir / "attack_model_summary_table.md"
    summary_md.write_text(_build_long_markdown(deep_rows, et_rows, source_paths), encoding="utf-8")
    table_md.write_text(_build_table_markdown(deep_rows, et_rows), encoding="utf-8")

    if not args.skip_pdf:
        _write_pdf(args.output_dir / "attack_model_summary_table.pdf", deep_rows, et_rows)


if __name__ == "__main__":
    main()
