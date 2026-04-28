from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="RDPG offline payload morphing toolkit")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect", help="Inspect one capture or a directory of captures")
    inspect_parser.add_argument("--input", required=True, help="Input pcap/pcapng file or directory")

    morph_parser = subparsers.add_parser("morph", help="Apply reversible payload morphing")
    morph_parser.add_argument("--input", required=True, help="Input pcap/pcapng file or directory")
    morph_parser.add_argument("--output", required=True, help="Output pcap/pcapng file or directory")
    morph_parser.add_argument("--key", required=True, help="Secret key for the reversible transform")
    morph_parser.add_argument(
        "--mode",
        default="xor-shuffle",
        choices=[
            "identity",
            "xor",
            "xor-shuffle",
            "byte-sub",
            "byte-sub-shuffle",
            "sparse-xor-shuffle",
            "prefix-xor-shuffle",
            "prefix-swap-xor",
            "sparse-pad",
        ],
    )
    morph_parser.add_argument("--block-size", type=int, default=16)
    morph_parser.add_argument("--edit-fraction", type=float, default=1.0)

    restore_parser = subparsers.add_parser("restore", help="Reverse a previous payload morphing pass")
    restore_parser.add_argument("--input", required=True, help="Input pcap/pcapng file or directory")
    restore_parser.add_argument("--output", required=True, help="Output pcap/pcapng file or directory")
    restore_parser.add_argument("--key", required=True, help="Secret key used during morphing")
    restore_parser.add_argument(
        "--mode",
        default="xor-shuffle",
        choices=[
            "identity",
            "xor",
            "xor-shuffle",
            "byte-sub",
            "byte-sub-shuffle",
            "sparse-xor-shuffle",
            "prefix-xor-shuffle",
            "prefix-swap-xor",
            "sparse-pad",
        ],
    )
    restore_parser.add_argument("--block-size", type=int, default=16)
    restore_parser.add_argument("--edit-fraction", type=float, default=1.0)

    export_parser = subparsers.add_parser("export-payloads", help="Export packet payloads as JSONL")
    export_parser.add_argument("--input", required=True, help="Input pcap/pcapng file or directory")
    export_parser.add_argument("--output", required=True, help="Output JSONL path")
    export_parser.add_argument("--limit-per-file", type=int, default=None)

    deeppacket_parser = subparsers.add_parser(
        "run-deeppacket",
        help="Train and evaluate a DeepPacket-style classifier on clean and morphed payloads",
    )
    deeppacket_parser.add_argument("--dataset", required=True, help="Dataset root containing pcap/pcapng files")
    deeppacket_parser.add_argument("--output-dir", required=True, help="Directory for model and metrics outputs")
    deeppacket_parser.add_argument("--key", required=True, help="Secret key for the reversible morphing transform")
    deeppacket_parser.add_argument(
        "--mode",
        default="xor-shuffle",
        choices=[
            "identity",
            "xor",
            "xor-shuffle",
            "byte-sub",
            "byte-sub-shuffle",
            "sparse-xor-shuffle",
            "prefix-xor-shuffle",
            "prefix-swap-xor",
            "sparse-pad",
        ],
    )
    deeppacket_parser.add_argument("--block-size", type=int, default=16)
    deeppacket_parser.add_argument("--edit-fraction", type=float, default=1.0)
    deeppacket_parser.add_argument("--fixed-length", type=int, default=1500)
    deeppacket_parser.add_argument("--min-payload-bytes", type=int, default=1)
    deeppacket_parser.add_argument("--max-packets-per-class", type=int, default=2000)
    deeppacket_parser.add_argument("--epochs", type=int, default=8)
    deeppacket_parser.add_argument("--batch-size", type=int, default=64)
    deeppacket_parser.add_argument("--test-size", type=float, default=0.2)
    deeppacket_parser.add_argument("--seed", type=int, default=42)
    deeppacket_parser.add_argument("--dataset-cache", default=None, help="Optional .npz cache path for extracted features")

    sweep_parser = subparsers.add_parser(
        "run-sweep",
        help="Run multiple DeepPacket experiments across seeds and morphing configurations",
    )
    sweep_parser.add_argument("--dataset", required=True, help="Dataset root containing pcap/pcapng files")
    sweep_parser.add_argument("--output-dir", required=True, help="Directory for aggregated experiment outputs")
    sweep_parser.add_argument("--key", required=True, help="Secret key for the reversible morphing transform")
    sweep_parser.add_argument("--seeds", default="42,43,44", help="Comma-separated integer seeds")
    sweep_parser.add_argument(
        "--modes",
        default="identity,sparse-pad,sparse-xor-shuffle,prefix-xor-shuffle,prefix-swap-xor,xor-shuffle",
        help="Comma-separated morphing modes",
    )
    sweep_parser.add_argument("--block-sizes", default="8,16,32", help="Comma-separated block sizes")
    sweep_parser.add_argument(
        "--edit-fractions",
        default="1.0",
        help="Comma-separated edit fractions, for example 0.0,0.25,0.5,0.75,1.0",
    )
    sweep_parser.add_argument("--fixed-length", type=int, default=1500)
    sweep_parser.add_argument("--min-payload-bytes", type=int, default=1)
    sweep_parser.add_argument("--max-packets-per-class", type=int, default=1000)
    sweep_parser.add_argument("--epochs", type=int, default=8)
    sweep_parser.add_argument("--batch-size", type=int, default=64)
    sweep_parser.add_argument("--test-size", type=float, default=0.2)

    plot_parser = subparsers.add_parser(
        "plot-tradeoff",
        help="Plot effect-vs-cost curves from an aggregate.csv produced by run-sweep",
    )
    plot_parser.add_argument("--aggregate-csv", required=True, help="Path to aggregate.csv")
    plot_parser.add_argument("--output", required=True, help="Output image path")
    plot_parser.add_argument(
        "--metric",
        default="morphed_accuracy_mean",
        choices=["morphed_accuracy_mean", "attack_success_rate_mean", "flip_rate_mean"],
    )

    saliency_parser = subparsers.add_parser(
        "run-saliency-defense",
        help="Train a surrogate DeepPacket model and run saliency-guided reversible morphing",
    )
    saliency_parser.add_argument("--dataset", required=True, help="Dataset root containing pcap/pcapng files")
    saliency_parser.add_argument("--output-dir", required=True, help="Directory for model and metrics outputs")
    saliency_parser.add_argument("--key", required=True, help="Secret key for the reversible morphing transform")
    saliency_parser.add_argument("--block-size", type=int, default=16)
    saliency_parser.add_argument("--edit-fraction", type=float, default=0.25)
    saliency_parser.add_argument("--fixed-length", type=int, default=1500)
    saliency_parser.add_argument("--min-payload-bytes", type=int, default=1)
    saliency_parser.add_argument("--max-packets-per-class", type=int, default=1000)
    saliency_parser.add_argument("--epochs", type=int, default=6)
    saliency_parser.add_argument("--batch-size", type=int, default=64)
    saliency_parser.add_argument("--test-size", type=float, default=0.2)
    saliency_parser.add_argument("--seed", type=int, default=42)

    hex_parser = subparsers.add_parser(
        "run-hex-transformer",
        help="Train and evaluate an ET-BERT-style hex-token Transformer on a saved evaluation artifact",
    )
    hex_parser.add_argument("--eval-artifact", required=True, help="Path to evaluation_data.npz")
    hex_parser.add_argument("--output-dir", required=True, help="Directory for model and metrics outputs")
    hex_parser.add_argument("--vocab-path", required=True, help="Path to ET-BERT hex vocabulary")
    hex_parser.add_argument("--seq-length", type=int, default=258)
    hex_parser.add_argument("--hidden-size", type=int, default=128)
    hex_parser.add_argument("--num-heads", type=int, default=4)
    hex_parser.add_argument("--num-layers", type=int, default=2)
    hex_parser.add_argument("--dropout", type=float, default=0.1)
    hex_parser.add_argument("--epochs", type=int, default=5)
    hex_parser.add_argument("--batch-size", type=int, default=64)
    hex_parser.add_argument("--learning-rate", type=float, default=1e-3)
    hex_parser.add_argument("--seed", type=int, default=42)

    etbert_parser = subparsers.add_parser(
        "run-et-bert",
        help="Train and evaluate ET-BERT as a second attack model on a saved evaluation artifact",
    )
    etbert_parser.add_argument("--eval-artifact", required=True, help="Path to evaluation_data.npz")
    etbert_parser.add_argument("--output-dir", required=True, help="Directory for model and metrics outputs")
    etbert_parser.add_argument("--vocab-path", required=True, help="Path to ET-BERT vocabulary")
    etbert_parser.add_argument("--config-path", required=True, help="Path to ET-BERT config JSON")
    etbert_parser.add_argument("--seq-length", type=int, default=None)
    etbert_parser.add_argument("--epochs", type=int, default=3)
    etbert_parser.add_argument("--batch-size", type=int, default=128)
    etbert_parser.add_argument("--learning-rate", type=float, default=1e-3)
    etbert_parser.add_argument("--seed", type=int, default=42)

    bigru_parser = subparsers.add_parser(
        "run-bigru",
        help="Train and evaluate a BiGRU byte-sequence classifier on a saved evaluation artifact",
    )
    bigru_parser.add_argument("--eval-artifact", required=True, help="Path to evaluation_data.npz")
    bigru_parser.add_argument("--output-dir", required=True, help="Directory for model and metrics outputs")
    bigru_parser.add_argument("--seq-length", type=int, default=None)
    bigru_parser.add_argument("--embedding-dim", type=int, default=32)
    bigru_parser.add_argument("--gru-units", type=int, default=64)
    bigru_parser.add_argument("--dropout", type=float, default=0.2)
    bigru_parser.add_argument("--epochs", type=int, default=5)
    bigru_parser.add_argument("--batch-size", type=int, default=128)
    bigru_parser.add_argument("--learning-rate", type=float, default=1e-3)
    bigru_parser.add_argument("--seed", type=int, default=42)

    ngram_svm_parser = subparsers.add_parser(
        "run-ngram-svm",
        help="Train and evaluate a byte n-gram Linear SVM on a saved evaluation artifact",
    )
    ngram_svm_parser.add_argument("--eval-artifact", required=True, help="Path to evaluation_data.npz")
    ngram_svm_parser.add_argument("--output-dir", required=True, help="Directory for model and metrics outputs")
    ngram_svm_parser.add_argument("--max-bytes", type=int, default=512)
    ngram_svm_parser.add_argument("--ngram-min", type=int, default=1)
    ngram_svm_parser.add_argument("--ngram-max", type=int, default=2)
    ngram_svm_parser.add_argument("--max-features", type=int, default=50000)
    ngram_svm_parser.add_argument("--c-value", type=float, default=1.0)

    return parser


def _resolve_paths(input_value: str) -> list[Path]:
    from rdpg.pcap_io import iter_capture_paths

    input_path = Path(input_value).expanduser().resolve()
    paths = list(iter_capture_paths(input_path))
    if not paths:
        raise FileNotFoundError(f"no supported capture files found under {input_path}")
    return paths


def _map_output_path(input_root: Path, output_root: Path, current: Path) -> Path:
    if input_root.is_file():
        return output_root
    return output_root / current.relative_to(input_root)


def _run_inspect(input_value: str) -> int:
    from rdpg.pcap_io import inspect_pcap

    paths = _resolve_paths(input_value)
    summary = {}
    for path in paths:
        summary[str(path)] = inspect_pcap(path).to_dict()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def _run_morph_or_restore(
    input_value: str,
    output_value: str,
    key: str,
    mode: str,
    block_size: int,
    edit_fraction: float,
    reverse: bool,
) -> int:
    from rdpg.morphing import ReversibleMorpher
    from rdpg.pcap_io import morph_capture

    input_root = Path(input_value).expanduser().resolve()
    output_root = Path(output_value).expanduser().resolve()
    paths = _resolve_paths(input_value)
    morpher = ReversibleMorpher(
        key=key,
        mode=mode,
        block_size=block_size,
        edit_fraction=edit_fraction,
    )

    aggregate = {
        "files": 0,
        "total_packets": 0,
        "transport_packets": 0,
        "raw_payload_packets": 0,
        "modified_packets": 0,
        "payload_bytes": 0,
    }

    for path in paths:
        target = _map_output_path(input_root, output_root, path)
        stats = morph_capture(path, target, morpher, reverse=reverse)
        aggregate["files"] += 1
        for key_name, value in stats.to_dict().items():
            aggregate[key_name] += value

    print(json.dumps(aggregate, indent=2, ensure_ascii=False))
    return 0


def _run_export(input_value: str, output_value: str, limit_per_file: int | None) -> int:
    from rdpg.pcap_io import export_payloads_to_jsonl

    paths = _resolve_paths(input_value)
    written = export_payloads_to_jsonl(paths, Path(output_value).expanduser().resolve(), limit_per_file)
    print(json.dumps({"records_written": written}, indent=2, ensure_ascii=False))
    return 0


def _run_deeppacket(args) -> int:
    from rdpg.deeppacket import run_deeppacket_experiment

    metrics = run_deeppacket_experiment(
        dataset_root=Path(args.dataset).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        key=args.key,
        mode=args.mode,
        block_size=args.block_size,
        edit_fraction=args.edit_fraction,
        fixed_length=args.fixed_length,
        min_payload_bytes=args.min_payload_bytes,
        max_packets_per_class=args.max_packets_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_size=args.test_size,
        seed=args.seed,
        dataset_cache_path=(
            Path(args.dataset_cache).expanduser().resolve() if args.dataset_cache else None
        ),
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _run_sweep_cmd(args) -> int:
    from rdpg.experiments import _parse_csv_floats, _parse_csv_ints, _parse_csv_strings, run_sweep

    summary = run_sweep(
        dataset_root=Path(args.dataset).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        key=args.key,
        seeds=_parse_csv_ints(args.seeds),
        modes=_parse_csv_strings(args.modes),
        block_sizes=_parse_csv_ints(args.block_sizes),
        edit_fractions=_parse_csv_floats(args.edit_fractions),
        fixed_length=args.fixed_length,
        min_payload_bytes=args.min_payload_bytes,
        max_packets_per_class=args.max_packets_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_size=args.test_size,
    )
    print(json.dumps(summary["aggregate"], indent=2, ensure_ascii=False))
    return 0


def _run_plot_tradeoff(args) -> int:
    from rdpg.plotting import plot_tradeoff

    plot_tradeoff(
        aggregate_csv=Path(args.aggregate_csv).expanduser().resolve(),
        output_path=Path(args.output).expanduser().resolve(),
        metric=args.metric,
    )
    print(
        json.dumps(
            {
                "aggregate_csv": str(Path(args.aggregate_csv).expanduser().resolve()),
                "output": str(Path(args.output).expanduser().resolve()),
                "metric": args.metric,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _run_saliency_defense(args) -> int:
    from rdpg.saliency_defense import run_saliency_guided_experiment

    metrics = run_saliency_guided_experiment(
        dataset_root=Path(args.dataset).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        key=args.key,
        block_size=args.block_size,
        edit_fraction=args.edit_fraction,
        fixed_length=args.fixed_length,
        min_payload_bytes=args.min_payload_bytes,
        max_packets_per_class=args.max_packets_per_class,
        epochs=args.epochs,
        batch_size=args.batch_size,
        test_size=args.test_size,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _run_hex_transformer(args) -> int:
    from rdpg.hex_transformer import run_hex_transformer_experiment

    metrics = run_hex_transformer_experiment(
        eval_artifact=Path(args.eval_artifact).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        vocab_path=Path(args.vocab_path).expanduser().resolve(),
        seq_length=args.seq_length,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _run_et_bert(args) -> int:
    from rdpg.et_bert_attack import run_et_bert_experiment

    metrics = run_et_bert_experiment(
        eval_artifact=Path(args.eval_artifact).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        vocab_path=Path(args.vocab_path).expanduser().resolve(),
        config_path=Path(args.config_path).expanduser().resolve(),
        seq_length=args.seq_length,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _run_bigru(args) -> int:
    from rdpg.bigru_attack import run_bigru_experiment

    metrics = run_bigru_experiment(
        eval_artifact=Path(args.eval_artifact).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        seq_length=args.seq_length,
        embedding_dim=args.embedding_dim,
        gru_units=args.gru_units,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def _run_ngram_svm(args) -> int:
    from rdpg.ngram_svm_attack import run_ngram_svm_experiment

    metrics = run_ngram_svm_experiment(
        eval_artifact=Path(args.eval_artifact).expanduser().resolve(),
        output_dir=Path(args.output_dir).expanduser().resolve(),
        max_bytes=args.max_bytes,
        ngram_min=args.ngram_min,
        ngram_max=args.ngram_max,
        max_features=args.max_features,
        c_value=args.c_value,
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    return 0


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "inspect":
        return _run_inspect(args.input)
    if args.command == "morph":
        return _run_morph_or_restore(
            args.input,
            args.output,
            args.key,
            args.mode,
            args.block_size,
            args.edit_fraction,
            reverse=False,
        )
    if args.command == "restore":
        return _run_morph_or_restore(
            args.input,
            args.output,
            args.key,
            args.mode,
            args.block_size,
            args.edit_fraction,
            reverse=True,
        )
    if args.command == "export-payloads":
        return _run_export(args.input, args.output, args.limit_per_file)
    if args.command == "run-deeppacket":
        return _run_deeppacket(args)
    if args.command == "run-sweep":
        return _run_sweep_cmd(args)
    if args.command == "plot-tradeoff":
        return _run_plot_tradeoff(args)
    if args.command == "run-saliency-defense":
        return _run_saliency_defense(args)
    if args.command == "run-hex-transformer":
        return _run_hex_transformer(args)
    if args.command == "run-et-bert":
        return _run_et_bert(args)
    if args.command == "run-bigru":
        return _run_bigru(args)
    if args.command == "run-ngram-svm":
        return _run_ngram_svm(args)

    parser.error(f"unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
