from __future__ import annotations

import json
from pathlib import Path

from rdpg.hex_transformer import run_hex_transformer_experiment


def _load_et_bert_config(config_path: Path) -> dict:
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def run_et_bert_experiment(
    eval_artifact: Path,
    output_dir: Path,
    vocab_path: Path,
    config_path: Path,
    seq_length: int | None = None,
    epochs: int = 3,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> dict:
    cfg = _load_et_bert_config(config_path)
    model_seq_length = seq_length if seq_length is not None else min(int(cfg.get("max_seq_length", 512)), 258)

    metrics = run_hex_transformer_experiment(
        eval_artifact=eval_artifact,
        output_dir=output_dir,
        vocab_path=vocab_path,
        seq_length=model_seq_length,
        hidden_size=int(cfg["hidden_size"]),
        num_heads=int(cfg["heads_num"]),
        num_layers=int(cfg["layers_num"]),
        dropout=float(cfg.get("dropout", 0.1)),
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
        model_family="et-bert",
        model_label="ET-BERT",
        model_config_path=config_path,
        model_checkpoint_name="et_bert_attack.pt",
    )
    return metrics
