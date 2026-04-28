from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


SPECIAL_TOKENS = ["[PAD]", "[SEP]", "[CLS]", "[UNK]", "[MASK]"]


def _load_vocab(vocab_path: Path) -> dict[str, int]:
    vocab: dict[str, int] = {}
    with vocab_path.open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            token = line.strip().split()[0] if line.strip() else line.strip()
            vocab[token] = index
    return vocab


def _vector_to_bytes(vector: np.ndarray) -> bytes:
    clipped = np.clip(np.rint(vector[:, 0] * 255.0), 0, 255).astype(np.uint8)
    return clipped.tobytes()


def _hex_bigram_tokens(payload: bytes, max_tokens: int) -> list[str]:
    hex_string = payload.hex()
    if len(hex_string) < 2:
        return []
    tokens = [hex_string[index : index + 2] for index in range(len(hex_string) - 1)]
    return tokens[:max_tokens]


def _tokenize_vectors(vectors: np.ndarray, vocab: dict[str, int], seq_length: int) -> np.ndarray:
    cls_id = vocab["[CLS]"]
    sep_id = vocab["[SEP]"]
    pad_id = vocab["[PAD]"]
    unk_id = vocab["[UNK]"]
    body_length = max(seq_length - 2, 0)

    encoded = np.full((len(vectors), seq_length), pad_id, dtype=np.int64)
    for row_index, vector in enumerate(vectors):
        payload = _vector_to_bytes(vector)
        tokens = _hex_bigram_tokens(payload, max_tokens=body_length)
        ids = [cls_id] + [vocab.get(token, unk_id) for token in tokens] + [sep_id]
        ids = ids[:seq_length]
        encoded[row_index, : len(ids)] = np.array(ids, dtype=np.int64)
    return encoded


class HexTransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        seq_length: int,
        hidden_size: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
        self.position_embedding = nn.Embedding(seq_length, hidden_size)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(input_ids.size(1), device=input_ids.device).unsqueeze(0)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        padding_mask = input_ids.eq(0)
        x = self.encoder(x, src_key_padding_mask=padding_mask)
        x = self.norm(x[:, 0, :])
        x = self.dropout(x)
        return self.classifier(x)


def _evaluate(y_true: np.ndarray, y_pred: np.ndarray, label_names: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(range(len(label_names)))).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=label_names,
            output_dict=True,
            zero_division=0,
        ),
    }


def _summarize_costs(
    payload_lengths: np.ndarray,
    value_changed_bytes: np.ndarray,
    position_changed_bytes: np.ndarray,
    touched_bytes: np.ndarray,
) -> dict:
    safe_lengths = np.maximum(payload_lengths.astype(np.float64), 1.0)
    return {
        "samples": int(len(payload_lengths)),
        "payload_length_mean": float(np.mean(payload_lengths)),
        "value_changed_bytes_mean": float(np.mean(value_changed_bytes)),
        "position_changed_bytes_mean": float(np.mean(position_changed_bytes)),
        "touched_bytes_mean": float(np.mean(touched_bytes)),
        "value_change_ratio_mean": float(np.mean(value_changed_bytes.astype(np.float64) / safe_lengths)),
        "position_change_ratio_mean": float(np.mean(position_changed_bytes.astype(np.float64) / safe_lengths)),
        "touched_ratio_mean": float(np.mean(touched_bytes.astype(np.float64) / safe_lengths)),
    }


def _write_prediction_csv(
    path: Path,
    sample_ids: list[str],
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_morphed: np.ndarray,
    label_names: list[str],
    payload_lengths: np.ndarray,
    value_changed_bytes: np.ndarray,
    position_changed_bytes: np.ndarray,
    touched_bytes: np.ndarray,
) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "sample_id",
                "true_label",
                "clean_prediction",
                "morphed_prediction",
                "clean_correct",
                "morphed_correct",
                "prediction_flipped",
                "payload_length",
                "value_changed_bytes",
                "position_changed_bytes",
                "touched_bytes",
                "value_change_ratio",
                "position_change_ratio",
                "touched_ratio",
            ]
        )
        for row in zip(
            sample_ids,
            y_true,
            y_pred_clean,
            y_pred_morphed,
            payload_lengths,
            value_changed_bytes,
            position_changed_bytes,
            touched_bytes,
        ):
            sample_id, truth, clean_pred, morphed_pred, length, value_changed, position_changed, touched = row
            safe_length = max(int(length), 1)
            writer.writerow(
                [
                    sample_id,
                    label_names[int(truth)],
                    label_names[int(clean_pred)],
                    label_names[int(morphed_pred)],
                    int(clean_pred == truth),
                    int(morphed_pred == truth),
                    int(clean_pred != morphed_pred),
                    int(length),
                    int(value_changed),
                    int(position_changed),
                    int(touched),
                    float(value_changed) / safe_length,
                    float(position_changed) / safe_length,
                    float(touched) / safe_length,
                ]
            )


def _write_confusion_csv(path: Path, matrix: list[list[int]], label_names: list[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true/pred"] + label_names)
        for label_name, row in zip(label_names, matrix):
            writer.writerow([label_name] + row)


def _write_summary_markdown(path: Path, metrics: dict) -> None:
    clean = metrics["clean_test"]
    morphed = metrics["morphed_test"]
    cost = metrics["perturbation_cost"]["test"]
    model_cfg = metrics["model"]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Experiment Summary\n\n")
        handle.write(f"- Eval artifact: `{metrics['eval_artifact']}`\n")
        handle.write(f"- Model family: `{model_cfg['family']}`\n")
        handle.write(f"- Vocab path: `{model_cfg['vocab_path']}`\n")
        handle.write(f"- Sequence length: `{model_cfg['seq_length']}`\n")
        handle.write(f"- Hidden size: `{model_cfg['hidden_size']}`\n")
        handle.write(f"- Layers: `{model_cfg['num_layers']}`\n")
        handle.write(f"- Heads: `{model_cfg['num_heads']}`\n")
        handle.write(f"- Train size: `{metrics['train_size']}`\n")
        handle.write(f"- Test size: `{metrics['test_size']}`\n")
        handle.write(f"- Classes: `{len(metrics['labels'])}`\n")
        handle.write(f"- Clean accuracy: `{clean['accuracy']:.4f}`\n")
        handle.write(f"- Clean macro-F1: `{clean['macro_f1']:.4f}`\n")
        handle.write(f"- Morphed accuracy: `{morphed['accuracy']:.4f}`\n")
        handle.write(f"- Morphed macro-F1: `{morphed['macro_f1']:.4f}`\n")
        handle.write(f"- Attack success rate: `{metrics['attack_success_rate']:.4f}`\n")
        handle.write(f"- Clean-to-morphed flip rate: `{metrics['clean_to_morphed_flip_rate']:.4f}`\n")
        handle.write(f"- Mean value-change ratio: `{cost['value_change_ratio_mean']:.4f}`\n")
        handle.write(f"- Mean position-change ratio: `{cost['position_change_ratio_mean']:.4f}`\n")
        handle.write(f"- Mean touched ratio: `{cost['touched_ratio_mean']:.4f}`\n")


def run_hex_transformer_experiment(
    eval_artifact: Path,
    output_dir: Path,
    vocab_path: Path,
    seq_length: int = 258,
    hidden_size: int = 128,
    num_heads: int = 4,
    num_layers: int = 2,
    dropout: float = 0.1,
    epochs: int = 5,
    batch_size: int = 64,
    learning_rate: float = 1e-3,
    seed: int = 42,
    model_family: str = "etbert-like-hex-transformer",
    model_label: str = "ET-BERT-Style Hex Transformer",
    model_config_path: Path | None = None,
    model_checkpoint_name: str = "etbert_like.pt",
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(eval_artifact, allow_pickle=False)
    label_names = data["label_names"].tolist()
    test_sample_ids = data["test_sample_ids"].tolist()

    vocab = _load_vocab(vocab_path)
    x_train_ids = _tokenize_vectors(data["x_train"], vocab, seq_length=seq_length)
    x_test_clean_ids = _tokenize_vectors(data["x_test_clean"], vocab, seq_length=seq_length)
    x_test_morphed_ids = _tokenize_vectors(data["x_test_morphed"], vocab, seq_length=seq_length)
    y_train = data["y_train"].astype(np.int64)
    y_test = data["y_test"].astype(np.int64)
    test_payload_lengths = data["test_payload_lengths"].astype(np.int32)
    test_value_changed_bytes = data["test_value_changed_bytes"].astype(np.int32)
    test_position_changed_bytes = data["test_position_changed_bytes"].astype(np.int32)
    test_touched_bytes = data["test_touched_bytes"].astype(np.int32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HexTransformerClassifier(
        vocab_size=len(vocab),
        num_classes=len(label_names),
        seq_length=seq_length,
        hidden_size=hidden_size,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    train_dataset = TensorDataset(
        torch.from_numpy(x_train_ids),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    history = {"loss": []}
    for _ in range(epochs):
        model.train()
        loss_sum = 0.0
        sample_count = 0
        for input_ids, labels in train_loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * int(labels.size(0))
            sample_count += int(labels.size(0))
        history["loss"].append(loss_sum / max(sample_count, 1))

    def predict(encoded_inputs: np.ndarray) -> np.ndarray:
        model.eval()
        outputs = []
        loader = DataLoader(TensorDataset(torch.from_numpy(encoded_inputs)), batch_size=batch_size, shuffle=False)
        with torch.no_grad():
            for (input_ids,) in loader:
                logits = model(input_ids.to(device))
                outputs.append(torch.argmax(logits, dim=1).cpu().numpy())
        return np.concatenate(outputs, axis=0)

    clean_pred = predict(x_test_clean_ids)
    morphed_pred = predict(x_test_morphed_ids)

    clean_metrics = _evaluate(y_test, clean_pred, label_names)
    morphed_metrics = _evaluate(y_test, morphed_pred, label_names)
    clean_correct = clean_pred == y_test
    attack_success_rate = float(np.mean((morphed_pred != y_test)[clean_correct])) if np.any(clean_correct) else 0.0

    metrics = {
        "eval_artifact": str(eval_artifact),
        "output_dir": str(output_dir),
        "labels": label_names,
        "train_size": int(len(y_train)),
        "test_size": int(len(y_test)),
        "model": {
            "family": model_family,
            "label": model_label,
            "vocab_path": str(vocab_path),
            "config_path": str(model_config_path) if model_config_path is not None else None,
            "seq_length": seq_length,
            "hidden_size": hidden_size,
            "num_heads": num_heads,
            "num_layers": num_layers,
            "dropout": dropout,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
        },
        "clean_test": clean_metrics,
        "morphed_test": morphed_metrics,
        "attack_success_rate": attack_success_rate,
        "clean_to_morphed_flip_rate": float(np.mean(clean_pred != morphed_pred)),
        "perturbation_cost": {
            "test": _summarize_costs(
                test_payload_lengths,
                test_value_changed_bytes,
                test_position_changed_bytes,
                test_touched_bytes,
            )
        },
        "history": history,
    }

    torch.save(model.state_dict(), output_dir / model_checkpoint_name)
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    _write_prediction_csv(
        output_dir / "predictions.csv",
        test_sample_ids,
        y_test,
        clean_pred,
        morphed_pred,
        label_names,
        test_payload_lengths,
        test_value_changed_bytes,
        test_position_changed_bytes,
        test_touched_bytes,
    )
    _write_confusion_csv(output_dir / "confusion_clean.csv", clean_metrics["confusion_matrix"], label_names)
    _write_confusion_csv(output_dir / "confusion_morphed.csv", morphed_metrics["confusion_matrix"], label_names)
    _write_summary_markdown(output_dir / "summary.md", metrics)
    return metrics
