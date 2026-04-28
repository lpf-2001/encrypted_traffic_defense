from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import tensorflow as tf
from tensorflow.keras import layers, models


def _vector_to_token_ids(vectors: np.ndarray) -> np.ndarray:
    byte_values = np.clip(np.rint(vectors[:, :, 0] * 255.0), 0, 255).astype(np.int32)
    return byte_values + 1


def build_bigru_model(
    seq_length: int,
    num_classes: int,
    embedding_dim: int = 32,
    gru_units: int = 64,
    dropout: float = 0.2,
) -> tf.keras.Model:
    inputs = layers.Input(shape=(seq_length,), dtype="int32")
    x = layers.Embedding(input_dim=257, output_dim=embedding_dim)(inputs)
    x = layers.Bidirectional(layers.GRU(gru_units, return_sequences=True, dropout=dropout))(x)
    x = layers.Bidirectional(layers.GRU(gru_units, dropout=dropout))(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs, name="bigru_byte_classifier")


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
        handle.write(f"- Sequence length: `{model_cfg['seq_length']}`\n")
        handle.write(f"- Embedding dim: `{model_cfg['embedding_dim']}`\n")
        handle.write(f"- GRU units: `{model_cfg['gru_units']}`\n")
        handle.write(f"- Dropout: `{model_cfg['dropout']}`\n")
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


def run_bigru_experiment(
    eval_artifact: Path,
    output_dir: Path,
    seq_length: int | None = None,
    embedding_dim: int = 32,
    gru_units: int = 64,
    dropout: float = 0.2,
    epochs: int = 5,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    seed: int = 42,
) -> dict:
    tf.keras.utils.set_random_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(eval_artifact, allow_pickle=False)
    label_names = data["label_names"].tolist()
    test_sample_ids = data["test_sample_ids"].tolist()

    x_train_ids = _vector_to_token_ids(data["x_train"])
    x_test_clean_ids = _vector_to_token_ids(data["x_test_clean"])
    x_test_morphed_ids = _vector_to_token_ids(data["x_test_morphed"])
    y_train = data["y_train"].astype(np.int64)
    y_test = data["y_test"].astype(np.int64)
    test_payload_lengths = data["test_payload_lengths"].astype(np.int32)
    test_value_changed_bytes = data["test_value_changed_bytes"].astype(np.int32)
    test_position_changed_bytes = data["test_position_changed_bytes"].astype(np.int32)
    test_touched_bytes = data["test_touched_bytes"].astype(np.int32)

    model_seq_length = int(x_train_ids.shape[1]) if seq_length is None else min(int(seq_length), int(x_train_ids.shape[1]))
    x_train_ids = x_train_ids[:, :model_seq_length]
    x_test_clean_ids = x_test_clean_ids[:, :model_seq_length]
    x_test_morphed_ids = x_test_morphed_ids[:, :model_seq_length]
    model = build_bigru_model(
        seq_length=model_seq_length,
        num_classes=len(label_names),
        embedding_dim=embedding_dim,
        gru_units=gru_units,
        dropout=dropout,
    )
    try:
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=learning_rate)
    except (AttributeError, ImportError):
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        x_train_ids,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=0,
    )

    clean_pred = np.argmax(model.predict(x_test_clean_ids, batch_size=batch_size, verbose=0), axis=1)
    morphed_pred = np.argmax(model.predict(x_test_morphed_ids, batch_size=batch_size, verbose=0), axis=1)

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
            "family": "bigru-byte",
            "label": "BiGRU Byte Sequence Classifier",
            "seq_length": model_seq_length,
            "embedding_dim": embedding_dim,
            "gru_units": gru_units,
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
        "history": {key: [float(v) for v in values] for key, values in history.history.items()},
    }

    model.save(output_dir / "bigru_attack.keras")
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
