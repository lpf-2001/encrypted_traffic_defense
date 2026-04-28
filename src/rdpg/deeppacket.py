from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras import layers, models

from rdpg.artifacts import write_eval_artifact
from rdpg.dataset import build_packet_dataset
from rdpg.dataset import DatasetBundle
from rdpg.morphing import ReversibleMorpher


def build_deeppacket_model(input_length: int, num_classes: int) -> tf.keras.Model:
    inputs = layers.Input(shape=(input_length, 1))

    x = layers.Conv1D(200, 5, padding="same", activation="relu")(inputs)
    x = layers.MaxPooling1D(pool_size=3)(x)
    x = layers.Conv1D(200, 4, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=3)(x)
    x = layers.Conv1D(100, 3, padding="same", activation="relu")(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="deeppacket_like")
    try:
        optimizer = tf.keras.optimizers.legacy.Adam(learning_rate=1e-3)
    except AttributeError:
        optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)

    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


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
        for (
            sample_id,
            truth,
            clean_pred,
            morphed_pred,
            payload_length,
            value_changed,
            position_changed,
            touched,
        ) in zip(
            sample_ids,
            y_true,
            y_pred_clean,
            y_pred_morphed,
            payload_lengths,
            value_changed_bytes,
            position_changed_bytes,
            touched_bytes,
        ):
            length = max(int(payload_length), 1)
            writer.writerow(
                [
                    sample_id,
                    label_names[int(truth)],
                    label_names[int(clean_pred)],
                    label_names[int(morphed_pred)],
                    int(clean_pred == truth),
                    int(morphed_pred == truth),
                    int(clean_pred != morphed_pred),
                    int(payload_length),
                    int(value_changed),
                    int(position_changed),
                    int(touched),
                    float(value_changed) / length,
                    float(position_changed) / length,
                    float(touched) / length,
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
    transform = metrics["transform"]
    cost = metrics["perturbation_cost"]["dataset"]
    with path.open("w", encoding="utf-8") as handle:
        handle.write("# Experiment Summary\n\n")
        handle.write(f"- Dataset: `{metrics['dataset_root']}`\n")
        handle.write(f"- Train size: `{metrics['train_size']}`\n")
        handle.write(f"- Test size: `{metrics['test_size']}`\n")
        handle.write(f"- Classes: `{len(metrics['labels'])}`\n")
        handle.write(f"- Morph mode: `{transform['mode']}`\n")
        handle.write(f"- Block size: `{transform['block_size']}`\n")
        handle.write(f"- Fixed length: `{transform['fixed_length']}`\n")
        handle.write(f"- Max packets per class: `{transform['max_packets_per_class']}`\n")
        handle.write(f"- Clean accuracy: `{clean['accuracy']:.4f}`\n")
        handle.write(f"- Clean macro-F1: `{clean['macro_f1']:.4f}`\n")
        handle.write(f"- Morphed accuracy: `{morphed['accuracy']:.4f}`\n")
        handle.write(f"- Morphed macro-F1: `{morphed['macro_f1']:.4f}`\n")
        handle.write(f"- Attack success rate: `{metrics['attack_success_rate']:.4f}`\n")
        handle.write(f"- Clean-to-morphed flip rate: `{metrics['clean_to_morphed_flip_rate']:.4f}`\n")
        handle.write(f"- Mean value-change ratio: `{cost['value_change_ratio_mean']:.4f}`\n")
        handle.write(f"- Mean position-change ratio: `{cost['position_change_ratio_mean']:.4f}`\n")
        handle.write(f"- Mean touched ratio: `{cost['touched_ratio_mean']:.4f}`\n\n")
        handle.write("## Per-class sample counts\n\n")
        for label_name, count in metrics["counts_per_class"].items():
            handle.write(f"- `{label_name}`: `{count}`\n")


def _summarize_costs(
    payload_lengths: np.ndarray,
    value_changed_bytes: np.ndarray,
    position_changed_bytes: np.ndarray,
    touched_bytes: np.ndarray,
) -> dict:
    safe_lengths = np.maximum(payload_lengths.astype(np.float64), 1.0)
    value_change_ratio = value_changed_bytes.astype(np.float64) / safe_lengths
    position_change_ratio = position_changed_bytes.astype(np.float64) / safe_lengths
    touched_ratio = touched_bytes.astype(np.float64) / safe_lengths

    return {
        "samples": int(len(payload_lengths)),
        "payload_length_mean": float(np.mean(payload_lengths)),
        "value_changed_bytes_mean": float(np.mean(value_changed_bytes)),
        "position_changed_bytes_mean": float(np.mean(position_changed_bytes)),
        "touched_bytes_mean": float(np.mean(touched_bytes)),
        "value_change_ratio_mean": float(np.mean(value_change_ratio)),
        "position_change_ratio_mean": float(np.mean(position_change_ratio)),
        "touched_ratio_mean": float(np.mean(touched_ratio)),
    }


def run_deeppacket_experiment(
    dataset_root: Path,
    output_dir: Path,
    key: str,
    mode: str = "xor-shuffle",
    block_size: int = 16,
    edit_fraction: float = 1.0,
    fixed_length: int = 1500,
    min_payload_bytes: int = 1,
    max_packets_per_class: int = 2000,
    epochs: int = 8,
    batch_size: int = 64,
    test_size: float = 0.2,
    seed: int = 42,
    dataset_cache_path: Path | None = None,
) -> dict:
    tf.keras.utils.set_random_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    if dataset_cache_path is not None and dataset_cache_path.exists():
        bundle = DatasetBundle.load(dataset_cache_path)
    else:
        morpher = ReversibleMorpher(
            key=key,
            mode=mode,
            block_size=block_size,
            edit_fraction=edit_fraction,
        )
        bundle = build_packet_dataset(
            dataset_root=dataset_root,
            morpher=morpher,
            fixed_length=fixed_length,
            min_payload_bytes=min_payload_bytes,
            max_packets_per_class=max_packets_per_class,
        )
        if dataset_cache_path is not None:
            bundle.save(dataset_cache_path)

    indices = np.arange(len(bundle.labels))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=bundle.labels,
    )

    x_train = bundle.clean_features[train_idx]
    y_train = bundle.labels[train_idx]
    x_test_clean = bundle.clean_features[test_idx]
    x_test_morphed = bundle.morphed_features[test_idx]
    y_test = bundle.labels[test_idx]
    test_sample_ids = [bundle.sample_ids[index] for index in test_idx]
    test_payload_lengths = bundle.payload_lengths[test_idx]
    test_value_changed_bytes = bundle.value_changed_bytes[test_idx]
    test_position_changed_bytes = bundle.position_changed_bytes[test_idx]
    test_touched_bytes = bundle.touched_bytes[test_idx]

    model = build_deeppacket_model(input_length=fixed_length, num_classes=len(bundle.label_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=2,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
        callbacks=callbacks,
    )

    clean_pred = np.argmax(model.predict(x_test_clean, verbose=0), axis=1)
    morphed_pred = np.argmax(model.predict(x_test_morphed, verbose=0), axis=1)

    clean_metrics = _evaluate(y_test, clean_pred, bundle.label_names)
    morphed_metrics = _evaluate(y_test, morphed_pred, bundle.label_names)

    clean_correct = clean_pred == y_test
    morphed_wrong = morphed_pred != y_test
    if np.any(clean_correct):
        attack_success_rate = float(np.mean(morphed_wrong[clean_correct]))
    else:
        attack_success_rate = 0.0

    metrics = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "dataset_cache_path": str(dataset_cache_path) if dataset_cache_path is not None else None,
        "transform": {
            "mode": mode,
            "block_size": block_size,
            "edit_fraction": edit_fraction,
            "fixed_length": fixed_length,
            "min_payload_bytes": min_payload_bytes,
            "max_packets_per_class": max_packets_per_class,
        },
        "labels": bundle.label_names,
        "counts_per_class": bundle.counts_per_class,
        "train_size": int(len(train_idx)),
        "test_size": int(len(test_idx)),
        "clean_test": clean_metrics,
        "morphed_test": morphed_metrics,
        "attack_success_rate": attack_success_rate,
        "clean_to_morphed_flip_rate": float(np.mean(clean_pred != morphed_pred)),
        "perturbation_cost": {
            "dataset": _summarize_costs(
                bundle.payload_lengths,
                bundle.value_changed_bytes,
                bundle.position_changed_bytes,
                bundle.touched_bytes,
            ),
            "test": _summarize_costs(
                test_payload_lengths,
                test_value_changed_bytes,
                test_position_changed_bytes,
                test_touched_bytes,
            ),
        },
        "history": {
            key_name: [float(value) for value in values]
            for key_name, values in history.history.items()
        },
    }

    model.save(output_dir / "deeppacket_like.keras")
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, ensure_ascii=False)
    _write_prediction_csv(
        output_dir / "predictions.csv",
        test_sample_ids,
        y_test,
        clean_pred,
        morphed_pred,
        bundle.label_names,
        test_payload_lengths,
        test_value_changed_bytes,
        test_position_changed_bytes,
        test_touched_bytes,
    )
    _write_confusion_csv(
        output_dir / "confusion_clean.csv",
        clean_metrics["confusion_matrix"],
        bundle.label_names,
    )
    _write_confusion_csv(
        output_dir / "confusion_morphed.csv",
        morphed_metrics["confusion_matrix"],
        bundle.label_names,
    )
    _write_summary_markdown(output_dir / "summary.md", metrics)
    write_eval_artifact(
        output_dir / "evaluation_data.npz",
        x_train=x_train,
        y_train=y_train,
        x_test_clean=x_test_clean,
        x_test_morphed=x_test_morphed,
        y_test=y_test,
        label_names=bundle.label_names,
        test_sample_ids=test_sample_ids,
        test_payload_lengths=test_payload_lengths,
        test_value_changed_bytes=test_value_changed_bytes,
        test_position_changed_bytes=test_position_changed_bytes,
        test_touched_bytes=test_touched_bytes,
    )

    return metrics
