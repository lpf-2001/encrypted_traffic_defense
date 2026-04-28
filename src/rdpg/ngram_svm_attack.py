from __future__ import annotations

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


def _vector_to_payload_string(vector: np.ndarray, max_bytes: int | None = None) -> str:
    byte_values = np.clip(np.rint(vector[:, 0] * 255.0), 0, 255).astype(np.uint8)
    if max_bytes is not None:
        byte_values = byte_values[:max_bytes]
    return " ".join(f"{value:02x}" for value in byte_values.tolist())


def _vectors_to_corpus(vectors: np.ndarray, max_bytes: int | None = None) -> list[str]:
    return [_vector_to_payload_string(vector, max_bytes=max_bytes) for vector in vectors]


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
        handle.write(f"- Byte budget: `{model_cfg['max_bytes']}`\n")
        handle.write(f"- N-gram range: `{tuple(model_cfg['ngram_range'])}`\n")
        handle.write(f"- Max features: `{model_cfg['max_features']}`\n")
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


def run_ngram_svm_experiment(
    eval_artifact: Path,
    output_dir: Path,
    max_bytes: int = 512,
    ngram_min: int = 1,
    ngram_max: int = 2,
    max_features: int = 50000,
    c_value: float = 1.0,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(eval_artifact, allow_pickle=False)
    label_names = data["label_names"].tolist()
    test_sample_ids = data["test_sample_ids"].tolist()

    x_train_corpus = _vectors_to_corpus(data["x_train"], max_bytes=max_bytes)
    x_test_clean_corpus = _vectors_to_corpus(data["x_test_clean"], max_bytes=max_bytes)
    x_test_morphed_corpus = _vectors_to_corpus(data["x_test_morphed"], max_bytes=max_bytes)
    y_train = data["y_train"].astype(np.int64)
    y_test = data["y_test"].astype(np.int64)
    test_payload_lengths = data["test_payload_lengths"].astype(np.int32)
    test_value_changed_bytes = data["test_value_changed_bytes"].astype(np.int32)
    test_position_changed_bytes = data["test_position_changed_bytes"].astype(np.int32)
    test_touched_bytes = data["test_touched_bytes"].astype(np.int32)

    model = Pipeline(
        [
            (
                "vectorizer",
                TfidfVectorizer(
                    analyzer="word",
                    token_pattern=r"(?u)\b[0-9a-f]{2}\b",
                    ngram_range=(ngram_min, ngram_max),
                    lowercase=False,
                    max_features=max_features,
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LinearSVC(C=c_value)),
        ]
    )
    model.fit(x_train_corpus, y_train)

    clean_pred = model.predict(x_test_clean_corpus)
    morphed_pred = model.predict(x_test_morphed_corpus)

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
            "family": "byte-ngram-linear-svm",
            "label": "Byte N-Gram Linear SVM",
            "max_bytes": max_bytes,
            "ngram_range": [ngram_min, ngram_max],
            "max_features": max_features,
            "c_value": c_value,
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
    }

    joblib.dump(model, output_dir / "ngram_svm_attack.joblib")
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
