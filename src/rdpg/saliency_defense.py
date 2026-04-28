from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
import tensorflow as tf

from rdpg.artifacts import write_eval_artifact
from rdpg.dataset import build_packet_dataset, DatasetBundle
from rdpg.deeppacket import (
    _evaluate,
    _summarize_costs,
    _write_confusion_csv,
    _write_prediction_csv,
    _write_summary_markdown,
    build_deeppacket_model,
)
from rdpg.morphing import ReversibleMorpher


def _vector_to_bytes(x: np.ndarray) -> bytes:
    clipped = np.clip(np.rint(x[:, 0] * 255.0), 0, 255).astype(np.uint8)
    return clipped.tobytes()


def _bytes_to_vector(payload: bytes) -> np.ndarray:
    array = np.frombuffer(payload, dtype=np.uint8).astype(np.float32) / 255.0
    return array[:, np.newaxis]


def _compute_block_saliency(
    model: tf.keras.Model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    block_size: int,
    max_samples: int = 1024,
) -> np.ndarray:
    limit = min(len(x_train), max_samples)
    inputs = tf.convert_to_tensor(x_train[:limit])
    labels = tf.convert_to_tensor(y_train[:limit])

    with tf.GradientTape() as tape:
        tape.watch(inputs)
        logits = model(inputs, training=False)
        loss = tf.keras.losses.sparse_categorical_crossentropy(labels, logits)
        loss = tf.reduce_mean(loss)

    grads = tape.gradient(loss, inputs).numpy()
    saliency = np.mean(np.abs(grads[..., 0]), axis=0)

    block_count = len(saliency) // block_size
    if block_count <= 0:
        return np.array([], dtype=np.float32)

    saliency = saliency[: block_count * block_size]
    return saliency.reshape(block_count, block_size).mean(axis=1)


def _select_top_blocks(block_saliency: np.ndarray, edit_fraction: float) -> list[int]:
    if len(block_saliency) == 0 or edit_fraction <= 0.0:
        return []
    top_k = max(1, int(round(len(block_saliency) * edit_fraction)))
    top_k = min(top_k, len(block_saliency))
    ranked = np.argsort(block_saliency)[::-1]
    selected = np.sort(ranked[:top_k])
    return selected.tolist()


def _saliency_guided_transform(
    payload: bytes,
    selected_blocks: list[int],
    block_size: int,
    key: str,
) -> tuple[bytes, dict[str, int]]:
    if not selected_blocks:
        return payload, {
            "payload_length": len(payload),
            "value_changed_bytes": 0,
            "position_changed_bytes": 0,
            "touched_bytes": 0,
        }

    blocks = [payload[i * block_size : (i + 1) * block_size] for i in range(len(payload) // block_size)]
    tail = payload[len(blocks) * block_size :]
    selected_payload = [blocks[index] for index in selected_blocks]

    # Reuse the existing reversible primitive over the selected sub-sequence.
    helper = ReversibleMorpher(
        key=key,
        mode="prefix-xor-shuffle",
        block_size=block_size,
        edit_fraction=1.0,
    )
    stitched = b"".join(selected_payload)
    transformed = helper.transform(stitched, ctx=type("C", (), {"flow_id": b"saliency" * 4, "ordinal": 0})())
    transformed_blocks = [
        transformed[i * block_size : (i + 1) * block_size]
        for i in range(len(selected_blocks))
    ]

    new_blocks = list(blocks)
    for block_index, block_payload in zip(selected_blocks, transformed_blocks):
        new_blocks[block_index] = block_payload

    morphed = b"".join(new_blocks) + tail
    value_changed = sum(int(a != b) for a, b in zip(payload, morphed))
    touched = len(selected_blocks) * block_size
    position_changed = touched
    return morphed, {
        "payload_length": len(payload),
        "value_changed_bytes": value_changed,
        "position_changed_bytes": position_changed,
        "touched_bytes": touched,
    }


def run_saliency_guided_experiment(
    dataset_root: Path,
    output_dir: Path,
    key: str,
    block_size: int = 16,
    edit_fraction: float = 0.25,
    fixed_length: int = 1500,
    min_payload_bytes: int = 1,
    max_packets_per_class: int = 2000,
    epochs: int = 8,
    batch_size: int = 64,
    test_size: float = 0.2,
    seed: int = 42,
) -> dict:
    tf.keras.utils.set_random_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    identity = ReversibleMorpher(key=key, mode="identity", block_size=block_size, edit_fraction=0.0)
    bundle = build_packet_dataset(
        dataset_root=dataset_root,
        morpher=identity,
        fixed_length=fixed_length,
        min_payload_bytes=min_payload_bytes,
        max_packets_per_class=max_packets_per_class,
    )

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
    y_test = bundle.labels[test_idx]
    test_sample_ids = [bundle.sample_ids[index] for index in test_idx]
    test_payload_lengths = np.full(len(test_idx), fixed_length, dtype=np.int32)

    target = build_deeppacket_model(input_length=fixed_length, num_classes=len(bundle.label_names))
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)
    ]
    history = target.fit(
        x_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=2,
        callbacks=callbacks,
    )

    block_saliency = _compute_block_saliency(target, x_train, y_train, block_size=block_size)
    selected_blocks = _select_top_blocks(block_saliency, edit_fraction=edit_fraction)

    morphed_vectors = []
    value_changed_bytes = []
    position_changed_bytes = []
    touched_bytes = []
    for vector in x_test_clean:
        payload = _vector_to_bytes(vector)
        morphed, meta = _saliency_guided_transform(
            payload=payload,
            selected_blocks=selected_blocks,
            block_size=block_size,
            key=key,
        )
        morphed_vectors.append(_bytes_to_vector(morphed))
        value_changed_bytes.append(meta["value_changed_bytes"])
        position_changed_bytes.append(meta["position_changed_bytes"])
        touched_bytes.append(meta["touched_bytes"])

    x_test_morphed = np.stack(morphed_vectors).astype(np.float32)
    test_value_changed = np.array(value_changed_bytes, dtype=np.int32)
    test_position_changed = np.array(position_changed_bytes, dtype=np.int32)
    test_touched = np.array(touched_bytes, dtype=np.int32)

    clean_pred = np.argmax(target.predict(x_test_clean, verbose=0), axis=1)
    morphed_pred = np.argmax(target.predict(x_test_morphed, verbose=0), axis=1)

    clean_metrics = _evaluate(y_test, clean_pred, bundle.label_names)
    morphed_metrics = _evaluate(y_test, morphed_pred, bundle.label_names)

    clean_correct = clean_pred == y_test
    attack_success_rate = float(np.mean((morphed_pred != y_test)[clean_correct])) if np.any(clean_correct) else 0.0

    metrics = {
        "dataset_root": str(dataset_root),
        "output_dir": str(output_dir),
        "transform": {
            "mode": "saliency-guided-xor-shuffle",
            "block_size": block_size,
            "edit_fraction": edit_fraction,
            "fixed_length": fixed_length,
            "min_payload_bytes": min_payload_bytes,
            "max_packets_per_class": max_packets_per_class,
            "selected_blocks": selected_blocks,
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
                test_payload_lengths,
                test_value_changed,
                test_position_changed,
                test_touched,
            ),
            "test": _summarize_costs(
                test_payload_lengths,
                test_value_changed,
                test_position_changed,
                test_touched,
            )
        },
        "block_saliency": block_saliency.tolist(),
        "history": {
            key_name: [float(value) for value in values]
            for key_name, values in history.history.items()
        },
    }

    target.save(output_dir / "deeppacket_like.keras")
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
        test_value_changed,
        test_position_changed,
        test_touched,
    )
    _write_confusion_csv(output_dir / "confusion_clean.csv", clean_metrics["confusion_matrix"], bundle.label_names)
    _write_confusion_csv(output_dir / "confusion_morphed.csv", morphed_metrics["confusion_matrix"], bundle.label_names)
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
        test_value_changed_bytes=test_value_changed,
        test_position_changed_bytes=test_position_changed,
        test_touched_bytes=test_touched,
    )
    return metrics
