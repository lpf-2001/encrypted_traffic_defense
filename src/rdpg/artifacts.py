from __future__ import annotations

from pathlib import Path

import numpy as np


def write_eval_artifact(
    path: Path,
    *,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test_clean: np.ndarray,
    x_test_morphed: np.ndarray,
    y_test: np.ndarray,
    label_names: list[str],
    test_sample_ids: list[str],
    test_payload_lengths: np.ndarray,
    test_value_changed_bytes: np.ndarray,
    test_position_changed_bytes: np.ndarray,
    test_touched_bytes: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x_train=x_train.astype(np.float32),
        y_train=y_train.astype(np.int64),
        x_test_clean=x_test_clean.astype(np.float32),
        x_test_morphed=x_test_morphed.astype(np.float32),
        y_test=y_test.astype(np.int64),
        label_names=np.array(label_names, dtype="<U128"),
        test_sample_ids=np.array(test_sample_ids, dtype="<U512"),
        test_payload_lengths=test_payload_lengths.astype(np.int32),
        test_value_changed_bytes=test_value_changed_bytes.astype(np.int32),
        test_position_changed_bytes=test_position_changed_bytes.astype(np.int32),
        test_touched_bytes=test_touched_bytes.astype(np.int32),
    )
