from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def load_numpy_split(data_dir: Path, split: str, normalize: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.load(data_dir / f"x_{split}.npy").astype(np.float32 if normalize else np.int64)
    y = np.load(data_dir / f"y_{split}.npy").astype(np.int64)
    if normalize:
        x = x / 256.0
    return torch.from_numpy(x), torch.from_numpy(y)


def make_loader(
    data_dir: Path,
    split: str,
    batch_size: int,
    shuffle: bool,
    normalize: bool = False,
) -> DataLoader:
    x, y = load_numpy_split(data_dir, split, normalize=normalize)
    dataset = TensorDataset(x, y)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
