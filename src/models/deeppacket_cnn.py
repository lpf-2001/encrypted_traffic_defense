from __future__ import annotations

import torch
from torch import nn


class DeepPacketCNN(nn.Module):
    """PyTorch port of the CNN branch used in the original DeepPacket codebase."""

    def __init__(
        self,
        input_size: int,
        num_classes: int,
        dropout: float = 0.05,
        dense_dims: list[int] | None = None,
    ) -> None:
        super().__init__()
        if dense_dims is None:
            dense_dims = [600, 500, 400, 300, 200, 100, 50]

        self.features = nn.Sequential(
            nn.Conv1d(1, 200, kernel_size=5),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(200, 100, kernel_size=4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=2),
        )

        with torch.no_grad():
            sample = torch.zeros(1, 1, input_size, dtype=torch.float32)
            flattened_dim = self.features(sample).flatten(1).shape[1]

        classifier_layers: list[nn.Module] = [nn.Flatten()]
        current_dim = flattened_dim
        for hidden_dim in dense_dims:
            classifier_layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim
        classifier_layers.append(nn.Linear(current_dim, num_classes))
        self.classifier = nn.Sequential(*classifier_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(f"Expected input with 2 or 3 dims, got shape {tuple(x.shape)}")
        x = self.features(x)
        return self.classifier(x)
