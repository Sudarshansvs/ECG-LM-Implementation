import torch
import torch.nn as nn


class ECGProjector(nn.Module):
    """
    Maps ECG encoder features into a language-model-compatible
    embedding dimension.

    This module implements the projection interface only.
    Semantic ECG-text alignment requires additional training.
    """

    def __init__(
        self,
        input_dim: int = 256,
        target_hidden_size: int = 4096,
    ):
        super().__init__()

        self.input_dim = input_dim
        self.target_hidden_size = target_hidden_size

        self.norm = nn.LayerNorm(input_dim)
        self.projection = nn.Linear(
            input_dim,
            target_hidden_size
        )

    def forward(self, ecg_features: torch.Tensor):
        """
        Input:  [batch_size, 256]
        Output: [batch_size, 1, target_hidden_size]
        """

        if ecg_features.ndim != 2:
            raise ValueError(
                "Expected ECG features with shape [batch, input_dim]"
            )

        if ecg_features.shape[-1] != self.input_dim:
            raise ValueError(
                f"Expected feature dimension {self.input_dim}, "
                f"got {ecg_features.shape[-1]}"
            )

        projected = self.projection(self.norm(ecg_features))

        # Represent the ECG embedding as one token.
        return projected.unsqueeze(1)