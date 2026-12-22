import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.ecg_encoder import ECGResNet18


class ECGTextAlignmentModel(nn.Module):
    def __init__(
        self,
        encoder_checkpoint,
        embedding_dim=128,
        unfreeze_layer4=False,
    ):
        super().__init__()

        self.ecg_encoder = ECGResNet18(
            embedding_dim=256,
            num_classes=5,
        )

        checkpoint = torch.load(
            encoder_checkpoint,
            map_location="cpu",
            weights_only=False,
        )

        self.ecg_encoder.load_state_dict(
            checkpoint["model_state_dict"]
        )

        # Freeze the complete pretrained encoder first.
        for parameter in self.ecg_encoder.parameters():
            parameter.requires_grad = False

        # Optionally fine-tune only the final residual block.
        if unfreeze_layer4:
            for parameter in self.ecg_encoder.layer4.parameters():
                parameter.requires_grad = True

        self.ecg_projection = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, embedding_dim),
        )

        self.text_projection = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, embedding_dim),
        )

    def forward(self, ecg, text):
        # Keep frozen encoder BatchNorm statistics fixed.
        self.ecg_encoder.eval()

        # Enable gradients only when layer4 is trainable.
        encoder_trainable = any(
            p.requires_grad for p in self.ecg_encoder.parameters()
        )

        with torch.set_grad_enabled(encoder_trainable):
            ecg_features = self.ecg_encoder.forward_features(ecg)

        ecg_embedding = self.ecg_projection(ecg_features)
        text_embedding = self.text_projection(text)

        ecg_embedding = F.normalize(ecg_embedding, dim=-1)
        text_embedding = F.normalize(text_embedding, dim=-1)

        return ecg_embedding, text_embedding
