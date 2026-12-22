
import torch

from src.models.ecg_encoder import ECGResNet18
from src.models.ecg_projector import ECGProjector


def main():
    device = torch.device("cpu")

    # Match the actual encoder constructor.
    encoder = ECGResNet18(
        embedding_dim=256,
        num_classes=5,
    ).to(device)

    checkpoint = torch.load(
        "checkpoints/ecg_resnet18_best.pt",
        map_location=device,
        weights_only=False,
    )

    encoder.load_state_dict(checkpoint["model_state_dict"])
    encoder.eval()

    projector = ECGProjector(
        input_dim=256,
        target_hidden_size=4096,
    ).to(device)

    projector.eval()

    # Simulate a batch of two 12-lead ECG recordings.
    ecg = torch.randn(2, 12, 1000).to(device)

    with torch.no_grad():
        features = encoder.forward_features(ecg)
        projected = projector(features)

    print("ECG input shape:", tuple(ecg.shape))
    print("ECG feature shape:", tuple(features.shape))
    print("Projected shape:", tuple(projected.shape))

    assert features.shape == (2, 256)
    assert projected.shape == (2, 1, 4096)

    print("\nECG-to-language projection pipeline successful!")


if __name__ == "__main__":
    main()
