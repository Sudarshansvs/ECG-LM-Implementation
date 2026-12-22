import torch

from src.models.ecg_projector import ECGProjector


def test_projection_output_shape():
    projector = ECGProjector(256, 4096)
    output = projector(torch.randn(4, 256))
    assert output.shape == (4, 1, 4096)


def test_projection_supports_single_sample():
    projector = ECGProjector(256, 4096)
    output = projector(torch.randn(1, 256))
    assert output.shape == (1, 1, 4096)


def test_projection_rejects_wrong_input_dimension():
    projector = ECGProjector(256, 4096)

    try:
        projector(torch.randn(4, 128))
        assert False, "Expected ValueError"
    except ValueError:
        pass