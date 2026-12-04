import pytest
import torch

from medcal.models import build_model


def test_resnet18_accepts_single_channel_64():
    model = build_model().eval()
    with torch.no_grad():
        logits = model(torch.randn(2, 1, 64, 64))
    assert logits.shape == (2, 2)


def test_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_model("vit")
