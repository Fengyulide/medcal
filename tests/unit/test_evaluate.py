import pytest
import torch
import torch.nn.functional as F

from medcal.evaluate import fit_temperature


def test_temperature_reduces_nll_and_preserves_predicted_class():
    logits = torch.tensor([[6.0, 0.0]] * 4)
    labels = torch.tensor([0, 0, 0, 1])

    temperature = fit_temperature(logits, labels)

    assert temperature == pytest.approx(6 / torch.log(torch.tensor(3.0)).item())
    assert F.cross_entropy(logits / temperature, labels) < F.cross_entropy(
        logits, labels
    )
    assert torch.equal(logits.argmax(dim=1), (logits / temperature).argmax(dim=1))
