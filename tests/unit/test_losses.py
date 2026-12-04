import pytest
import torch
import torch.nn.functional as F

from medcal.losses import bsce_gra_loss, build_loss, focal_loss, ugbs


def test_ugbs_matches_hand_computed_value():
    probs = torch.tensor([[0.8, 0.2]])
    targets = torch.tensor([[1.0, 0.0]])
    value = ugbs(probs, targets, alpha=2.0, beta=2.0, eps=0.0)
    assert torch.isclose(value, torch.tensor([0.08])).item()


def test_focal_with_gamma_zero_equals_cross_entropy():
    torch.manual_seed(1)
    logits = torch.randn(5, 3)
    targets = torch.tensor([0, 1, 2, 1, 0])
    expected = F.cross_entropy(logits, targets)
    assert torch.isclose(focal_loss(logits, targets, gamma=0.0), expected).item()


def test_bsce_gra_loss_is_finite():
    torch.manual_seed(2)
    logits = torch.randn(8, 2, requires_grad=True)
    targets = torch.tensor([0, 1, 0, 1, 1, 0, 1, 0])
    loss = bsce_gra_loss(logits, targets)
    assert torch.isfinite(loss).item()


def _grad_norm(detach: bool) -> torch.Tensor:
    torch.manual_seed(0)
    logits = torch.randn(4, 2, requires_grad=True)
    targets = torch.tensor([0, 1, 0, 1])
    loss = bsce_gra_loss(logits, targets, detach=detach)
    (gradient,) = torch.autograd.grad(loss, logits)
    return gradient.norm()


def test_detach_changes_gradient():
    assert not torch.allclose(_grad_norm(True), _grad_norm(False))


def test_build_loss_accepts_every_configured_loss():
    logits = torch.randn(6, 2)
    targets = torch.tensor([0, 1, 0, 1, 0, 1])
    configs = {
        "ce": {},
        "focal": {"gamma": 2.0, "alpha": 1.0},
        "bsce_gra": {"alpha": 2.0, "beta": 4.0, "detach": True},
    }
    for name, params in configs.items():
        loss = build_loss(name, params)(logits, targets)
        assert loss.ndim == 0
        assert torch.isfinite(loss)


def test_build_loss_rejects_unknown_name():
    with pytest.raises(ValueError):
        build_loss("mse")
