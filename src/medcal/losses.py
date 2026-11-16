from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def ugbs(
    probs: Tensor,
    targets: Tensor,
    alpha: float = 2.0,
    beta: float = 2.0,
    eps: float = 1e-8,
) -> Tensor:
    """Generalized Brier uncertainty for softmax probabilities.

    Args:
        probs: Shape ``(n_samples, n_classes)`` with rows summing to one.
        targets: One-hot targets with the same shape as ``probs``.
        alpha: Norm order applied over classes.
        beta: Outer exponent.
        eps: Stabilizer added before the root.

    Returns:
        Shape ``(n_samples,)`` uncertainty weights.
    """
    diff = (probs - targets).abs()
    norm = (diff.pow(alpha).sum(dim=1) + eps).pow(1.0 / alpha)
    return norm.pow(beta)


def focal_loss(
    logits: Tensor,
    targets: Tensor,
    gamma: float = 2.0,
    alpha: float = 1.0,
) -> Tensor:
    """Focal loss with a scalar weight; ``alpha=1`` disables weighting."""
    cross_entropy = F.cross_entropy(logits, targets, reduction="none")
    pt = torch.exp(-cross_entropy)
    loss = alpha * (1.0 - pt).pow(gamma) * cross_entropy
    return loss.mean()


def bsce_gra_loss(
    logits: Tensor,
    targets: Tensor,
    alpha: float = 2.0,
    beta: float = 2.0,
    detach: bool = True,
) -> Tensor:
    """BSCE-GRA loss with an optional stop-gradient on the sample weights.

    ``detach=True`` reproduces the paper's stop-gradient form. Setting it to
    ``False`` is the course ablation; the two versions must produce different
    gradients.
    """
    probs = logits.softmax(dim=1)
    onehot = F.one_hot(targets, logits.size(1)).float()
    weight = ugbs(probs, onehot, alpha=alpha, beta=beta)
    if detach:
        weight = weight.detach()
    cross_entropy = F.cross_entropy(logits, targets, reduction="none")
    return (weight * cross_entropy).mean()
