from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

LossFn = Callable[[Tensor, Tensor], Tensor]


def build_loss(name: str, params: dict[str, Any] | None = None) -> LossFn:
    """根据配置返回接收 logits 和 targets 的损失函数。"""
    params = dict(params or {})
    if name == "ce":
        return F.cross_entropy
    if name == "focal":
        return partial(focal_loss, **params)
    if name == "bsce_gra":
        return partial(bsce_gra_loss, **params)
    raise ValueError(f"Unknown loss: {name}")


def ugbs(
    probs: Tensor,
    targets: Tensor,
    alpha: float = 2.0,
    beta: float = 2.0,
    eps: float = 1e-8,
) -> Tensor:
    """计算 softmax 概率的广义 Brier 不确定性。

    参数：
        probs: 形状为 ``(n_samples, n_classes)``，每行概率之和为 1。
        targets: 独热标签，形状与 ``probs`` 相同。
        alpha: 沿类别维度计算范数时使用的阶数。
        beta: 范数外层的乘方指数。
        eps: 开方前加入的数值稳定项。

    返回：
        形状为 ``(n_samples,)`` 的不确定性权重。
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
    """计算带标量权重的 Focal 损失，``alpha=1`` 时权重不改变损失。"""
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
    """计算 BSCE-GRA 损失，可对样本权重停止梯度。

    ``detach=True`` 对应论文的停止梯度形式。设为 ``False`` 时，
    样本权重也参与反向传播，用于消融对照。
    """
    probs = logits.softmax(dim=1)
    onehot = F.one_hot(targets, logits.size(1)).float()
    weight = ugbs(probs, onehot, alpha=alpha, beta=beta)
    if detach:
        weight = weight.detach()
    cross_entropy = F.cross_entropy(logits, targets, reduction="none")
    return (weight * cross_entropy).mean()
