from __future__ import annotations

import torch.nn as nn
from torchvision.models import resnet18


def build_model(
    name: str = "resnet18", in_channels: int = 1, num_classes: int = 2
) -> nn.Module:
    if name != "resnet18":
        raise ValueError(f"Unsupported model: {name}")

    model = resnet18(weights=None, num_classes=num_classes)
    # 采用 CIFAR 风格的输入层，使特征图在 layer1 保持 64×64 分辨率。
    model.conv1 = nn.Conv2d(
        in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False
    )
    model.maxpool = nn.Identity()
    return model
