"""Model zoo for the FER2013 challenge.

The architectures here are deliberately ordered from *too small* to *well
regularised* so that the experiments tell a story:

1. ``tiny_cnn``      -- a 2-conv baseline. Expected to **underfit**.
2. ``baseline_cnn``  -- 3 conv blocks + BN, light dropout. A reasonable start.
3. ``vgg_style``     -- deeper VGG-like stack. Capacity to overfit if
   regularisation is removed.
4. ``resnet_mini``   -- residual connections, the strongest model.
5. ``overfit_mlp``   -- a giant fully-connected net with **no** regularisation,
   included on purpose to demonstrate severe **overfitting**.

Every model maps a ``(B, 1, 48, 48)`` tensor to ``(B, 7)`` logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .data import NUM_CLASSES


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class ConvBlock(nn.Module):
    """Conv -> BN -> ReLU, optionally repeated, followed by max-pool."""

    def __init__(self, in_ch, out_ch, n_convs=1, use_bn=True, dropout=0.0):
        super().__init__()
        layers = []
        c = in_ch
        for _ in range(n_convs):
            layers.append(nn.Conv2d(c, out_ch, kernel_size=3, padding=1, bias=not use_bn))
            if use_bn:
                layers.append(nn.BatchNorm2d(out_ch))
            layers.append(nn.ReLU(inplace=True))
            c = out_ch
        layers.append(nn.MaxPool2d(2))
        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    """Standard 2-conv residual block with a projection shortcut on stride/channel change."""

    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return self.relu(out)


# --------------------------------------------------------------------------- #
# Architectures
# --------------------------------------------------------------------------- #
class TinyCNN(nn.Module):
    """Smallest baseline: 2 conv layers + 1 FC. Used to demonstrate underfitting."""

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 24
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),  # 12
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 12 * 12, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class BaselineCNN(nn.Module):
    """3 conv blocks with BN + dropout, then a 2-layer classifier head."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3, fc_dropout=0.5, use_bn=True):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 32, n_convs=1, use_bn=use_bn, dropout=dropout),    # 24
            ConvBlock(32, 64, n_convs=1, use_bn=use_bn, dropout=dropout),   # 12
            ConvBlock(64, 128, n_convs=1, use_bn=use_bn, dropout=dropout),  # 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 6 * 6, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class VGGStyle(nn.Module):
    """Deeper VGG-like network (double-conv blocks). High capacity."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.4, fc_dropout=0.5, use_bn=True):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(1, 64, n_convs=2, use_bn=use_bn, dropout=dropout),     # 24
            ConvBlock(64, 128, n_convs=2, use_bn=use_bn, dropout=dropout),   # 12
            ConvBlock(128, 256, n_convs=3, use_bn=use_bn, dropout=dropout),  # 6
            ConvBlock(256, 256, n_convs=3, use_bn=use_bn, dropout=dropout),  # 3
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(fc_dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNetMini(nn.Module):
    """A small ResNet (3 stages of residual blocks) with global average pooling."""

    def __init__(self, num_classes=NUM_CLASSES, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.layer1 = nn.Sequential(ResidualBlock(64, 64), ResidualBlock(64, 64))
        self.layer2 = nn.Sequential(ResidualBlock(64, 128, stride=2), ResidualBlock(128, 128))
        self.layer3 = nn.Sequential(ResidualBlock(128, 256, stride=2), ResidualBlock(256, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.pool(x).flatten(1)
        return self.fc(self.dropout(x))


class OverfitMLP(nn.Module):
    """Huge fully-connected net with NO regularisation -- intentionally overfits.

    Treats the image as a flat 2304-vector. Included to make the
    overfitting/underfitting analysis concrete."""

    def __init__(self, num_classes=NUM_CLASSES, width=2048):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 48, width), nn.ReLU(inplace=True),
            nn.Linear(width, width), nn.ReLU(inplace=True),
            nn.Linear(width, width // 2), nn.ReLU(inplace=True),
            nn.Linear(width // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
_REGISTRY = {
    "tiny_cnn": TinyCNN,
    "baseline_cnn": BaselineCNN,
    "vgg_style": VGGStyle,
    "resnet_mini": ResNetMini,
    "overfit_mlp": OverfitMLP,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """Instantiate a model by name, passing through any extra kwargs it accepts."""
    if name not in _REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(_REGISTRY)}")
    cls = _REGISTRY[name]
    # Only forward kwargs the constructor actually understands.
    import inspect

    valid = set(inspect.signature(cls.__init__).parameters)
    filtered = {k: v for k, v in kwargs.items() if k in valid}
    return cls(**filtered)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
