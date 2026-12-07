"""MLP、普通 CNN 与小型 ResNet 的 PyTorch 网络定义。"""
from collections import OrderedDict

from torch import nn

from models.board import BOARD_CELLS


class MLP(nn.Sequential):
    def __init__(self):
        super().__init__(OrderedDict([
            ("flatten", nn.Flatten()),
            ("hidden", nn.Linear(3 * BOARD_CELLS, 128)),
            ("relu", nn.ReLU()),
            ("policy", nn.Linear(128, BOARD_CELLS)),
        ]))


class ConvBlock(nn.Module):
    """Two same-shape convolutions, with an optional identity shortcut."""

    def __init__(self, channels, residual):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu2 = nn.ReLU()
        self.residual = residual

    def forward(self, x):
        features = self.conv2(self.relu1(self.conv1(x)))
        if self.residual:
            features = x + features
        return self.relu2(features)


def spatial_policy_layers(residual):
    channels = 16
    return OrderedDict([
        ("stem", nn.Conv2d(3, channels, 3, padding=1)),
        ("relu", nn.ReLU()),
        ("block1", ConvBlock(channels, residual)),
        ("block2", ConvBlock(channels, residual)),
        ("policy", nn.Conv2d(channels, 1, 1)),
        ("flatten", nn.Flatten()),
    ])


class CNN(nn.Sequential):
    def __init__(self):
        super().__init__(spatial_policy_layers(residual=False))


class ResNet(nn.Sequential):
    def __init__(self):
        super().__init__(spatial_policy_layers(residual=True))
