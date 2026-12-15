"""共享卷积与五格线段策略头。"""
from torch import nn

from training.selfplay.line_policy import LinePolicy


class ConvBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.relu2 = nn.ReLU()

    def forward(self, features):
        return self.relu2(self.conv2(self.relu1(self.conv1(features))))


class SelfPlayCNN(nn.Module):
    """输入己方、对方和上一手三张棋盘，输出各个格子的策略分数。"""

    def __init__(self):
        super().__init__()
        channels = 16
        self.features = nn.Sequential(
            nn.Conv2d(3, channels, 3, padding=1),
            nn.ReLU(),
            ConvBlock(channels),
            ConvBlock(channels),
        )
        self.policy = nn.Conv2d(channels, 1, 1)
        self.line = LinePolicy()

    @classmethod
    def from_weights(cls, weights):
        model = cls()
        model.load_state_dict(weights)
        return model

    def forward(self, boards):
        context = self.policy(self.features(boards)).flatten(1)
        return self.line(boards, context)
