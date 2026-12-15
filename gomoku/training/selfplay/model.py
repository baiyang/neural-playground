"""共享卷积与五格线段策略头。"""
from torch import nn

from models.networks import CNN
from training.selfplay.line_policy import LinePolicy


class SelfPlayCNN(nn.Module):
    """输入己方、对方和上一手三张棋盘，输出各个格子的策略分数。"""

    def __init__(self):
        super().__init__()
        base = CNN()
        self.features = nn.Sequential(base.stem, base.relu, base.block1, base.block2)
        self.policy = base.policy
        self.line = LinePolicy()

    def load_policy_weights(self, weights):
        # 第 1700、1750 轮的原始文件里仍带有冻结的 value.* 张量。
        policy = {name: weight for name, weight in weights.items() if not name.startswith("value.")}
        self.load_state_dict(policy)

    @classmethod
    def from_weights(cls, weights):
        model = cls()
        model.load_policy_weights(weights)
        return model

    def forward(self, boards):
        context = self.policy(self.features(boards)).flatten(1)
        return self.line(boards, context)
