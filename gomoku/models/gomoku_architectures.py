"""五子棋架构对照。运行 python -m models.gomoku_architectures 查看两版的形状和参数量。"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class PlainBlock(nn.Module):
    """旧版的一个卷积块，输入和输出都是 [B, 16, 8, 8]。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(16, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 16, 3, padding=1)

    def forward(self, x):
        h = F.relu(self.conv1(x))
        return F.relu(self.conv2(h))


class PlainCNN(nn.Module):
    """与已发布的 gomoku-cnn.pt 权重兼容。"""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(3, 16, 3, padding=1)
        self.block1 = PlainBlock()
        self.block2 = PlainBlock()
        self.policy = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        h = F.relu(self.stem(x))       # [B, 16, 8, 8]
        h = self.block1(h)
        h = self.block2(h)
        scores = self.policy(h)        # [B, 1, 8, 8]
        return scores.flatten(1)       # [B, 64]


class ResidualBlock(nn.Module):
    """拟议版的一个残差块。BN 为每个通道做批归一化。"""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(32)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(x + h)           # 输入和分支逐元素相加


class GlobalResNet(nn.Module):
    """拟议版，四个残差块、全局池化和逐格策略头。"""

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32), nn.ReLU(),
        )
        self.blocks = nn.Sequential(*(ResidualBlock() for _ in range(4)))
        self.policy = nn.Sequential(
            nn.Conv2d(96, 32, 1), nn.ReLU(), nn.Conv2d(32, 1, 1)
        )

    def forward(self, x):
        h = self.blocks(self.stem(x))  # [B, 32, 8, 8]
        avg = h.mean(dim=(2, 3), keepdim=True)
        peak = h.amax(dim=(2, 3), keepdim=True)
        # 两个全局向量各有 32 个数，广播给每个位置。
        features = torch.cat(
            [h, avg.expand_as(h), peak.expand_as(h)], dim=1
        )                              # [B, 96, 8, 8]
        return self.policy(features).flatten(1)


def legal_scores(logits, board):
    occupied = board[:, :2].bool().any(dim=1).flatten(1)
    return logits.masked_fill(occupied, -torch.inf)


def example_board():
    rows = (
        ".XX.XX..", "........", "......O.", ".....O..",
        "..X.....", ".O......", "OO.O..O.", "....X...",
    )
    board = torch.zeros(1, 3, 8, 8)
    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            if cell in ("X", "O"):
                channel = 0 if cell == "X" else 1
                board[0, channel, r, c] = 1
    board[0, 2, 6, 0] = 1              # 上一手 A7
    return board


@torch.inference_mode()
def main():
    torch.manual_seed(42)
    board = example_board()
    old = PlainCNN().eval()
    new = GlobalResNet().eval()
    weights = Path(__file__).resolve().parents[1] / "weights" / "gomoku-cnn.pt"
    if weights.is_file():
        old.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    for model in (old, new):
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{type(model).__name__}: {n_params:,} parameters")
        print(f"  {list(board.shape)} -> {list(model(board).shape)}")
    if weights.is_file():
        logits = old(board)
        move = legal_scores(logits, board).argmax(dim=1).item()
        row, col = divmod(move, 8)
        print(f"旧版实测落点 {chr(65 + col)}{row + 1}，logit = {logits[0, move]:.4f}")
    else:
        print("将旧版权重 gomoku-cnn.pt 放到项目的 weights 文件夹，即可复现实测落点。")
    print("新版使用随机初始化，仅验证形状。")


if __name__ == "__main__":
    main()
