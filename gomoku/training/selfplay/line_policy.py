"""共享的五格线段编码器。每个空点汇集经过它的完整线段的最高评分。"""
from functools import lru_cache

import torch
from torch import nn
from torch.nn import functional as F

from models.board import five_cell_windows


@lru_cache(maxsize=16)
@torch.inference_mode(False)
def line_geometry(size, device):
    windows = list(five_cell_windows(size))
    if not windows:
        raise ValueError("棋盘边长至少为 5")
    slots = [[] for _ in range(size * size)]
    for line, cells in enumerate(windows):
        for offset, cell in enumerate(cells):
            slots[cell].append(5 * line + offset)
    width = max(map(len, slots))
    sentinel = 5 * len(windows)
    indices = [row + [sentinel] * (width - len(row)) for row in slots]
    return torch.tensor(windows, device=device), torch.tensor(indices, device=device)


class LinePolicy(nn.Module):
    context_bound = 2.0

    def __init__(self):
        super().__init__()
        # 对每条线共享，等价于一个覆盖五格的卷积，再逐线读出五个位置的分数。
        self.encoder = nn.Sequential(nn.Linear(10, 32), nn.ReLU(), nn.Linear(32, 5))
        powers = 3 ** torch.arange(5)
        digits = torch.arange(3**5)[:, None] // powers % 3
        self.register_buffer("powers", powers, persistent=False)
        self.register_buffer("patterns", torch.cat((digits == 1, digits == 2), dim=1).float(), persistent=False)
        self.register_buffer("reversed_ids", digits.flip(1) @ powers, persistent=False)

    def pattern_scores(self):
        # 正反读同一条线，反向输出也要翻回原来的格子编号。
        raw = self.encoder(self.patterns)
        return (raw + raw[self.reversed_ids].flip(1)) * 0.5

    def forward(self, x, context):
        size = x.shape[-1]
        windows, slots = line_geometry(size, x.device)
        cells = (x[:, 0] + 2 * x[:, 1]).long().flatten(1)
        ids = (cells[:, windows] * self.powers).sum(-1)
        scores = self.pattern_scores()[ids].flatten(1)
        padded = F.pad(scores, (0, 1), value=-torch.inf)
        local = padded[:, slots].amax(-1)
        bound = self.context_bound
        return local + bound * torch.tanh(context / bound)
