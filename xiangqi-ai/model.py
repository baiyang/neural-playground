"""A shared residual network with a spatial policy and scalar value head."""
import numpy as np
import torch
from torch import nn


def conv_block(in_channels, out_channels, kernel):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.first = conv_block(channels, channels, 3)
        self.second = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return (x + self.second(self.first(x))).relu()


class XiangqiNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = conv_block(42, 64, 3)
        self.blocks = nn.Sequential(*(Residual(64) for _ in range(6)))
        self.policy = nn.Conv2d(64, 50, 1)
        self.value_conv = conv_block(64, 8, 1)
        self.value_dense = nn.Sequential(nn.Linear(720, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, board):
        features = self.blocks(self.stem(board))
        logits = self.policy(features).flatten(1)
        values = self.value_dense(self.value_conv(features).flatten(1)).tanh().squeeze(1)
        return logits, values


@torch.inference_mode()
def inference(model, states, actions):
    from board import encode

    device = next(model.parameters()).device
    boards = torch.from_numpy(encode([state.features() for state in states]))
    boards = boards.to(device=device, memory_format=torch.channels_last)
    width = max(map(len, actions))
    ids = np.zeros((len(actions), width), dtype=np.int64)
    for row, indices in zip(ids, actions, strict=True):
        row[:len(indices)] = indices
    indices = torch.from_numpy(ids).to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, values = model(boards)
    scores = logits.gather(1, indices).float().cpu().numpy()
    priors = []
    for row, indices in zip(scores, actions, strict=True):
        selected = row[:len(indices)]
        exp = selected - selected.max()
        exp = np.exp(exp)
        priors.append(exp / exp.sum())
    return priors, values.float().cpu().numpy()
