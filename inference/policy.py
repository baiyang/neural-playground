"""加载棋手权重，用一次前向计算选择得分最高的空格。"""
from pathlib import Path

import torch

from models.networks import CNN

WEIGHTS = Path(__file__).resolve().parents[1] / "weights"
STAGES = {"old": "gomoku-cnn.pt", "tactics": "gomoku-cnn-tactics.pt",
          "experience": "gomoku-cnn-experience.pt"}


def load_policy(stage="experience"):
    model = CNN()
    model.load_state_dict(torch.load(WEIGHTS / STAGES[stage], map_location="cpu", weights_only=True))
    return model.eval()


def legal_logits(logits, boards):
    occupied = boards[:, :2].bool().any(dim=1).flatten(1)
    return logits.masked_fill(occupied, -torch.inf)


@torch.no_grad()
def predict_moves(model, boards):
    """Run one forward pass per batch and choose the best legal cell."""
    model.eval()
    return torch.cat([
        legal_logits(model(batch), batch).argmax(dim=1)
        for batch in boards.split(64)
    ])
