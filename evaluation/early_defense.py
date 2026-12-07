"""用最终阶段保存的 491 种开局复测白棋第六手的纯策略防守。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from evaluation.size_transfer import direct_policy
from training.train_experience import ROOT, states_of

RUN = ROOT / "runs/selfplay-line16-terminal200"
BANK = RUN / "study-evaluation/sixth-move-openings.json"


def defense_points(board, size=16):
    """标记两端各有两个空位的黑三的两个直接防守点，只供评测。"""
    stones = np.argwhere(board.reshape(size, size) == 1)
    if len(stones) != 3:
        return ()
    left, center, right = stones
    delta = center - left
    if np.any(right - center != delta) or np.abs(delta).max() != 1:
        return ()
    points = center + np.array([-3, -2, 2, 3])[:, None] * delta
    if np.any((points < 0) | (points >= size)):
        return ()
    cells = points[:, 0] * size + points[:, 1]
    if np.any(board[cells] != 0):
        return ()
    return tuple(map(int, cells[1:3]))


@torch.inference_mode()
def evaluate(weights, openings):
    boards = np.zeros((len(openings), 256), dtype=np.int8)
    row = np.arange(len(boards))
    boards[row[:, None], openings] = [1, -1, 1, -1, 1]
    targets = [defense_points(board) for board in boards]
    if not all(targets):
        raise ValueError("题库包含不符合定义的棋局")
    x = torch.from_numpy(states_of(boards, openings[:, -1], -1, 16)).float()
    policy = direct_policy(weights, "cpu")
    scores = torch.cat([policy(b) for b in x.split(64)]).numpy()
    scores[boards != 0] = -np.inf
    mask = np.zeros_like(boards, dtype=bool)
    mask[row[:, None], np.asarray(targets)] = True
    best = np.where(mask, scores, -np.inf).max(1)
    rival = np.where(~mask, scores, -np.inf).max(1)
    return dict(cases=len(boards), first=int((best > rival).sum()),
                chosen=int(mask[row, scores.argmax(1)].sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path, nargs="*", default=[ROOT / "weights/selfplay-seed-1700.pt", RUN / "round-50.pt"])
    args = parser.parse_args()
    torch.set_num_threads(2)
    openings = np.array(json.loads(BANK.read_text())["openings"])
    for weight in args.weights:
        print(weight.name, evaluate(weight, openings))


if __name__ == "__main__":
    main()
