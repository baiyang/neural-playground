"""用离线单次策略前向，比较同一份权重在 8×8 与 16×16 的防守和实战。"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from inference.policy import load_policy
from models.board import five_cell_windows
from training.selfplay.model import SelfPlayCNN
from training.train_experience import ROOT, arena, predict


def direct_policy(weights, device):
    network = SelfPlayCNN.from_weights(torch.load(weights, map_location="cpu", weights_only=True))
    return network.to(device).eval()


def unique_target(planes, target, attack, windows):
    position = planes[0].astype(np.int8).ravel() - planes[1].ravel()
    cells = position[windows]
    wins = []
    for side in (1, -1):
        if (cells == side).all(1).any():
            return False
        four = ((cells == side).sum(1) == 4) & ((cells == 0).sum(1) == 1)
        lines = windows[four]
        wins.append(set(lines[position[lines] == 0].tolist()))
    return wins[0] == {target} if attack else (not wins[0] and wins[1] == {target})


def transfer_puzzles():
    with np.load(ROOT / "data/test/baseline_tactics.npz", allow_pickle=False) as data:
        boards, moves, attack = [data[k] for k in ("boards", "moves", "attack")]
    enlarged = np.pad(boards, ((0, 0), (0, 0), (4, 4), (4, 4)))
    mapped = (moves // 8 + 4) * 16 + moves % 8 + 4
    keep = np.ones(len(boards), dtype=bool)
    for size, positions, targets in ((8, boards, moves), (16, enlarged, mapped)):
        windows = np.array(list(five_cell_windows(size)))
        keep &= [unique_target(b, t, a, windows) for b, t, a in zip(positions, targets, attack, strict=True)]
    return {8: (boards[keep], moves[keep], attack[keep]), 16: (enlarged[keep], mapped[keep], attack[keep])}


def native_puzzles(size, seed, count=384):
    rng = np.random.default_rng(seed)
    windows = np.array(list(five_cell_windows(size)))
    positions, targets, kinds = [], [], []
    while len(positions) < count:
        attack = len(positions) % 2 == 0
        line = rng.choice(windows, axis=0)
        target = int(rng.choice(line))
        x = np.zeros((3, size**2), dtype=np.uint8)
        counts = [int(rng.integers(4, 8))]
        counts.append(counts[0] + int(rng.integers(2)))
        x[0 if attack else 1, line[line != target]] = 1
        free = np.setdiff1d(np.arange(size**2), line)
        rng.shuffle(free)
        for side, total in enumerate(counts):
            extra = total - int(x[side].sum())
            x[side, free[:extra]] = 1
            free = free[extra:]
        x[2, rng.choice(np.flatnonzero(x[1]))] = 1
        b = x.reshape(3, size, size)
        if unique_target(b, target, attack, windows):
            positions.append(b)
            targets.append(target)
            kinds.append(attack)
    return np.stack(positions), np.array(targets), np.array(kinds)


def tactic_scores(policy, dataset):
    boards, targets, attack = dataset
    correct = predict(policy, boards) == targets
    return {name: [int(correct[mask].sum()), int(mask.sum())]
            for name, mask in (("win", attack), ("block", ~attack))}


def evaluate(candidate_path, baseline_path, seed, per_length, benchmark_experience=False):
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    candidate = direct_policy(candidate_path, device)
    baseline = direct_policy(baseline_path, device)
    puzzles = transfer_puzzles()
    results = dict(candidate=str(candidate_path), baseline=str(baseline_path), seed=seed,
                   per_length=per_length, mode="direct_policy", sizes={})
    for size in (8, 16):
        rng = np.random.default_rng(seed + size)
        openings = [rng.choice(size**2, k, replace=False).tolist()
                    for k in (3, 4, 5) for _ in range(per_length)]
        result = dict(openings=openings, versus_baseline=arena(candidate, baseline, openings, size),
                      paired_puzzles={name: tactic_scores(p, puzzles[size])
                                      for name, p in (("candidate", candidate), ("baseline", baseline))})
        if benchmark_experience:
            opponent = load_policy("experience").to(device)
            result["versus_experience"] = {name: arena(p, opponent, openings, size)
                                           for name, p in (("candidate", candidate), ("baseline", baseline))}
            native = native_puzzles(size, seed + 1000 + size)
            result["native_puzzles"] = {name: tactic_scores(p, native)
                                        for name, p in (("candidate", candidate), ("baseline", baseline))}
        results["sizes"][str(size)] = result
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--per-length", type=int, default=32)
    parser.add_argument("--experience", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or args.per_length < 1:
        parser.error("种子须非负，每种长度至少一个开局")
    result = evaluate(args.candidate, args.baseline, args.seed, args.per_length, args.experience)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    temp.replace(args.output)
    for size, row in result["sizes"].items():
        print(size, row["versus_baseline"]["WDL"], row["paired_puzzles"], flush=True)


if __name__ == "__main__":
    main()
