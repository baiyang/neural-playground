"""用一次策略前向测量唯一必挡点与最强错误空点的分差。所有棋题只用于评测。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluation.size_transfer import direct_policy, native_puzzles, transfer_puzzles, unique_target
from models.board import five_cell_windows


@torch.inference_mode()
def rank_cases(policy, dataset, details=False):
    boards, targets, attack = dataset
    device = next(policy.parameters()).device
    chunks = []
    for start in range(0, len(boards), 64):
        x = torch.as_tensor(boards[start:start+64], device=device, dtype=torch.float32)
        scores = policy(x).masked_fill(x[:, :2].bool().any(1).flatten(1), -torch.inf)
        chunks.append(scores.cpu().numpy())
    scores = np.concatenate(chunks)
    row = np.arange(len(targets))
    moves = scores.argmax(1)
    target_scores = scores[row, targets].copy()
    scores[row, targets] = -np.inf
    rivals = scores.argmax(1)
    margins = target_scores - scores[row, rivals]
    ranks = 1 + (scores > target_scores[:, None]).sum(1)
    result = {}
    for name, mask in (("block", ~attack), ("win", attack)):
        if mask.any():
            m = margins[mask]
            result[name] = dict(total=int(mask.sum()), first=int((m > 0).sum()),
                                ties=int((m == 0).sum()), chosen=int((moves[mask] == targets[mask]).sum()),
                                median_margin=float(np.median(m)), median_rank=float(np.median(ranks[mask])))
    if details:
        result["cases"] = dict(target=targets.tolist(), attack=attack.tolist(), chosen=moves.tolist(),
                               rival=rivals.tolist(), rank=ranks.tolist(), margin=margins.tolist())
    return result


def placed_puzzles(puzzles, top, left):
    boards, moves, attack = puzzles
    enlarged = np.pad(boards, ((0, 0), (0, 0), (top, 8-top), (left, 8-left)))
    targets = (moves // 8 + top) * 16 + moves % 8 + left
    windows = np.asarray(list(five_cell_windows(16)))
    keep = [unique_target(b, t, a, windows) for b, t, a in zip(enlarged, targets, attack, strict=True)]
    return enlarged[keep], targets[keep], attack[keep]


def both_can_win(seed, count=192):
    rng = np.random.default_rng(seed)
    windows = np.array(list(five_cell_windows(16)))
    boards, targets = [], []
    while len(boards) < count:
        ours, theirs = rng.choice(windows, 2, replace=False, axis=0)
        if np.intersect1d(ours, theirs).size:
            continue
        win, threat = rng.choice(ours), rng.choice(theirs)
        x = np.zeros((3, 256), dtype=np.uint8)
        x[0, ours[ours != win]] = 1
        x[1, theirs[theirs != threat]] = 1
        x[2, rng.choice(theirs[theirs != threat])] = 1
        x = x.reshape(3, 16, 16)
        if unique_target(x, win, True, windows) and unique_target(x[[1, 0, 2]], threat, True, windows):
            boards.append(x)
            targets.append(win)
    return np.stack(boards), np.array(targets), np.ones(count, dtype=bool)


def save(path, data, prefix=""):
    temp = path.with_suffix(".tmp")
    body = json.dumps(data, allow_nan=False, separators=(",", ":"))
    temp.write_text(prefix + body + (";\n" if prefix else "\n"))
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    viewer = args.run / "index.html"
    html = viewer.read_text()
    if 'id="block-report"' in html and 'name="block-rank-feed"' not in html:
        temp = viewer.with_suffix(".tmp")
        temp.write_text(html.replace("<title>", '<meta name="block-rank-feed" content="block-ranks.js">\n<title>', 1))
        temp.replace(viewer)
    paired = transfer_puzzles()
    monitor_seed, final_seed = 197302, 839467
    tracked = {"small": paired[8], "center": paired[16], "native": native_puzzles(16, monitor_seed)}
    baseline = direct_policy(args.baseline, "cpu")
    rounds = json.loads((args.run / "config.json").read_text())["rounds"]
    feed = dict(rounds=[], planned=rounds, baseline={k: rank_cases(baseline, v) for k, v in tracked.items()})
    for r in range(rounds+1):
        if r:
            marker = args.run / f"round-{r:02}-metrics.json"
            while not marker.exists():
                if not args.follow:
                    return
                time.sleep(3)
        path = args.run / (f"round-{r:02}.pt" if r else "initial.pt")
        policy = direct_policy(path, "cpu")
        scores = {k: rank_cases(policy, v) for k, v in tracked.items()}
        feed["rounds"].append(dict(round=r, **scores))
        save(args.run / "block-ranks.js", feed, "window.blockRanks=")
        if r % 10 == 0:
            print(r, {k: v["block"]["first"] for k, v in scores.items()}, flush=True)
    tests = dict(tracked)
    tests["fresh_native"] = native_puzzles(16, final_seed, count=2048)
    tests["win_before_block"] = both_can_win(final_seed+1)
    for top in (0, 4, 8):
        for left in (0, 4, 8):
            if (top, left) != (4, 4):
                tests[f"placed_{top}_{left}"] = placed_puzzles(paired[8], top, left)
    report = dict(mode="direct_policy", candidate=str(path), baseline=str(args.baseline),
                  monitor_seed=monitor_seed, final_seed=final_seed, groups={})
    for name, dataset in tests.items():
        report["groups"][name] = {k: rank_cases(p, dataset, details=True)
                                  for k, p in (("candidate", policy), ("baseline", baseline))}
    save(args.run / "block-rank-final.json", report)
    feed["final"] = True
    save(args.run / "block-ranks.js", feed, "window.blockRanks=")


if __name__ == "__main__":
    main()
