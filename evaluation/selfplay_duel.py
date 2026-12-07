"""固定开局换色对弈，用相同搜索预算或直接落子比较两份自博弈权重。"""

import argparse
import hashlib
from math import log, sqrt
from pathlib import Path

import numpy as np
import torch

from evaluation.size_transfer import direct_policy
from training.selfplay.search import run_search
from training.selfplay.train import pack, save_text
from training.train_experience import arena


def evaluate(candidate_path, baseline_path, *, board_size, seed, per_length, mode,
             simulations, device):
    candidate = direct_policy(candidate_path, device)
    baseline = direct_policy(baseline_path, device)
    rng = np.random.default_rng(seed)
    openings = [rng.choice(board_size**2, plies, replace=False).tolist()
                for plies in (3, 4, 5) for _ in range(per_length)]

    def search_move(model, boards, last):
        search_mode = "terminal-only" if mode == "terminal-only" or model is candidate else "terminal-proof"
        result = run_search(model, boards, last, simulations, search_mode=search_mode)
        return result.policy.argmax(1)

    result = arena(candidate, baseline, openings, board_size,
                   select_moves=None if mode == "direct" else search_move)
    # 每个开局的两盘视为一个 [0, 1] 样本。即使全部输赢相同，区间也有宽度。
    margin = sqrt(log(2 / .05) / (2 * len(openings)))
    result["paired_hoeffding_CI95"] = [max(0., result["score"] - margin),
                                      min(1., result["score"] + margin)]
    return dict(
        candidate=str(candidate_path.resolve()),
        candidate_sha256=hashlib.sha256(candidate_path.read_bytes()).hexdigest(),
        baseline=str(baseline_path.resolve()),
        baseline_sha256=hashlib.sha256(baseline_path.read_bytes()).hexdigest(),
        board_size=board_size, seed=seed, openings=openings, mode=mode,
        simulations=simulations if mode != "direct" else None,
        versus_baseline=result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--board-size", type=int, choices=(8, 16), default=16)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--per-length", type=int, default=32, help="每种开局长度的套数")
    parser.add_argument("--simulations", type=int, default=64, help="双方每手的模拟次数")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mode", choices=("direct", "terminal-only", "respective"), default="direct",
                        help="直接落子、双方只判实际终局、新版只判实际终局而旧版使用原搜索")
    args = parser.parse_args()
    if args.seed < 0 or min(args.per_length, args.simulations) < 1:
        parser.error("种子须非负，开局套数和搜索次数须为正数")
    torch.set_num_threads(2)
    result = evaluate(args.candidate, args.baseline, board_size=args.board_size, seed=args.seed,
                      per_length=args.per_length, mode=args.mode, simulations=args.simulations,
                      device=args.device)
    save_text(args.output, pack(result) + "\n")
    score = result["versus_baseline"]
    low, high = score["paired_hoeffding_CI95"]
    print(f"{args.mode} · {args.board_size}×{args.board_size} · 胜/和/负 {score['WDL']} · "
          f"得分率 {score['score']:.1%}（配对 95% 区间 {low:.1%}～{high:.1%}）", flush=True)


if __name__ == "__main__":
    main()
