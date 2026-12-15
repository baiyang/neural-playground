"""Use the deployed branching decision procedure for examples and checkpoint matches."""

import argparse
import hashlib
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import torch

from model import ARCHITECTURE, BranchTransformer
from train import collect, predict

HERE = Path(__file__).resolve().parent


def load(path, device):
    raw = path.read_bytes()
    w = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    arch = w["architecture"]
    if arch == ARCHITECTURE:
        model = BranchTransformer(**w["config"])
        model.load_state_dict(w["model"])
    else:
        raise ValueError("权重版本不匹配")
    return model.to(device).eval(), {
        "round": w["round"],
        "architecture": arch,
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def summarize(games):
    v = [g["outcome"] for g in games]
    w, d = v.count(1), v.count(0)
    return {
        "win": w,
        "draw": d,
        "loss": v.count(-1),
        "scorePercent": round(100 * (w + d / 2) / len(v), 2),
        "repetitionDraws": sum(g["ending"]["reason"] == "同一局面三次出现" for g in games),
    }


def evaluate(
    weights,
    opponent,
    mode,
    width,
    pairs,
    seed,
    moves,
    device,
    opponent_width=None,
    depth=3,
    replies=1,
):
    primary, meta = load(weights, device)
    if mode == "sample-games":
        options = SimpleNamespace(
            games=pairs, simulations=24, seed=seed, branch_every=8, branch_simulations=12
        )
        _, _, _, games = collect(primary, options, 0, None, device, records_only=True)
        return {
            "model": meta,
            "seed": seed,
            "simulations": options.simulations,
            "games": games,
            "summary": {"games": len(games), "plies": sum(g["plies"] for g in games)},
        }
    secondary, other = load(opponent, device) if opponent else (None, None)
    other_width = width if opponent_width is None else opponent_width
    cmd = [
        "node",
        str(HERE / "evaluate.js"),
        mode,
        str(width),
        str(other_width),
        str(pairs),
        str(seed),
        str(depth),
        str(replies),
        *moves,
    ]
    results = []
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                msg = json.loads(line)
                if "result" in msg:
                    results.append(msg["result"])
                    continue
                answers = []
                for model, reqs in zip((primary, secondary), msg["batch"]):
                    out = []
                    for i in range(0, len(reqs), 64):
                        out.extend(predict(model, reqs[i : i + 64], device))
                    answers.append(out)
                proc.stdin.write(json.dumps(answers, separators=(",", ":"), allow_nan=False) + "\n")
                proc.stdin.flush()
            if proc.wait():
                raise RuntimeError("评测未完成")
        finally:
            if proc.poll() is None:
                proc.kill()
    report = {"model": meta, "width": width, "depth": depth, "replies": replies, "seed": seed}
    if mode == "arena":
        if len(results) != 2 * pairs:
            raise RuntimeError("换色对局数量有误")
        results.sort(key=lambda g: (g["pair"], -g["side"]))
        report.update(
            opponent=other,
            opponentWidth=other_width,
            summary=summarize(results),
            byColor={
                color: summarize([g for g in results if g["side"] == side])
                for color, side in [("red", 1), ("black", -1)]
            },
            games=results,
        )
    elif mode == "forced":
        raw = Path(moves[0]).read_bytes()
        corpus = json.loads(raw)
        results.sort(key=lambda r: r["game"])
        if len(results) != len(corpus["cases"]):
            raise RuntimeError("强制杀棋题数量不符")
        report.update(
            corpusSha256=hashlib.sha256(raw).hexdigest(),
            sourceGames=corpus["sourceGames"],
            positions=results,
            summary={
                "positions": len(results),
                "shortlisted": sum(r["shortlisted"] for r in results),
                "correctFirst": sum(r["correct"] for r in results),
                "allDefensesConverted": sum(r["converted"] for r in results),
            },
        )
    elif mode == "defense":
        raw = Path(moves[0]).read_bytes()
        corpus = json.loads(raw)
        results.sort(key=lambda r: (r["game"], r["ply"]))
        if len(results) != len(corpus["cases"]):
            raise RuntimeError("防守题数量不符")
        ranks = [item["rank"] for r in results for item in r["counterReplies"]]
        report.update(
            corpusSha256=hashlib.sha256(raw).hexdigest(),
            sourceGames=corpus["sourceGames"],
            sourcePositions=corpus["boards"],
            positions=results,
            summary={
                "positions": len(results),
                "replyCount": len(ranks),
                "replyTop1": sum(rank == 1 for rank in ranks),
                "replyTop3": sum(rank <= 3 for rank in ranks),
                "badPolicy": sum(r["badPolicy"] for r in results),
                "noSafeCandidate": sum(not r["safeCandidate"] for r in results),
                "rejectedSafe": sum(r["safeCandidate"] and r["badMove"] for r in results),
                "badMove": sum(r["badMove"] for r in results),
                "sawReply": sum(r["sawReply"] for r in results),
                "matchedOriginal": sum(r["played"] == r["move"] for r in results),
            },
        )
    elif mode == "tactics":
        results.sort(key=lambda r: r["game"])
        raw = Path(moves[0]).read_bytes()
        report.update(
            corpusSha256=hashlib.sha256(raw).hexdigest(),
            sourceGames=len(json.loads(raw)["games"]),
            positions=results,
            summary={
                "positions": len(results),
                "shortlisted": sum(r["shortlisted"] for r in results),
                "policyFirst": sum(
                    r["branches"][0]["path"][0] in r["winningMoves"] for r in results
                ),
                "rejectedWin": sum(r["shortlisted"] and not r["converted"] for r in results),
                "converted": sum(r["converted"] for r in results),
            },
        )
    else:
        report["examples"] = results
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "mode", choices=["one", "examples", "arena", "sample-games", "tactics", "defense", "forced"]
    )
    p.add_argument("--weights", type=Path, default=HERE / "latest/weights.pt")
    p.add_argument("--opponent", type=Path)
    p.add_argument("--width", type=int, default=4)
    p.add_argument("--depth", type=int, choices=range(1, 11), default=3)
    p.add_argument("--replies", type=int, choices=range(1, 4), default=1)
    p.add_argument(
        "--opponent-width", type=int, choices=range(1, 11), help="对方每着候选数，默认与己方相同"
    )
    p.add_argument("--pairs", type=int, default=32)
    p.add_argument("--seed", type=int, default=53037)
    p.add_argument("--moves", nargs="*", default=[])
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path)
    p.add_argument("--corpus", type=Path, help="独立自博弈棋谱、防守题或强制杀棋题集")
    a = p.parse_args()
    if a.mode == "arena" and not a.opponent:
        p.error("换色复测需要提供本项目训练的历史权重")
    if a.mode in {"tactics", "defense", "forced"}:
        if not a.corpus:
            p.error("请用 --corpus 指定保留的自博弈棋谱")
        a.moves = [str(a.corpus)]
    if not 1 <= a.width <= 10 or a.pairs < 1:
        p.error("请检查候选数与对局组数")
    torch.set_num_threads(1)
    res = evaluate(
        a.weights,
        a.opponent,
        a.mode,
        a.width,
        a.pairs,
        a.seed,
        a.moves,
        a.device,
        a.opponent_width,
        a.depth,
        a.replies,
    )
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False))
    print(
        json.dumps(
            res.get("summary", res["examples"][0] if "examples" in res else res),
            ensure_ascii=False,
            indent=2,
        )
    )
