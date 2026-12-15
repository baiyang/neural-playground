"""Evaluate capture logits on the same held-out self-play positions for every checkpoint."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evaluate import load
from train import capture_targets

CHANNELS = ("capturable", "canRecapture", "cannotRecapture")

# Reconstruct the actual history, including draws and checks, before building each root input.
COLLECT = r"""
const X = require('./rules'), B = require('./branch');
const { captureTargets } = require('./capture');
const { games } = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const cases = [];
for (const [index, { played, plies, ending }] of games.entries()) {
  if (played.length !== plies) throw Error('棋谱着数不匹配');
  const available = Math.max(0, plies - 8), count = Math.min(10, available);
  // Space samples across the game. Skip an even number of plies between samples
  // so that their movers alternate, including games that have an even sampling stride.
  const skipPairs = Math.floor((available - count) / 2);
  const selected = new Set(Array.from({ length: count }, (_, i) =>
    8 + i + 2 * Math.round(i * skipPairs / Math.max(1, count - 1))));
  let s = X.initial();
  for (const [ply, text] of played.entries()) {
    const moves = X.legal(s), move = moves.find(m => X.iccs(m) === text);
    if (move === undefined || X.result(s, moves)) throw Error('棋谱含非法着法或已终局');
    if (selected.has(ply)) {
      const input = B.input(s, s, [], moves);
      const labels = captureTargets(s, moves, s.turn);
      const occupied = [];
      for (const [j, candidate] of moves.entries()) {
        const after = X.play(s, candidate);
        for (let i = 0; i < 90; i++) {
          const square = s.turn === 1 ? i : 89 - i;
          if (X.owner(after.board[square]) === s.turn) occupied.push(90 * j + i);
        }
      }
      cases.push({game: index + 1, ply, side: s.turn, input, labels, occupied});
    }
    s = X.play(s, move);
  }
  const result = X.result(s, X.legal(s));
  if (!result || result.winner !== ending.winner || result.reason !== ending.reason)
    throw Error('棋谱终局不匹配');
}
console.log(JSON.stringify({ games: games.length, cases }));
"""


def auroc(scores, labels):
    """Fraction of positive/negative pairs ordered correctly, with half credit for ties."""
    positive = scores[labels]
    negative = np.sort(scores[~labels])
    if not positive.size or not negative.size:
        return None
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    return float((left.mean() + right.mean()) / (2 * negative.size))


def metrics(scores, labels):
    result = {}
    for channel, name in enumerate(CHANNELS):
        logits, truth = scores[:, channel], labels[:, channel]
        predicted = logits >= 0  # Sigmoid score >= 0.5, not a calibrated probability.
        result[name] = {
            "positives": int(truth.sum()),
            "auroc": auroc(logits, truth),
            "tp": int((predicted & truth).sum()),
            "fp": int((predicted & ~truth).sum()),
            "tn": int((~predicted & ~truth).sum()),
            "fn": int((~predicted & truth).sum()),
        }
    return result


def prepare(raw):
    data = subprocess.run(
        ["node", "-e", COLLECT],
        cwd=PROJECT,
        input=raw,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    corpus = json.loads(data)
    cases = corpus["cases"]
    if not cases:
        raise ValueError("棋谱中没有可用的评测局面")
    inputs, targets, sides = [], [], []
    for case in cases:
        root, board, prefix, legal, history, state = case["input"]
        width = len(legal)
        if width != len(case["labels"]) or not width:
            raise ValueError("合法着法与标注数量不匹配")
        ids = [torch.tensor([x]) for x in (root, board, prefix)]
        features = [torch.tensor([x], dtype=torch.float32) for x in (history, state)]
        args = (*ids, *features, torch.tensor([legal]))
        occupied = torch.tensor(case["occupied"], dtype=torch.long)
        labels = capture_targets([case["labels"]], [False], width, "cpu").reshape(-1, 3)
        selected = labels[occupied]
        if selected.sum() != labels.sum():
            raise ValueError("标注包含落子后非己方格")
        inputs.append((args, occupied))
        targets.append(selected.numpy())
        sides.append(np.full(len(occupied), case["side"], dtype=np.int8))
    info = {
        "corpusSha256": hashlib.sha256(raw).hexdigest(),
        "casesSha256": hashlib.sha256(data).hexdigest(),
        "sourceGames": corpus["games"],
        "positions": len(cases),
        "redPositions": sum(case["side"] == 1 for case in cases),
        "blackPositions": sum(case["side"] == -1 for case in cases),
        "candidates": sum(len(case["labels"]) for case in cases),
        "occupiedSquares": sum(map(len, targets)),
        "confusionLogitThreshold": 0,
    }
    return info, inputs, np.concatenate(targets), np.concatenate(sides)


@torch.inference_mode()
def score(model, inputs, labels, sides):
    batches = []
    for args, expected in inputs:
        logits, occupied = model(*args, return_capture=True)[-2:]
        if occupied.shape != (*args[-1].shape, 90) or logits.shape != (
            *occupied.shape,
            3,
        ):
            raise ValueError("吃子预测输出维度错误")
        indices = occupied.flatten().nonzero().flatten()
        if not torch.equal(indices, expected):
            raise ValueError("模型的己方格掩码与实际落子不符")
        batches.append(logits[occupied].numpy())
    scores = np.concatenate(batches)
    if (
        scores.shape != labels.shape
        or len(scores) != len(sides)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("预测数量不符或包含非有限值")
    return {
        "channels": metrics(scores, labels),
        "byColor": {
            color: metrics(scores[sides == side], labels[sides == side])
            for color, side in (("red", 1), ("black", -1))
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report, inputs, targets, sides = prepare(args.corpus.read_bytes())
    report["results"] = []
    for path in args.weights:
        model, meta = load(path, "cpu")
        report["results"].append(
            {"model": meta, **score(model, inputs, targets, sides)}
        )
    output = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n")
    print(output)
