"""Training and integration checks for the independent, learned capture signal."""

import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from model import BranchTransformer
from train import LOSS_WEIGHTS, LOSSES, capture_loss, capture_targets, update


class CaptureTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(451)
        random.seed(451)

    def test_mirror_mixed_and_padding(self):
        # Black's h0 from a black anchor is square 1. Reflection puts it on square 7.
        labels = capture_targets([[[6], [4 * 31 + 3]], None], [True, False], 3, "cpu")
        self.assertEqual(labels[0, 0, 7].tolist(), [True, False, True])
        self.assertEqual(labels[0, 1, 31].tolist(), [True, True, True])
        self.assertEqual(labels.sum(), 5)
        logits = torch.zeros_like(labels, dtype=torch.float32, requires_grad=True)
        occupied = torch.zeros_like(labels[..., 0])
        occupied[:, :, [7, 31]] = True
        valid = torch.tensor([[True, True, False], [False, False, False]])
        loss = capture_loss(logits, labels, occupied, valid)
        self.assertAlmostEqual(loss.item(), 2 * np.log(2), places=6)
        loss.backward()
        self.assertLess(logits.grad[0, 0, 7, 2].item(), 0)
        self.assertGreater(logits.grad[0, 0, 7, 1].item(), 0)
        self.assertEqual(logits.grad[0, 0, 1].abs().sum().item(), 0)
        self.assertEqual(logits.grad[0, 2].abs().sum().item(), 0)
        self.assertEqual(logits.grad[1].abs().sum().item(), 0)

    def test_opening_and_branch_training(self):
        # Resolve the same black move in the two anchor perspectives via the real data path.
        script = """
        const X = require('./rules'), T = require('./training');
        const root = X.initial();
        const m = X.legal(root).find(m => X.iccs(m) === 'b2e2');
        const s = X.play(root, m);
        const moves = X.legal(s), at = moves.findIndex(m => X.iccs(m) === 'h7h0');
        const rows = [[], [m]].map(path => {
          const gen = T.teacher(s, path, 4, false, true);
          let next = gen.next();
          while (!next.done) next = gen.next({logits: next.value[3].map(()=>0), value: 0});
          return T.datum(path.length ? root : s, s, path, next.value, 0, null, true);
        });
        console.log(JSON.stringify({ at, rows }));
        """
        case = json.loads(subprocess.check_output(["node", "-e", script], cwd=PROJECT))
        rows, at = case["rows"], case["at"]
        net = BranchTransformer(width=32, layers=1)
        fields = [torch.tensor([r[i] for r in rows]) for i in (0, 1, 2, 4, 5, 3)]
        fields[3], fields[4] = fields[3].float(), fields[4].float()
        logits, *_, risk, occupied = net(*fields, return_capture=True)
        self.assertEqual(tuple(risk.shape), (2, logits.shape[1], 90, 3))
        labels = capture_targets(
            [r[11] for r in rows], [False] * 2, logits.shape[1], "cpu"
        )
        self.assertFalse((labels.any(-1) & ~occupied).any())
        for i, square in enumerate([1, 88]):
            self.assertEqual(rows[i][9][at], 0)  # No immediate loss from this exchange.
            self.assertTrue(occupied[i, at, square])
            self.assertEqual(labels[i, at, square].tolist(), [True, False, True])
            self.assertFalse(occupied[i, at, fields[-1][i, at] // 90])
        self.assertTrue((net.capture.policy.weight == 0).all())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0003)
        result = update(net, opt, rows, [], [], [], 12, "cpu")
        self.assertEqual(len(result), len(LOSSES))
        self.assertTrue(np.isfinite(result).all())
        self.assertGreater(result[LOSSES.index("capture")], 0)
        by_name = dict(zip(LOSSES, result, strict=True))
        self.assertAlmostEqual(
            result[0], sum(by_name[k] * w for k, w in LOSS_WEIGHTS.items()), places=5
        )
        for layer in (
            net.capture.keys,
            net.capture.query,
            net.capture.moved,
            net.capture.policy,
        ):
            self.assertGreater(layer.weight.grad.abs().sum(), 0)
        # Reversing the learned coupling reverses only the policy residual.
        with torch.no_grad():
            plus = net(*fields)
            net.capture.policy.weight.neg_()
            minus = net(*fields)
            self.assertFalse(torch.equal(plus[0], minus[0]))
            self.assertTrue(torch.equal(plus[1], minus[1]))
            self.assertTrue(torch.equal(plus[4], minus[4]))


if __name__ == "__main__":
    unittest.main()
