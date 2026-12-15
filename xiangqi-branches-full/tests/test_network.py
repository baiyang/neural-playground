"""Check the full model, min-over-replies training objective and gradient paths."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import BranchTransformer
from train import group_losses


class NetworkTest(unittest.TestCase):
    def test_encoder_and_heads(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        net = BranchTransformer()
        self.assertEqual(len(net.encoder.layers), 6)
        self.assertTrue(1000000 < sum(p.numel() for p in net.parameters()) < 3000000)
        actual = []
        net.encoder.register_forward_pre_hook(
            lambda module, inputs: actual.append(tuple(inputs[0].shape))
        )
        start = torch.zeros(2, 90, dtype=torch.long)
        start[:, 4] = 8
        start[:, 85] = 1
        end = start.clone()
        end[0, 70] = 4
        end[1, 12] = 12
        prefix = torch.tensor([[i * 90 + 1 for i in range(10)], [i * 90 + 3 for i in range(10)]])
        history = torch.rand(2, 44)
        state = torch.rand(2, 7)
        legal = torch.tensor([[102, 218, 602], [121, 130, 240]])
        logits, v, term, wdl, tactics, rank = net(start, end, prefix, history, state, legal)
        self.assertEqual(actual, [(2, 101, 128)])
        self.assertEqual(logits.shape, (2, 3))
        self.assertEqual(tactics.shape, (2, 3, 2))
        self.assertEqual(term.shape, (2, 4))
        self.assertEqual(wdl.shape, (2, 3))
        self.assertEqual(rank.shape, (2,))
        self.assertTrue((v.abs() <= 1).all())
        (logits.sum() + v.sum()).backward()
        for head in [net.policy, net.mate, net.danger, net.terminal, net.wdl, net.ranking]:
            grad = next(head.parameters()).grad
            self.assertIsNotNone(grad)
            self.assertGreater(grad.abs().sum().item(), 0)
        self.assertTrue((net.ply.weight.grad.abs().sum(1) > 0).all())

    def test_lowest_reply_not_average(self):
        # Group A has a high average and a decisive refutation. Group B is safer.
        y = torch.tensor([1.0, 1.0, -1.0, 0.0, 0.1])
        correct = group_losses(y, y, 2 * y, [3, 2], [False])
        self.assertAlmostEqual(sum(correct).item(), 0.0, places=6)
        wrong = torch.tensor([1.0, 1.0, 0.9, 0.0, 0.1], requires_grad=True)
        gap, rank, worst = group_losses(wrong, y, wrong, [3, 2], [False])
        self.assertGreater(min(gap, rank, worst).item(), 0)
        (gap + rank + worst).backward()
        self.assertGreater(wrong.grad[2].item(), 0)
        self.assertTrue(torch.isfinite(wrong.grad).all())

    def test_exact_proofs_outweigh_tied_estimates(self):
        v = torch.tensor([-0.4, 0.3], requires_grad=True)
        gap, ranking, worst = group_losses(v, torch.tensor([1.0, 1.0]), v, [1, 1], [True])
        self.assertEqual(gap.item(), 0.0)
        self.assertEqual(worst.item(), 0.0)
        self.assertGreater(ranking.item(), 0.0)
        ranking.backward()
        self.assertLess(v.grad[0].item(), 0)
        self.assertGreater(v.grad[1].item(), 0)


if __name__ == "__main__":
    unittest.main()
