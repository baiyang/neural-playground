"""回归检查：终局价值的符号、平局、批量树隔离，以及换边后的上一手编码。"""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from models.board import five_cell_windows
from training.selfplay.line_policy import line_geometry
from training.selfplay.model import SelfPlayCNN
from training.selfplay.search import run_search


def uniform(model, boards, last):
    legal = (boards == 0).astype(np.float32)
    return legal / legal.sum(1, keepdims=True)


def has_five(boards, side):
    windows = np.array(list(five_cell_windows(8)))
    return (boards[:, windows] == side).all(2).any()


class SearchTest(unittest.TestCase):
    def test_line_policy_matches_individual_segments_and_restores(self):
        model = SelfPlayCNN()
        copied = SelfPlayCNN.from_weights(model.state_dict())
        line_geometry.cache_clear()
        with torch.inference_mode():
            model(torch.zeros(1, 3, 8, 8))
        table = model.line.pattern_scores()
        pattern = (2, 2, 2, 2, 0)
        ids = sum(v * 3**k for k, v in enumerate(pattern))
        torch.testing.assert_close(table[ids], table[model.line.reversed_ids[ids]].flip(0))
        for size, offset in ((8, 0), (16, 4)):
            x = torch.zeros(1, 3, size, size)
            x[0, 1, offset, offset:offset+4] = 1
            target = offset * size + offset + 4
            contexts = torch.zeros(1, size**2)
            local = model.line(x, contexts)
            flat = (x[0, 0] + 2 * x[0, 1]).flatten()
            expected = []
            for cells in five_cell_windows(size):
                if target in cells:
                    code = sum(int(flat[c]) * 3**k for k, c in enumerate(cells))
                    expected.append(table[code, cells.index(target)])
            torch.testing.assert_close(local[0, target], torch.stack(expected).max())
            torch.testing.assert_close(model(x), copied(x))
            torch.testing.assert_close(model.line(x.flip(-1), contexts).reshape(size, size),
                                       local.reshape(size, size).flip(-1))
            if size == 8:
                model(x).mean().backward()
                self.assertGreater(model.line.encoder[0].weight.grad.abs().sum().item(), 0)
                self.assertEqual(model(x).shape, (1,64))

    @patch("training.selfplay.search.policy_prior", side_effect=uniform)
    def test_terminal_win_and_batch_isolation(self, evaluate):
        # 相同棋形分别放在第 1 行和第 2 行；合法格子的先验完全相同。
        boards = np.zeros((2, 64), dtype=np.int8)
        boards[0, :4] = boards[1, 8:12] = 1
        boards[0, 24:28] = boards[1, 32:36] = -1
        last = np.array([27, 35])
        counts = run_search(None, boards, last, 256).visits
        np.testing.assert_array_equal(counts.argmax(1), [4, 12])
        np.testing.assert_array_equal(counts.sum(1), [256, 256])
        self.assertFalse(counts[boards != 0].any())
        for call in evaluate.call_args_list[1:]:
            _, children, moves = call.args
            self.assertTrue((children[np.arange(len(children)), moves] == -1).all())
            self.assertFalse(has_five(children, -1))

    @patch("training.selfplay.search.policy_prior", side_effect=uniform)
    def test_draw_skips_terminal_network_call(self, evaluate):
        r, c = np.indices((8, 8))
        board = np.where((r + c // 2) % 2, 1, -1).astype(np.int8).reshape(1, 64)
        self.assertFalse(has_five(board, 1) or has_five(board, -1))
        move = int(np.flatnonzero(board[0] == 1)[-1])
        board[0, move] = 0
        counts = run_search(None, board, np.array([63]), 16).visits
        self.assertEqual(counts[0, move], 16)
        self.assertEqual(evaluate.call_count, 1)

    @patch("training.selfplay.search.policy_prior", side_effect=uniform)
    def test_immediate_check_blocks_or_wins(self, _evaluate):
        boards = np.zeros((3, 64), dtype=np.int8)
        boards[:, 9:13] = -1
        boards[:2, 8] = 1
        boards[1, 24:28] = 1
        result = run_search(None, boards, np.full(3, 12), 8)
        np.testing.assert_array_equal(result.policy[:2].argmax(1), [13, 28])
        np.testing.assert_array_equal(result.policy[[0, 1], [13, 28]], [1., 1.])
        self.assertEqual(result.proofs[0, 0], -1)
        self.assertEqual(result.proofs[1, 28], 1)
        self.assertTrue((result.proofs[2, boards[2] == 0] == -1).all())
        np.testing.assert_array_equal(result.visits.sum(1), [8, 8, 8])


if __name__ == "__main__":
    unittest.main()
