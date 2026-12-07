"""证明、根访问与训练目标回归检查。"""
import unittest
from unittest.mock import patch

import numpy as np

from models.board import five_cell_windows
from training.selfplay.proofs import UNKNOWN, eligible_moves, outcome, prove_four_ply_losses, visit_policy
from training.selfplay.model import SelfPlayCNN
from training.selfplay.search import run_search
from training.selfplay.test_search import uniform


class ProofTest(unittest.TestCase):
    def test_terminal_proof_excludes_open_three_losses_without_value_head(self):
        board = np.zeros((1, 256), dtype=np.int8)

        def cell(file, rank):
            return (rank - 1) * 16 + ord(file) - ord("A")

        board[0, [cell("G", 10), cell("H", 10), cell("I", 10)]] = -1
        board[0, [cell("F", 8), cell("E", 7)]] = 1
        safe = (cell("F", 10), cell("J", 10))
        model = SelfPlayCNN().eval()
        result = run_search(model, board, np.array([cell("I", 10)]), 8)

        self.assertEqual(result.proofs[0, cell("D", 6)], -1)
        self.assertEqual((result.proofs[0] == -1).sum(), 249)
        np.testing.assert_array_equal(result.proofs[0, list(safe)], UNKNOWN)
        self.assertAlmostEqual(float(result.policy[0, list(safe)].sum()), 1.0)
        self.assertEqual(result.visits.sum(), 8)

    def test_four_ply_proof_matches_exhaustive_replies(self):
        # 小盘留七个空点，通过独立的逐步穷举检查证败集合。
        size = 5
        lines = np.array(list(five_cell_windows(size)))
        rng = np.random.default_rng(12031)

        def won(board, side):
            return (board[lines] == side).all(1).any()

        def moves(board, side):
            for cell in np.flatnonzero(board == 0):
                child = board.copy()
                child[cell] = side
                yield cell, child

        checked = 0
        for _ in range(40):
            board = rng.permutation(np.repeat([1, -1, 0], [9, 9, 7])).astype(np.int8)
            if won(board, 1) or won(board, -1):
                continue
            expected = np.zeros(25, dtype=bool)
            for cell, first in moves(board, 1):
                if won(first, 1):
                    continue
                for _, reply in moves(first, -1):
                    replies = list(moves(reply, 1))
                    if won(reply, -1) or (replies and all(
                        not won(response, 1) and any(won(final, -1) for _, final in moves(response, -1))
                        for _, response in replies
                    )):
                        expected[cell] = True
                        break
            undecided = board == 0
            for cell, first in moves(board, 1):
                undecided[cell] = not won(first, 1)
            np.testing.assert_array_equal(prove_four_ply_losses(board, undecided, size), expected)
            checked += 1
        self.assertGreaterEqual(checked, 25)

    @patch("training.selfplay.search.policy_prior", side_effect=uniform)
    def test_batch_win_forced_loss_draw_and_unknown(self, _):
        boards = np.zeros((4,64), dtype=np.int8)
        boards[0, :4] = 1
        boards[:2, 17:21] = -1  # 对手有两个赢点，第一盘己方可先赢。
        r,c = np.indices((8,8))
        boards[2] = np.where((r+c//2)%2,1,-1).ravel()
        boards[2,63] = 0
        result = run_search(None, boards, np.full(4,-1), 12)
        self.assertEqual(result.policy[0,4],1)
        self.assertTrue((result.proofs[1,boards[1]==0] == -1).all())
        self.assertEqual(result.proofs[2,63],0)
        self.assertEqual(result.policy[2,63],1)
        self.assertTrue((result.proofs[3] == UNKNOWN).all())
        np.testing.assert_array_equal(result.visits.sum(1),12)
        np.testing.assert_allclose(result.policy.sum(1),1,rtol=1e-6)
        self.assertTrue((result.policy[boards!=0]==0).all())

    @patch("training.selfplay.search.policy_prior", side_effect=uniform)
    def test_search_proofs_match_exact_endgame(self, _):
        # 5 个空位；完整穷举给出独立真值。根的浅层试走无法发现这两条败着。
        board = np.array([1,-1,1,1,0, 0,-1,-1,-1,1, -1,0,0,-1,-1,
                          -1,0,1,1,1, 1,-1,1,-1,1], dtype=np.int8)
        windows = np.array(list(five_cell_windows(5)))

        def exact_after(position, move):
            child = -position
            child[move] = -1
            if (child[windows] == -1).all(1).any():
                return 1
            replies = np.flatnonzero(child == 0)
            return -max((exact_after(child, a) for a in replies), default=0)

        result = run_search(None, board[None], np.array([-1]), 128)
        for a in np.flatnonzero(board == 0):
            proof = result.proofs[0, a]
            if proof != UNKNOWN:
                self.assertEqual(proof, exact_after(board, a))
        for move in (4, 5):
            self.assertEqual(result.proofs[0, move], -1)
            self.assertEqual(result.policy[0, move], 0)

    def test_proof_minimax_and_exhausted_visit_budget(self):
        edges = np.array([[-1,UNKNOWN,UNKNOWN],[-1,0,UNKNOWN],[-1,-1,UNKNOWN],[UNKNOWN,1,-1]])
        legal = np.array([[1,1,0],[1,1,0],[1,1,0],[1,1,1]],bool)
        np.testing.assert_array_equal(outcome(edges,legal),[UNKNOWN,0,-1,1])
        mask = eligible_moves(edges,legal)
        visits = np.array([[12,0,0],[9,3,0],[9,3,0],[6,2,4]])
        # 未知着先验下溢到零；穷尽证败时仍保留合法访问分布。
        pi = visit_policy(visits,np.zeros_like(visits,dtype=np.float32),mask)
        np.testing.assert_allclose(pi,[[0,1,0],[0,1,0],[.75,.25,0],[0,1,0]])

if __name__ == "__main__":
    unittest.main()
