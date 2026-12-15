"""证明、根访问与训练目标回归检查。"""
import unittest
from unittest.mock import patch

import numpy as np

from training.selfplay.proofs import UNKNOWN, eligible_moves, outcome, visit_policy
from training.selfplay.search import run_search
from training.selfplay.test_search import uniform


class ProofTest(unittest.TestCase):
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
