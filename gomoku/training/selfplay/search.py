"""纯策略先验的批量 MCTS，借助自由五子棋的终局证明筛选着法。"""
from dataclasses import dataclass
from math import isqrt

import numpy as np
import torch

from inference.policy import legal_logits
from training.selfplay.proofs import (
    UNKNOWN, eligible_moves, outcome, probe_immediate, probe_replies, probe_terminal_root,
    visit_policy, won_on_move,
)
from training.train_experience import states_of


@torch.inference_mode()
def policy_prior(model, boards, last):
    """搜索棋盘总把当前行棋方编码成 +1，再屏蔽已占位置。"""
    device = next(model.parameters()).device
    encoded = states_of(boards, last, 1, isqrt(boards.shape[1]))
    x = torch.from_numpy(encoded).to(device, dtype=torch.float32)
    return legal_logits(model(x), x).softmax(1).cpu().numpy()


@dataclass
class SearchResult:
    visits: np.ndarray
    prior: np.ndarray
    policy: np.ndarray
    proofs: np.ndarray


def run_search(model, boards, last, simulations, noise_rng=None, *, search_mode="terminal-proof"):
    """每盘棋独立搜索，合批评估叶节点。"""
    if simulations < 1:
        raise ValueError("模拟次数须大于零")
    if search_mode not in {"terminal-proof", "terminal-only", "immediate"}:
        raise ValueError(f"未知搜索方式 {search_mode!r}")
    four_ply = search_mode == "terminal-proof"
    immediate_check = search_mode == "immediate"
    batch, area = boards.shape
    size = isqrt(area)
    if size * size != area or size < 5:
        raise ValueError("搜索需要边长至少为 5 的正方形棋盘")
    rows = np.arange(batch)
    shape = (batch, simulations + 1, area)
    positions = np.zeros(shape, dtype=np.int8)
    positions[:, 0] = boards
    priors = np.zeros(shape, dtype=np.float32)
    root_prior = policy_prior(model, boards, last)
    priors[:, 0] = root_prior
    if noise_rng is not None:
        for i, board in enumerate(boards):
            legal = board == 0
            noise = noise_rng.dirichlet(np.full(legal.sum(), .3))
            priors[i, 0, legal] = .75 * root_prior[i, legal] + .25 * noise

    children = np.zeros(shape, dtype=np.int32)  # 0 表示这条边尚未展开。
    visits = np.zeros(shape, dtype=np.int32)
    total_value = np.zeros(shape, dtype=np.float32)
    parent = np.zeros(shape[:2], dtype=np.int32)
    incoming = np.zeros_like(parent)
    node_visits = np.zeros_like(parent)
    terminal = np.zeros(shape[:2], dtype=bool)
    leaf_value = np.zeros(shape[:2], dtype=np.float32)
    edges = np.full(shape, UNKNOWN, dtype=np.int8)
    if immediate_check:
        edges[:, 0] = probe_immediate(boards, size)
    elif four_ply:
        edges[:, 0] = probe_terminal_root(boards, size)

    for sim in range(1, simulations + 1):
        node = np.zeros(batch, dtype=np.int32)
        active = rows
        # 每盘棋每次模拟至多新增一个节点，可直接用模拟序号编号。
        while len(active):
            current = node[active]
            edge_n = visits[active, current]
            q = total_value[active, current] / np.maximum(edge_n, 1)
            explore = 1.6 * np.sqrt(np.maximum(node_visits[active, current], 1))
            known = edges[active, current]
            legal = eligible_moves(known, positions[active, current] == 0)
            exact = known != UNKNOWN
            q[exact] = known[exact]
            score = q + explore[:, None] * priors[active, current] / (1 + edge_n)
            score[~legal] = -np.inf
            action = score.argmax(1)

            child = children[active, current, action]
            fresh = child == 0
            new_rows = active[fresh]
            if len(new_rows):
                p, a = current[fresh], action[fresh]
                children[new_rows, p, a] = sim
                parent[new_rows, sim], incoming[new_rows, sim] = p, a
                positions[new_rows, sim] = -positions[new_rows, p]
                positions[new_rows, sim, a] = -1  # 从下一方看，这一手属于对手。
                board = positions[new_rows, sim]
                won = won_on_move(board, a, -1, size)
                terminal[new_rows, sim] = won | (board != 0).all(1)
                leaf_value[new_rows, sim] = -won.astype(np.float32)
                inherited = edges[new_rows, p, a]
                certified = inherited != UNKNOWN
                terminal[new_rows[certified], sim] = True
                leaf_value[new_rows[certified], sim] = -inherited[certified]
                child[fresh] = sim
            node[active] = child
            active = active[~fresh & ~terminal[active, child]]

        expand = rows[(node == sim) & ~terminal[rows, node]]
        if len(expand) and immediate_check:
            leaf_boards = positions[expand, sim]
            checked = probe_immediate(leaf_boards, size)
            edges[expand, sim] = checked
            status = outcome(checked, leaf_boards == 0)
            solved = status != UNKNOWN
            terminal[expand[solved], sim] = True
            leaf_value[expand[solved], sim] = status[solved]
            expand = expand[~solved]
        if len(expand):
            prior = policy_prior(model, positions[expand, sim], incoming[expand, sim])
            priors[expand, sim] = prior
        if len(expand) and four_ply:
            # 根节点已检查对手立即成五。更深的新节点试走先验最高的几个回应。
            deep = parent[expand, sim] != 0
            checking = expand[deep]
            if len(checking):
                boards_to_check = positions[checking, sim]
                checked = probe_replies(boards_to_check, prior[deep], size)
                edges[checking, sim] = checked
                status = outcome(checked, boards_to_check == 0)
                terminal[checking, sim] = status != UNKNOWN
                # 未证分支按 0 回传，证明表仍保留 UNKNOWN。
                leaf_value[checking, sim] = np.where(status != UNKNOWN, status, 0)

        value = leaf_value[rows, node].copy()
        active = rows
        while len(active):
            child = node[active]
            p, a = parent[active, child], incoming[active, child]
            status = leaf_value[active, child]
            known = terminal[active, child]
            value[active] = np.where(known, status, value[active])
            changed = known & (edges[active, p, a] == UNKNOWN)
            if changed.any():
                rr, pp = active[changed], p[changed]
                edges[rr, pp, a[changed]] = -status[changed]
                if four_ply:
                    result = outcome(edges[rr, pp], positions[rr, pp] == 0)
                    terminal[rr, pp] = result != UNKNOWN
                    leaf_value[rr, pp] = np.where(result != UNKNOWN, result, leaf_value[rr, pp])

            value[active] *= -1  # 换一方视角，胜负翻转。
            visits[active, p, a] += 1
            total_value[active, p, a] += value[active]
            node_visits[active, p] += 1
            node[active] = p
            active = active[p != 0]

    counts = visits[:, 0].copy()
    root_edges = edges[:, 0].copy()
    policy = visit_policy(counts, root_prior, eligible_moves(root_edges, boards == 0))
    return SearchResult(counts, root_prior, policy, root_edges)
