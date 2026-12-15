"""一步成五与终局判定。分值以节点的行棋方为准。"""
from functools import lru_cache

import numpy as np

from models.board import five_cell_windows

UNKNOWN = 2  # 已证结果为 -1、0、+1；网络估值从不写入证明表。


@lru_cache(maxsize=8)
def windows_by_move(size):
    lines = [[] for _ in range(size * size)]
    for line in five_cell_windows(size):
        for cell in line:
            lines[cell].append(line)
    longest = max(map(len, lines))
    return np.array([row + [row[0]] * (longest-len(row)) for row in lines], dtype=np.intp)


def won_on_move(boards, moves, side, size):
    # 搜索的父局面均未终局，只有本手经过的线段可能刚连成五子。
    indices = windows_by_move(size)[moves]
    return (boards[np.arange(len(boards))[:, None, None], indices] == side).all(-1).any(-1)


def outcome(edges, legal):
    """存在已证胜着即可证胜；和与负均需排除所有未解的合法分支。"""
    best = np.where(legal, edges, -1).max(axis=1)
    return np.where(((edges == 1) & legal).any(axis=1), 1, best)


def eligible_moves(edges, legal):
    wins = legal & (edges == 1)
    alternatives = legal & (edges != -1)
    return np.where(wins.any(1)[:, None], wins,
                    np.where(alternatives.any(1)[:, None], alternatives, legal))


def visit_policy(visits, prior, eligible):
    weights = np.where(eligible, visits, 0).astype(np.float32)
    # 最后一次访问也可能刚好被反驳，此时保留未访问、未证败动作的合法先验。
    empty = weights.sum(1) == 0
    weights[empty] = np.where(eligible[empty], prior[empty], 0)
    empty = weights.sum(1) == 0
    weights[empty] = eligible[empty]
    return weights / weights.sum(1, keepdims=True)


@lru_cache(maxsize=8)
def _cell_bits(size):
    # 每行末尾留一个空位，移位时棋线不会跨行。
    stride = size + 1
    bits = tuple(1 << (r * stride + c) for r in range(size) for c in range(size))
    return bits, sum(bits), (1, stride - 1, stride, stride + 1)


def _winning_cells(stones, empty, shifts):
    """返回实际落子后能立即成五的空点。"""
    wins = 0
    for delta in shifts:
        ahead = stones << delta
        ahead_two = ahead & (stones << (2 * delta))
        ahead_three = ahead_two & (stones << (3 * delta))
        behind = stones >> delta
        behind_two = behind & (stones >> (2 * delta))
        behind_three = behind_two & (stones >> (3 * delta))
        wins |= ((ahead_three & (stones << (4 * delta))) |
                 (ahead_three & behind) | (ahead_two & behind_two) |
                 (ahead & behind_three) | (behind_three & (stones >> (4 * delta))))
    return wins & empty


def _individual_bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def probe_immediate(boards, size):
    """只用当前双方的一步成五点，判定各首着的直接结果。"""
    bits, board_mask, shifts = _cell_bits(size)
    edges = np.full(boards.shape, UNKNOWN, dtype=np.int8)
    own = boards == 1
    enemy = boards == -1
    own_counts = own.sum(1)
    enemy_counts = enemy.sum(1)
    for row in np.flatnonzero((own_counts >= 4) | (enemy_counts >= 4)):
        ours = sum(bits[i] for i in np.flatnonzero(own[row]))
        theirs = sum(bits[i] for i in np.flatnonzero(enemy[row]))
        empty = board_mask ^ (ours | theirs)
        if empty.bit_count() == 1:
            edges[row, boards[row] == 0] = 0
        elif enemy_counts[row] >= 4:
            threats = _winning_cells(theirs, empty, shifts)
            if threats:
                # 当前一手只能占掉一个空点，对方其余成五点仍然有效。
                edges[row, boards[row] == 0] = -1
                if threats.bit_count() == 1:
                    r, c = divmod(threats.bit_length() - 1, size + 1)
                    edges[row, r * size + c] = UNKNOWN
        if own_counts[row] >= 4:
            # 己方先成五就结束，此时对方没有下一手。
            for win in _individual_bits(_winning_cells(ours, empty, shifts)):
                r, c = divmod(win.bit_length() - 1, size + 1)
                edges[row, r * size + c] = 1
    return edges
