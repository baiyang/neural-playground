"""确定性双人零和博弈的终局证明。分值始终以节点的行棋方为准。"""
from functools import lru_cache
from itertools import combinations

import numpy as np

from models.board import five_cell_windows

UNKNOWN = 2  # 已证结果为 -1、0、+1；网络估值从不写入证明表。
EMPTY_PAIRS = tuple((i, j, tuple(k for k in range(5) if k not in (i, j)))
                    for i, j in combinations(range(5), 2))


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


def play(boards, rows, actions, size):
    """实际走出一手，用正常比赛的终局判定；返回下一方视角的棋盘和本手结果。"""
    children = -boards[rows]
    children[np.arange(len(rows)), actions] = -1
    won = won_on_move(children, actions, -1, size)
    result = np.where(won, 1, np.where((children != 0).all(1), 0, UNKNOWN))
    return children, result.astype(np.int8)


def probe_replies(boards, priors, size):
    """试走下一方策略靠前的四种合法回应；未知项仍可由 PUCT 继续展开。"""
    count = min(4, priors.shape[1])
    order = np.argsort(-np.where(boards == 0, priors, -np.inf), axis=1, kind="stable")[:, :count]
    rows, cols = np.nonzero(np.take_along_axis(boards, order, axis=1) == 0)
    actions = order[rows, cols]
    _, results = play(boards, rows, actions, size)
    edges = np.full(boards.shape, UNKNOWN, dtype=np.int8)
    edges[rows, actions] = results
    return edges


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


def _created_wins(stones, empty, shifts):
    """每个合法首着新产生的成五点。枚举恰有两处空位的五格窗口。"""
    by_move = {}
    for delta in shifts:
        occupied = [stones >> (k * delta) for k in range(5)]
        free = [empty >> (k * delta) for k in range(5)]
        for i, j, (a, b, c) in EMPTY_PAIRS:
            for anchor in _individual_bits(free[i] & free[j] & occupied[a] & occupied[b] & occupied[c]):
                first, last = anchor << (i * delta), anchor << (j * delta)
                by_move[first] = by_move.get(first, 0) | last
                by_move[last] = by_move.get(last, 0) | first
    return by_move


def prove_four_ply_losses(board, candidates, size):
    """证明首着后，对手至多用两次落子即可强制连五。"""
    bits, board_mask, shifts = _cell_bits(size)
    ours = sum(bits[i] for i in np.flatnonzero(board == 1))
    theirs = sum(bits[i] for i in np.flatnonzero(board == -1))
    if theirs.bit_count() < 3:
        return np.zeros_like(candidates)

    empty = board_mask ^ (ours | theirs)
    pending = sum(bits[i] for i in np.flatnonzero(candidates & (board == 0)))
    immediate = _winning_cells(theirs, empty, shifts)
    # 我方当前一手若无法占据所有对手成五点，对手便能马上结束。
    losses = pending if immediate.bit_count() > 1 else (pending & ~immediate if immediate else 0)
    pending ^= losses
    if not pending:
        return np.array([bool(losses & bit) for bit in bits])

    counters = 0
    unique_counter = {}
    if ours.bit_count() >= 3:
        already_wins = _winning_cells(ours, empty, shifts)
        created = _created_wins(ours, empty, shifts)
        for first in _individual_bits(pending):
            own_wins = (already_wins & ~first) | created.get(first, 0)
            if own_wins:
                counters |= first
                if own_wins.bit_count() == 1:
                    unique_counter[own_wins] = unique_counter.get(own_wins, 0) | first

    # pending 上的首着均已堵住对手现有的成五点，只需检查新产生的成五点。
    for reply, final_wins in _created_wins(theirs, empty, shifts).items():
        count = final_wins.bit_count()
        if count < 2:
            continue
        # 首着不能占住对手应手，也不能把对手的成五点减少到一个。
        refuted = pending & ~reply
        if count == 2:
            refuted &= ~final_wins
        # 对手应手后仍有两个成五点，且本方无法立即取胜。
        # 五子棋没有吃子，任意一个合法回应至多占掉其中一点。
        refuted &= ~counters | unique_counter.get(reply, 0)
        pending ^= refuted
        losses |= refuted
        if not pending:
            break
    return np.array([bool(losses & bit) for bit in bits])


def probe_terminal_root(boards, size):
    """根节点直接证明终局和四手内的败着，策略评估延迟到扩展时。"""
    edges = np.full(boards.shape, UNKNOWN, dtype=np.int8)
    for game, board in enumerate(boards):
        bits, board_mask, shifts = _cell_bits(size)
        ours = sum(bits[i] for i in np.flatnonzero(board == 1))
        theirs = sum(bits[i] for i in np.flatnonzero(board == -1))
        empty = board_mask ^ (ours | theirs)
        wins = _winning_cells(ours, empty, shifts) if ours.bit_count() >= 4 else 0
        if wins:
            edges[game, [bool(wins & bit) for bit in bits]] = 1
        else:
            legal = board == 0
            losses = prove_four_ply_losses(board, legal, size)
            edges[game, losses] = -1
            if empty.bit_count() <= 2:
                edges[game, legal & ~losses] = 0
    return edges
