"""棋盘线段、策略输入和合法落点。"""
import numpy as np

DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def five_cell_windows(size):
    for row in range(size):
        for col in range(size):
            for dr, dc in DIRECTIONS:
                if 0 <= row + 4 * dr < size and 0 <= col + 4 * dc < size:
                    yield tuple(
                        (row + offset * dr) * size + col + offset * dc
                        for offset in range(5)
                    )


def states_of(boards, last, side, board_size):
    """以行棋方为视角编码己方、对方和上一手。"""
    states = np.zeros((len(boards), 3, board_size ** 2), dtype=np.uint8)
    states[:, 0] = boards == side
    states[:, 1] = boards == -side
    valid = last >= 0
    states[np.flatnonzero(valid), 2, last[valid]] = 1
    return states.reshape(-1, 3, board_size, board_size)


def legal_logits(logits, boards):
    occupied = boards[:, :2].bool().any(1).flatten(1)
    return logits.masked_fill(occupied, -float("inf"))
