"""棋盘坐标和输入通道。"""
import torch

BOARD_SIZE = 8
BOARD_CELLS = BOARD_SIZE ** 2
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))


def five_cell_windows(size=BOARD_SIZE):
    for row in range(size):
        for col in range(size):
            for dr, dc in DIRECTIONS:
                if 0 <= row + 4 * dr < size and 0 <= col + 4 * dc < size:
                    yield tuple(
                        (row + offset * dr) * size + col + offset * dc
                        for offset in range(5)
                    )


def encode(ours, theirs, last_move=None, size=BOARD_SIZE):
    """Three channel-first planes: our stones, theirs, and their last move."""
    planes = torch.zeros(3, size * size, dtype=torch.float32)
    planes[0, list(ours)] = 1
    planes[1, list(theirs)] = 1
    if last_move is not None:
        planes[2, last_move] = 1
    return planes.reshape(3, size, size)
