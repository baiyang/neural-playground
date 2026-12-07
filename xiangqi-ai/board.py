"""Native move generation, game history, and the policy coordinate system."""
import ctypes as ct
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SQUARES = 90
ACTIONS = 50 * SQUARES
START = bytes([
    13, 12, 11, 10, 9, 10, 11, 12, 13,
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 14, 0, 0, 0, 0, 0, 14, 0,
    15, 0, 15, 0, 15, 0, 15, 0, 15,
    *([0] * 18),
    7, 0, 7, 0, 7, 0, 7, 0, 7,
    0, 6, 0, 0, 0, 0, 0, 6, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    5, 4, 3, 2, 1, 2, 3, 4, 5,
])
EMPTY = bytes(SQUARES)
UNFINISHED = 2
PIECE_PLANES = np.zeros((16, 14), dtype=np.float32)
for channel, piece in enumerate((*range(1, 8), *range(9, 16))):
    PIECE_PLANES[piece, channel] = 1


def native_rules():
    source = ROOT / "rules.cpp"
    library = ROOT / "rules.so"
    if not library.exists() or library.stat().st_mtime_ns < source.stat().st_mtime_ns:
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / library.name
            subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                            "-shared", "-fPIC", str(source), "-o", str(output)], check=True)
            output.replace(library)
    lib = ct.CDLL(str(library))
    lib.legal_moves.argtypes = [ct.c_char_p, ct.c_int, ct.POINTER(ct.c_int)]
    lib.legal_moves.restype = ct.c_int
    lib.in_check.argtypes = [ct.c_char_p, ct.c_int]
    lib.in_check.restype = ct.c_int
    lib.action_offsets.argtypes = [ct.POINTER(ct.c_int)]
    lib.action_offsets.restype = None
    return lib


RULES = native_rules()
offset_buffer = (ct.c_int * 100)()
RULES.action_offsets(offset_buffer)
OFFSETS = tuple(zip(offset_buffer[::2], offset_buffer[1::2], strict=True))
ACTIONS_BY_MOVE = np.full((2, SQUARES * SQUARES), -1, dtype=np.int16)
for origin in range(SQUARES):
    row, col = divmod(origin, 9)
    for channel, (dr, dc) in enumerate(OFFSETS):
        r, c = row + dr, col + dc
        if 0 <= r < 10 and 0 <= c < 9:
            target = r * 9 + c
            action = channel * SQUARES + origin
            ACTIONS_BY_MOVE[0, origin * SQUARES + target] = action
            ACTIONS_BY_MOVE[1, (89 - origin) * SQUARES + 89 - target] = action
SWAP_SIDES = bytes(p ^ 8 if p else 0 for p in range(16)) + bytes(range(16, 256))


def move_list(board, side):
    local_board = ct.create_string_buffer(board, SQUARES)
    output = (ct.c_int * ACTIONS)()
    count = RULES.legal_moves(local_board, side, output)
    return np.ctypeslib.as_array(output)[:count].astype(np.int16)


class State:
    __slots__ = ("board", "side", "parent", "reversible", "checked")

    def __init__(self, board=START, side=1, parent=None, reversible=False):
        self.board = board
        self.side = side
        self.parent = parent
        self.reversible = reversible
        self.checked = bool(RULES.in_check(board, side))

    def child(self, move):
        origin, target = divmod(int(move), SQUARES)
        board = bytearray(self.board)
        piece = board[origin]
        reversible = board[target] == 0 and (piece & 7 != 7 or origin // 9 == target // 9)
        board[origin], board[target] = 0, piece
        return State(bytes(board), -self.side, self, reversible)

    def repetition(self):
        """Threefold repetition, with a loss for unilateral perpetual check."""
        same = 1
        checking = {1: True, -1: True}
        state = self
        while state.reversible and state.parent is not None:
            checking[-state.side] &= state.checked
            state = state.parent
            if state.side == self.side and state.board == self.board:
                same += 1
                if same == 3:
                    if checking[1] != checking[-1]:
                        return -1 if checking[self.side] else 1
                    return 0
        return UNFINISHED

    def features(self):
        frames = []
        state = self
        for _ in range(3):
            frames.append(state.board if state else EMPTY)
            state = state.parent if state else None
        if self.side == -1:
            frames = [frame[::-1].translate(SWAP_SIDES) for frame in frames]
        return b"".join(frames)

    def legal(self):
        moves = move_list(self.board, self.side)
        if not len(moves):
            return moves, -1
        result = self.repetition()
        return moves, result

    def actions(self, moves):
        return ACTIONS_BY_MOVE[0 if self.side == 1 else 1, moves]


def encode(features):
    pieces = np.asarray(features, dtype="S270").reshape(-1).view(np.uint8)
    planes = PIECE_PLANES[pieces].reshape(-1, 3, 10, 9, 14)
    return planes.transpose(0, 1, 4, 2, 3).reshape(-1, 42, 10, 9)
