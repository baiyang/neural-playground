"""从黑棋第一手开始输入坐标，输出轮到的一方会下在哪里。"""
import argparse
import re

from inference.policy import STAGES, load_policy, predict_moves
from models.board import encode, five_cell_windows


def board_from_moves(history, size):
    sides = [set(), set()]  # 黑、白
    last = None
    windows = [set(window) for window in five_cell_windows(size)]
    for turn, coord in enumerate(history):
        match = re.fullmatch(r"([A-Za-z])([1-9][0-9]?)", coord)
        if not match:
            raise ValueError(f"无效坐标 {coord}，示例 B1")
        col = ord(match[1].upper()) - ord("A")
        row = int(match[2]) - 1
        if not (0 <= row < size and 0 <= col < size):
            raise ValueError(f"{coord} 超出 {size}×{size} 棋盘")
        last = row * size + col
        if any(last in stones for stones in sides):
            raise ValueError(f"{coord} 已有棋子")
        stones = sides[turn % 2]
        stones.add(last)
        if any(window <= stones for window in windows) or turn + 1 == size * size:
            raise ValueError(f"走到 {coord} 时已经终局，没有下一手")
    side = len(history) % 2
    return encode(sides[side], sides[1 - side], last, size).unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="experience")
    parser.add_argument("--size", type=int, choices=(8, 16), default=8)
    parser.add_argument("moves", nargs="*", help="依次输入黑白双方坐标，如 D4 E4")
    args = parser.parse_args()
    try:
        boards = board_from_moves(args.moves, args.size)
    except ValueError as exc:
        parser.error(str(exc))
    move = predict_moves(load_policy(args.stage), boards).item()
    row, col = divmod(move, args.size)
    side = "黑" if len(args.moves) % 2 == 0 else "白"
    print(f"{args.size}×{args.size} · {args.stage} · {side}棋落子 {chr(65 + col)}{row + 1}")


if __name__ == "__main__":
    main()
