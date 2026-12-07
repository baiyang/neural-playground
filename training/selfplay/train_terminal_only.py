"""从随机初始化开始，只用已落子的成五和满盘判定来做 MCTS 自博弈。"""

from training.selfplay.train import main


if __name__ == "__main__":
    main(search_mode="terminal-only")
