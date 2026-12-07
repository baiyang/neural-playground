"""从随机权重开始自博弈，检查双方的一步成五点。"""

from training.selfplay.train import main


if __name__ == "__main__":
    main(search_mode="immediate")
