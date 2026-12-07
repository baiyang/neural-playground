"""用归档的两个测试集及同一组开局重测三套学生权重。"""
import json
from pathlib import Path

import numpy as np
import torch

from inference.policy import STAGES, load_policy, predict_moves
from training.train_experience import arena

TEST_DIR = Path(__file__).resolve().parents[1] / "data" / "test"


def main():
    torch.set_num_threads(2)
    models = {stage: load_policy(stage) for stage in STAGES}
    for filename in ("baseline_tactics.npz", "teacher_games.npz"):
        with np.load(TEST_DIR / filename, allow_pickle=False) as data:
            boards = torch.from_numpy(data["boards"]).float()
            moves = torch.from_numpy(data["moves"])
        for stage, model in models.items():
            correct = (predict_moves(model, boards) == moves).sum().item()
            print(f"{filename:20} {stage:12} {correct}/{len(moves)}  {correct/len(moves):.1%}")
    openings = json.loads((TEST_DIR / "openings.json").read_text())
    for first, second in [("tactics", "old"), ("experience", "old"), ("experience", "tactics")]:
        wins, draws, losses = arena(models[first], models[second], openings)["WDL"]
        print(f"{first} 对 {second}：{wins} 胜 {draws} 和 {losses} 负")


if __name__ == "__main__":
    main()
