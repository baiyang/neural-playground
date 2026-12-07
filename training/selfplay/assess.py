"""训练后用同一批开局换色，比较纯策略的直接落子能力。"""
import numpy as np
import torch

from inference.policy import load_policy
from training.selfplay.model import SelfPlayCNN
from training.train_experience import arena


def assess(model, directory, config, log=print):
    device = next(model.parameters()).device
    source = config.get("initial_weights") or directory / "initial.pt"
    weights = torch.load(source, map_location="cpu", weights_only=True)
    initial = SelfPlayCNN.from_weights(weights).to(device).eval()
    size = config["board_size"]
    rng = np.random.default_rng(120479 + size)
    openings = [rng.choice(size ** 2, length, replace=False).tolist()
                for length in (3, 4, 5) for _ in range(32)]
    results = dict(board_size=size, mode="direct_policy")
    for key, opponent in (("direct_initial", initial), ("direct_experience", load_policy("experience").to(device))):
        results[key] = arena(model, opponent, openings, size)
        log(f"{key} · 96 种开局换色 · 胜/和/负 {results[key]['WDL']}")
    return results
