"""Train a four-frame visual policy with clipped PPO."""

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.torch_layers import NatureCNN
from stable_baselines3.common.vec_env import DummyVecEnv

from game import ROOT, ChromeSession, DinoEnv
from preview import Preview, write_atomic


def save_checkpoint(model, path):
    pending = path.with_name("." + path.name)
    try:
        model.save(pending)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class Progress(BaseCallback):
    def __init__(self, out, interval):
        super().__init__()
        self.out = out
        self.interval = interval
        self.scores = deque(maxlen=100)
        self.started = time.monotonic()
        self.updates = 0
        self.preview = Preview(out / "preview")
        self.previous_seconds = 0.0
        if (out / "progress.jsonl").exists():
            self.previous_seconds = json.loads(
                (out / "progress.jsonl").read_text().splitlines()[-1]
            )["seconds"]

    def _on_step(self):
        # SB3 automatically resets a finished slot. Keep its true terminal frame.
        info = self.locals["infos"][0]
        done = self.locals["dones"][0]
        frames = info["terminal_observation"] if done else self.locals["new_obs"][0]
        self.preview.update(
            frames[-1],
            int(self.locals["actions"][0]),
            info["score"],
            done,
            self.num_timesteps,
        )
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.scores.append(info["score"])
        return True

    def record_update(self):
        # Called after optimizer updates, so checkpoint labels include exactly
        # the stated number of environment transitions.
        self.updates += 1
        row = {
            "steps": self.num_timesteps,
            "seconds": round(
                self.previous_seconds + time.monotonic() - self.started, 1
            ),
            "rolling_episodes": len(self.scores),
        }
        if self.scores:
            row["training_score_median"] = float(np.median(self.scores))
        for name in ("policy_gradient_loss", "value_loss", "entropy_loss", "approx_kl"):
            value = self.logger.name_to_value.get("train/" + name)
            if value is not None:
                row[name] = float(value)
        with (self.out / "progress.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if self.updates % self.interval == 0:
            save_checkpoint(self.model, self.out / f"ppo-{self.num_timesteps}.zip")
        if self.updates % 4 == 0 or self.updates == 1:
            print(json.dumps(row), flush=True)

    def _on_rollout_start(self):
        if self.n_calls:
            self.record_update()

    def _on_training_end(self):
        self.record_update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=131072)
    parser.add_argument("--envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=37)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "visual-ppo")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--chrome")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.steps <= 0 or args.envs < 1:
        parser.error("steps and envs must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    try:
        with (args.out / "config.json").open("x") as metadata:
            json.dump(vars(args), metadata, default=str)
    except FileExistsError:
        parser.error("choose a new output directory to keep each run reproducible")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    browser = ChromeSession(args.chrome)
    env = None
    try:
        env = DummyVecEnv(
            [lambda i=i: DinoEnv(browser, args.seed + i) for i in range(args.envs)]
        )
        settings = {
            "n_steps": 128,
            "batch_size": 128,
            "n_epochs": 4,
            "gamma": 0.99,
            "gae_lambda": 0.95,
            "learning_rate": 0.0003,
            "ent_coef": 0.01,
            "clip_range": 0.2,
        }
        if args.resume:
            model = PPO.load(args.resume, env=env, device=args.device)
            settings = {k: getattr(model, k) for k in settings}
            settings = {
                k: float(v(1)) if callable(v) else v for k, v in settings.items()
            }
            env.seed(args.seed)
            history = args.resume.parent / "progress.jsonl"
            if history.exists():
                rows = [
                    line
                    for line in history.read_text().splitlines()
                    if json.loads(line)["steps"] <= model.num_timesteps
                ]
                if rows:
                    (args.out / "progress.jsonl").write_text("\n".join(rows) + "\n")
        else:
            model = PPO(
                "CnnPolicy",
                env,
                seed=args.seed,
                device=args.device,
                policy_kwargs={
                    "features_extractor_class": NatureCNN,
                    "features_extractor_kwargs": {"features_dim": 256},
                    "net_arch": [],
                },
                **settings,
            )
        config = {
            **vars(args),
            **settings,
            "chrome_version": browser.browser.version,
            "target_steps": args.steps + model.num_timesteps,
            "input_shape": [4, 64, 256],
            "action_repeat": 2,
            "features": 256,
        }
        write_atomic(
            args.out / "config.json", json.dumps(config, default=str, indent=2).encode()
        )
        model.learn(
            total_timesteps=args.steps,
            reset_num_timesteps=not args.resume,
            callback=Progress(args.out, interval=8),
        )
        save_checkpoint(model, args.out / "final.zip")
    finally:
        if env is not None:
            env.close()
        browser.close()


if __name__ == "__main__":
    main()
