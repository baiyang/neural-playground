"""Play Chrome Dino with a trained visual policy and save per-game results."""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from stable_baselines3 import PPO

from game import ACTIONS, ROOT, ChromeSession, DinoEnv, decode_frame
from preview import Preview


@dataclass
class RoundLog:
    preview: Preview | None = None
    actions: list = field(default_factory=lambda: [0, 0, 0])
    gaps: list = field(default_factory=list)
    frames: list = field(default_factory=list)

    def record(self, action, frame, capture):
        if capture and sum(self.actions) % 4 == 0:
            self.frames.append(frame.copy())
        self.actions[action] += 1

    def save_replay(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        frames = [
            ImageOps.invert(Image.fromarray(f)).resize(
                (512, 128), Image.Resampling.NEAREST
            )
            for f in self.frames
        ]
        frames[0].save(
            path, save_all=True, append_images=frames[1:], duration=133, loop=0
        )


def make_player(path, baseline):
    if baseline == "idle":
        return lambda obs, rng: 0
    if baseline == "random":
        return lambda obs, rng: int(rng.integers(3))
    if baseline == "rule":
        # Fixed day/night-independent pixel window just in front of the runner.
        # It gives a deliberately simple, reproducible reference for jump timing.
        return lambda obs, rng: int(np.any(obs[-1, 41:54, 35:68] > 70))
    model = PPO.load(path, device="cpu")
    return lambda obs, rng: int(model.predict(obs, deterministic=True)[0].item())


def fixed_round(session, seed, player, rng, log, target, capture):
    env = DinoEnv(session, skip_runway=False)
    try:
        obs, _ = env.reset(seed=seed)
        for _ in range(120 * target + 600):
            action = player(obs, rng)
            log.record(action, obs[-1], capture)
            obs, _, done, _, info = env.step(action)
            if done or info["score"] >= target:
                return info["score"], done
        raise RuntimeError("The game did not reach a terminal condition.")
    finally:
        env.close()


def realtime_round(session, seed, player, rng, log, target, capture):
    page = session.new_game(seed, fixed_clock=False)
    try:
        page.keyboard.press("ArrowUp", delay=100)
        page.wait_for_function("Runner.getInstance().playCount > 0")
        held = 0
        obs = None
        last = None
        timeout = time.monotonic() + target / 4 + 30
        while time.monotonic() < timeout:
            frame, status, stamp = page.evaluate("() => dinoAgent.nextObservation()")
            frame = decode_frame(frame)
            if status["crashed"] or status["score"] >= target:
                if log.preview:
                    log.preview.update(frame, held, status["score"], True, None)
                return status["score"], status["crashed"]
            if obs is None:
                obs = np.stack([frame] * 4)
            else:
                log.gaps.append(stamp - last)
                obs[:-1] = obs[1:]
                obs[-1] = frame
            last = stamp
            action = player(obs, rng)
            log.record(action, frame, capture)
            if log.preview:
                log.preview.update(frame, action, status["score"], False, None)
            if action != held:
                if held:
                    page.keyboard.up(ACTIONS[held])
                if action:
                    page.keyboard.down(ACTIONS[action])
                held = action
        raise RuntimeError(
            "Real-time game stalled; check browser visibility and focus."
        )
    finally:
        page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", type=Path, default=ROOT / "weights" / "visual-ppo.zip"
    )
    parser.add_argument("--baseline", choices=["idle", "random", "rule"])
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument(
        "--target", type=int, default=500, help="Stop a game at this displayed score"
    )
    parser.add_argument(
        "--fixed-clock",
        action="store_true",
        help="Advance native physics at fixed 60 Hz",
    )
    parser.add_argument(
        "--show", action="store_true", help="Show the isolated game window"
    )
    parser.add_argument("--chrome")
    parser.add_argument(
        "--preview",
        type=Path,
        help="Publish this real-time game to a dashboard preview directory",
    )
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--replay",
        type=Path,
        help="Save the first episode's actual network input as GIF",
    )
    args = parser.parse_args()
    if args.games < 1 or args.target < 1:
        parser.error("--games and --target must be positive")
    if args.preview and args.fixed_clock:
        parser.error("--preview requires real-time play")
    torch.set_num_threads(1)
    player = make_player(args.model, args.baseline)
    session = ChromeSession(args.chrome, visible=args.show)
    rounds = []
    preview = Preview(args.preview) if args.preview else None
    try:
        play = fixed_round if args.fixed_clock else realtime_round
        for i in range(args.games):
            seed = args.seed + i
            log = RoundLog(preview=preview)
            capture = bool(args.replay and i == 0)
            score, crashed = play(
                session,
                seed,
                player,
                np.random.default_rng(seed),
                log,
                args.target,
                capture,
            )
            row = {
                "seed": seed,
                "score": score,
                "crashed": crashed,
                "actions": log.actions,
            }
            if log.gaps:
                row["decision_interval_ms_p95"] = round(
                    float(np.percentile(log.gaps, 95)), 2
                )
            rounds.append(row)
            if capture:
                log.save_replay(args.replay)
            print(json.dumps(row), flush=True)
    finally:
        session.close()
    scores = sorted(r["score"] for r in rounds)
    result = {
        "player": args.baseline or str(args.model),
        "clock": "fixed" if args.fixed_clock else "real",
        "target": args.target,
        "games": args.games,
        "chrome": session.browser.version,
        "median": float(np.median(scores)),
        "minimum": min(scores),
        "bottom_decile_mean": float(
            np.mean(scores[: max(1, int(np.ceil(len(scores) * 0.1)))])
        ),
        "target_reached": sum(score >= args.target for score in scores),
        "rounds": rounds,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rounds"}))


if __name__ == "__main__":
    main()
