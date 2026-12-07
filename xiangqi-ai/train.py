"""独立的象棋自博弈训练。运行 python train.py --help 查看参数。"""
import argparse
from collections import deque
import csv
import fcntl
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from board import State, UNFINISHED, encode
from model import XiangqiNet
from search import Node, search


def atomic_text(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf8")
    temporary.replace(path)


def json_text(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Progress:
    def __init__(self, directory, config, previous=None):
        self.directory = directory
        self.data = previous or dict(round=0, rounds=[], curve=[], steps=0, seconds=0)
        self.start = time.monotonic() - self.data["seconds"]
        self.update(config=config, phase="初始化", error=None)

    def update(self, **changes):
        self.data.update(changes)
        self.data["seconds"] = round(time.monotonic() - self.start, 1)
        payload = json_text(self.data)
        atomic_text(self.directory / "progress.json", payload + "\n")
        atomic_text(self.directory / "progress.js", "window.xiangqiProgress=" + payload + ";\n")

    def log(self, message):
        line = f"[{time.monotonic() - self.start:7.1f}s] {message}"
        print(line, flush=True)
        with (self.directory / "training.log").open("a", encoding="utf8") as out:
            print(line, file=out)


def choose(counts, ply, rng):
    if ply < 24:
        return int(rng.choice(len(counts), p=counts / counts.sum()))
    return int(rng.choice(np.flatnonzero(counts == counts.max())))


def generate(model, args, rng, progress):
    """Generate games in lockstep so each simulation makes one inference call."""
    games = [State() for _ in range(args.games)]
    records = [[] for _ in games]
    outcomes = [None] * len(games)
    active = list(range(len(games)))
    progress.update(phase="自博弈", ply=0, finished=0, capped=0)
    model.eval()
    for ply in range(args.max_plies + 1):
        roots, eligible = [], []
        for i in active:
            root = Node(games[i])
            if root.result != UNFINISHED:
                outcomes[i] = root.result * root.state.side
            elif ply < args.max_plies:
                roots.append(root)
                eligible.append(i)
        if ply % 12 == 0 or not eligible:
            done = sum(result is not None for result in outcomes)
            progress.update(ply=ply, finished=done, capped=args.games - done if not eligible else 0)
            number = progress.data["round"]
            progress.log(f"第 {number} 轮 · {ply} 手 · 已判定 {done}/{args.games} 盘")
        if not eligible:
            break
        search(model, roots, args.simulations, rng)
        for i, root in zip(eligible, roots, strict=True):
            edge = choose(root.counts, ply, rng)
            records[i].append((root.state.features(), root.ids, root.counts.astype(np.uint16), root.state.side))
            games[i] = root.state.child(root.moves[edge])
        active = eligible
    samples = []
    for game, outcome in zip(records, outcomes, strict=True):
        for features, ids, visits, side in game:
            samples.append((features, ids, visits, 2 if outcome is None else outcome * side))
    stats = dict(red=outcomes.count(1), black=outcomes.count(-1), draws=outcomes.count(0),
                 capped=outcomes.count(None), games=len(games), samples=len(samples))
    return samples, stats


def collate(samples, device):
    count = len(samples)
    width = max(len(row[1]) for row in samples)
    actions = np.zeros((count, width), dtype=np.int64)
    valid = np.zeros((count, width), dtype=bool)
    target = np.zeros((count, width), dtype=np.float32)
    outcomes = np.empty(count, dtype=np.float32)
    for i, (_, ids, visits, outcome) in enumerate(samples):
        n = len(ids)
        actions[i, :n], valid[i, :n] = ids, True
        target[i, :n] = visits / visits.sum()
        outcomes[i] = outcome
    boards = torch.from_numpy(encode([row[0] for row in samples])).to(
        device=device, memory_format=torch.channels_last)
    return boards, *(torch.from_numpy(x).to(device) for x in (actions, valid, target, outcomes))


def learn(model, optimizer, pool, args, rng, progress):
    device = next(model.parameters()).device
    model.train()
    progress.update(phase="训练", step=0, pool=len(pool))
    measurements = []
    csv_path = progress.directory / "loss.csv"
    with csv_path.open("a", encoding="utf8", newline="") as output:
        writer = csv.writer(output)
        if output.tell() == 0:
            writer.writerow(["global_step", "round", "step", "total", "policy", "value", "value_samples"])
        for step in range(1, args.steps + 1):
            subset = [pool[i] for i in rng.integers(len(pool), size=args.batch)]
            boards, ids, valid, targets, outcomes = collate(subset, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits, values = model(boards)
            scores = logits.float().gather(1, ids).masked_fill(~valid, -1e9)
            policy_loss = -(targets * scores.log_softmax(1)).sum(1).mean()
            has_value = outcomes != 2
            value_error = (values.float() - outcomes).square()
            value_loss = (value_error * has_value).sum() / has_value.sum().clamp_min(1)
            total = policy_loss + value_loss
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
            total_n, policy_n, value_n, value_count = torch.stack([
                total.detach(), policy_loss.detach(), value_loss.detach(), has_value.sum()
            ]).tolist()
            global_step = progress.data["steps"] + 1
            point = [total_n, policy_n, value_n, int(value_count)]
            writer.writerow([global_step, progress.data["round"], step, total_n, policy_n,
                             value_n if value_count else "", int(value_count)])
            measurements.append(point)
            progress.data["steps"] = global_step
            if step % 8 == 0 or step == args.steps:
                output.flush()
                recent = measurements[-(step % 8 or 8):]
                average = np.asarray(recent).mean(0).tolist()
                value_rows = [item[2] for item in recent if item[3] > 0]
                average[2] = float(np.mean(value_rows)) if value_rows else None
                progress.data["curve"].append([global_step, *average[:3]])
                progress.update(step=step)
        return np.mean(measurements, axis=0).tolist()


def write_samples(filename, samples):
    features, ids, visits, outcomes = zip(*samples, strict=True)
    splits = np.cumsum([0, *map(len, ids)], dtype=np.int32)
    temporary = filename.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, features=features, ids=np.concatenate(ids),
                        visits=np.concatenate(visits), outcomes=outcomes, splits=splits)
    temporary.replace(filename)


def read_samples(filename):
    with np.load(filename, allow_pickle=False) as archive:
        features, ids, visits, outcomes, splits = (
            archive[key] for key in ("features", "ids", "visits", "outcomes", "splits")
        )
    return [(x, ids[a:b], visits[a:b], z) for x, z, a, b in
            zip(features, outcomes, splits[:-1], splits[1:], strict=True)]


def save_checkpoint(path, model, optimizer, rng, completed, progress):
    temp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), round=completed,
                    rng=rng.bit_generator.state, progress=progress.data), temp)
    temp.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--games", type=int, default=48)
    parser.add_argument("--simulations", type=int, default=16)
    parser.add_argument("--max-plies", type=int, default=144)
    parser.add_argument("--steps", type=int, default=192)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.games, args.simulations, args.max_plies,
           args.steps, args.batch, args.window) <= 0 or args.simulations > 65535:
        parser.error("数量必须为正整数，模拟次数最多为 65535")
    return args


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    lock_path = args.out / ".train.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("此目录已有训练在运行") from None
        run(args, lock_path)


def run(args, lock_path):
    if not args.resume and any(entry != lock_path for entry in args.out.iterdir()):
        raise SystemExit("产物目录已存在，请指定新目录或使用 --resume")
    checkpoint = args.out / "latest.pt"
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True
    model = XiangqiNet().to(device=args.device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    config = {key: val for key, val in vars(args).items() if key not in {"out", "resume"}}
    previous, completed = None, 0
    replay = deque(maxlen=args.window)
    if args.resume:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        rng.bit_generator.state = saved["rng"]
        previous, completed = saved["progress"], saved["round"]
        if args.rounds < completed:
            raise SystemExit(f"目标轮数不能小于已完成的 {completed} 轮")
        for n in range(max(1, completed - args.window + 1), completed + 1):
            replay.append(read_samples(args.out / f"round-{n:03d}.npz"))
        csv_path = args.out / "loss.csv"
        if csv_path.exists():
            lines = csv_path.read_text(encoding="utf8").splitlines()
            atomic_text(csv_path, "\n".join(lines[:previous["steps"] + 1]) + "\n")
    shutil.copyfile(Path(__file__).with_name("web") / "progress.html", args.out / "progress.html")
    progress = Progress(args.out, config, previous)
    if not args.resume:
        torch.save(model.state_dict(), args.out / "initial.pt")
        save_checkpoint(checkpoint, model, optimizer, rng, 0, progress)
    progress.log(f"{args.device} · 从第 {completed + 1} 轮开始 · 目标 {args.rounds} 轮")
    try:
        for n in range(completed + 1, args.rounds + 1):
            progress.update(round=n)
            samples, stats = generate(model, args, rng, progress)
            write_samples(args.out / f"round-{n:03d}.npz", samples)
            replay.append(samples)
            pool = [sample for group in replay for sample in group]
            total, policy, value, value_count = learn(model, optimizer, pool, args, rng, progress)
            summary = dict(round=n, **stats, simulations=args.simulations, updates=args.steps,
                           total=total, policy=policy,
                           value=value if value_count else None)
            progress.data["rounds"].append(summary)
            progress.update(phase="已保存")
            save_checkpoint(checkpoint, model, optimizer, rng, n, progress)
            progress.log(f"第 {n} 轮完成 · 样本 {len(samples)} · "
                         f"总 loss {total:.4f} · 策略 {policy:.4f} · 价值 {summary['value']}")
        progress.update(phase="完成")
    except (Exception, KeyboardInterrupt) as error:
        progress.update(phase="中断", error=str(error) or type(error).__name__)
        raise


if __name__ == "__main__":
    main()
