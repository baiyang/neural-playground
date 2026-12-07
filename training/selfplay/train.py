"""用终局证明和纯策略搜索生成自博弈，再用访问分布训练 CNN。"""
import argparse
from collections import deque
import hashlib
import json
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from training.selfplay.assess import assess
from training.selfplay.model import SelfPlayCNN
from training.selfplay.proofs import won_on_move
from training.selfplay.search import run_search
from training.train_experience import states_of, symmetry


def save_text(path, text):
    temp = path.with_suffix(".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def pack(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


class Progress:
    def __init__(self, directory, config, previous=None):
        self.directory = directory
        self.start = time.monotonic()
        if previous is not None:
            self.data = previous
            self.data["config"] = config
            self.start -= previous["seconds"]
            return
        self.data = dict(config=config, phase="初始化", round=0, rounds=[], live=None)
        for source, target in (("viewer.html", "index.html"), ("round_history.js", "round_history.js")):
            shutil.copyfile(Path(__file__).with_name(source), directory / target)
        self.update()

    def update(self, **changes):
        self.data.update(changes)
        self.data["seconds"] = round(time.monotonic() - self.start, 1)
        save_text(self.directory / "progress.js", "window.gomokuProgress=" + pack(self.data) + ";\n")

    def log(self, message):
        line = f"[{time.monotonic() - self.start:7.1f}s] {message}"
        print(line, flush=True)
        with (self.directory / "training.log").open("a", encoding="utf-8") as f:
            print(line, file=f)


def play_round(model, count, simulations, rng, progress, *, search_records=None):
    """冻结本轮模型。每盘从空盘开始，保存落子前的局面和搜索目标。"""
    config = progress.data["config"]
    size = config["board_size"]
    mode = config.get("search_mode", "terminal-proof")
    area = size ** 2
    boards = np.zeros((count, area), dtype=np.int8)
    last = np.full(count, -1)
    alive = np.arange(count)
    winner = np.zeros(count, dtype=np.int8)
    games = [[] for _ in range(count)]
    trace = []
    x_rows, pi_rows, owners, players = [], [], [], []
    model.eval()

    for ply in range(area):
        side = (-1) ** ply
        current = boards[alive]
        result = run_search(model, side * current, last[alive], simulations, rng, search_mode=mode)
        pi = result.policy
        ties = pi == pi.max(1, keepdims=True)
        moves = np.where(ties, rng.random(ties.shape), -1).argmax(1)

        x_rows.append(states_of(current, last[alive], side, size))
        pi_rows.append(pi)
        owners.append(alive)
        players.append(np.full(len(alive), side, dtype=np.int8))
        if search_records is not None:
            search_records.append((result.visits, result.proofs))

        for row, game in enumerate(alive):
            games[game].append(int(moves[row]))
        if alive[0] == 0:
            move = int(moves[0])
            top = np.argsort(-result.visits[0], kind="stable")[:3]
            trace.append(dict(move=move, prior_move=int(result.prior[0].argmax()),
                              played_visits=int(result.visits[0, move]),
                              top=[[int(a), int(result.visits[0, a])] for a in top if result.visits[0, a]],
                              target=float(pi[0, move]), proven_losses=int((result.proofs[0] == -1).sum())))

        boards[alive, moves] = side
        last[alive] = moves
        won = won_on_move(boards[alive], moves, side, size)
        winner[alive[won]] = side
        alive = alive[~won] if ply + 1 < area else alive[:0]
        progress.update(phase="自博弈", ply=ply + 1, completed=count - len(alive),
                        live=dict(steps=trace, result=int(winner[0]) if 0 not in alive else None))
        if ply == 0 or (ply + 1) % 16 == 0 or not len(alive):
            progress.log(f"第 {progress.data['round']} 轮 · 第 {ply + 1} 手 · 完赛 {count-len(alive)}/{count}")
        if not len(alive):
            break

    # z 对应同一局面的行棋方，只保存作终局核验。
    z = winner[np.concatenate(owners)] * np.concatenate(players)
    samples = np.concatenate(x_rows), np.concatenate(pi_rows), z
    records = [dict(moves=moves, winner=int(winner[i])) for i, moves in enumerate(games)]
    return samples, records, progress.data["live"]


def learn(model, optimizer, replay, steps, batch_size, rng, progress):
    """让网络匹配搜索分布，棋盘和策略目标同步做对称变换。"""
    x = np.concatenate([sample[0] for sample in replay])
    pi = np.concatenate([sample[1] for sample in replay])
    device = next(model.parameters()).device
    losses, curve = [], []
    progress.update(phase="训练", step=0, pool=len(x), curve=curve)
    model.train()
    for step in range(1, steps + 1):
        ids = rng.integers(len(x), size=batch_size)
        transform = int(rng.integers(8))
        boards = symmetry(x[ids], transform).copy()
        targets = symmetry(pi[ids].reshape(-1, *x.shape[-2:]), transform).copy()
        boards = torch.from_numpy(boards).to(device, dtype=torch.float32)
        targets = torch.from_numpy(targets).to(device).flatten(1)
        occupied = boards[:, :2].bool().any(1).flatten(1)
        # 使用有限负值，避免目标概率为零时乘上负无穷。
        log_probs = model(boards).masked_fill(occupied, -1e9).log_softmax(1)
        loss = -(targets * log_probs).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if step == 1 or step % 8 == 0 or step == steps:
            curve.append([step, float(np.mean(losses[-8:]))])
            progress.update(step=step, curve=curve)
    return float(np.mean(losses)), curve


def load_round_samples(directory, round_number):
    with np.load(directory / f"round-{round_number:02d}.npz", allow_pickle=False) as data:
        return tuple(data[key] for key in ("boards", "pi", "z"))


def restore_training(directory, config, completed, model, optimizer, rng):
    prefix = f"round-{completed:02d}"
    checkpoint = directory / (prefix + ".pt" if completed else "initial.pt")
    model.load_policy_weights(torch.load(checkpoint, map_location="cpu", weights_only=True))
    if completed:
        state_path = directory / (prefix + "-state.pt")
        if not state_path.is_file():
            raise ValueError(f"第 {completed} 轮缺少优化器和随机状态，可用该权重另开续训")
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        rng.bit_generator.state = state["rng"]
    first = max(1, completed - config["window"] + 1)
    return deque((load_round_samples(directory, r) for r in range(first, completed + 1)),
                 maxlen=config["window"])


def main(*, search_mode="terminal-proof"):
    from_scratch = search_mode != "terminal-proof"
    description = {
        "terminal-only": "从随机权重开始自博弈，只判实际走出的成五或满盘和棋。",
        "immediate": "从随机权重开始自博弈，检查双方一步成五与满盘和棋。",
    }.get(search_mode, __doc__)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--out", type=Path, required=True, help="训练产物目录")
    if from_scratch:
        parser.set_defaults(initial_weights=None, round_offset=0)
    else:
        parser.add_argument("--initial-weights", help="起始策略权重")
        parser.add_argument("--round-offset", type=int, default=0, help="累计轮次的起点")
    parser.add_argument("--rounds", type=int, default=50)
    parser.add_argument("--board-size", type=int, choices=(8, 16), default=16)
    parser.add_argument("--games", type=int, default=256, help="每轮自博弈盘数")
    parser.add_argument("--simulations", type=int, default=256, help="每手搜索模拟次数")
    parser.add_argument("--steps", type=int, default=256, help="每轮优化器更新次数")
    parser.add_argument("--batch", type=int, default=192)
    parser.add_argument("--window", type=int, default=10, help="经验池保留轮数")
    parser.add_argument("--seed", type=int, default=161901)
    parser.add_argument("--lr", type=float, default=.00055)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--selfplay-workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true", help="从上轮已写完的状态继续")
    parser.add_argument("--stop-after", type=int, help="恢复时指定本段的停止轮次")
    args = parser.parse_args()

    previous = None
    completed = 0
    if args.resume:
        saved = (args.out / "progress.js").read_text().split("=", 1)[1].strip().removesuffix(";")
        previous = json.loads(saved)
        if previous["config"].get("search_mode", "terminal-proof") != search_mode:
            parser.error("恢复时必须使用与已有实验相同的训练入口")
        if from_scratch and (previous["config"].get("initial_weights") or previous["config"].get("round_offset")):
            parser.error("此入口只能恢复随机初始化的实验")
        completed = len(previous["rounds"])
        extending = from_scratch and args.stop_after is not None and args.stop_after > completed
        if previous["phase"] == "完成" and not extending:
            parser.error("该实验已完成，可用最终权重另开续训目录")
        if extending:
            previous.pop("evaluation", None)
        for key in ("initial_weights", "round_offset", "rounds", "board_size", "games", "simulations", "steps",
                    "batch", "window", "seed", "lr", "device", "selfplay_workers"):
            if key in previous["config"]:
                setattr(args, key, previous["config"][key])
        if args.stop_after is not None:
            args.rounds = args.stop_after
    if min(args.rounds, args.games, args.steps, args.batch, args.simulations, args.window, args.selfplay_workers) < 1:
        parser.error("训练规模参数须大于零")
    if args.seed < 0 or args.round_offset < 0 or args.rounds < completed:
        parser.error("种子和轮次起点须非负，停止轮次不能早于已完成轮次")
    if args.selfplay_workers > args.games or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("进程数不能超过每轮盘数，学习率须为正数")

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(args.seed)
    model = SelfPlayCNN()
    if args.initial_weights:
        model.load_policy_weights(torch.load(args.initial_weights, map_location="cpu", weights_only=True))
    model.to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.0001)
    config = {k: v for k, v in vars(args).items() if k not in ("out", "resume", "stop_after")}
    config.update(search_mode=search_mode, policy_head="line",
                  parameters=sum(p.numel() for p in model.parameters()))
    if args.initial_weights:
        config["initial_sha256"] = hashlib.sha256(Path(args.initial_weights).read_bytes()).hexdigest()

    if previous is not None:
        replay = restore_training(args.out, config, completed, model, optimizer, rng)
        progress = Progress(args.out, config, previous)
        progress.log(f"已恢复第 {completed} 轮权重与训练状态")
    else:
        args.out.mkdir(parents=True, exist_ok=False)
        progress = Progress(args.out, config)
        torch.save(model.state_dict(), args.out / "initial.pt")
        progress.log(f"{args.initial_weights or '随机初始化'} · {config['parameters']} 个策略参数 · {args.device} · {args.rounds} 轮 × {args.games} 盘")
        replay = deque(maxlen=args.window)
    save_text(args.out / "config.json", pack(config))

    workers = None
    if args.selfplay_workers > 1:
        from training.selfplay.parallel import ParallelSelfPlay
        workers = ParallelSelfPlay(args.selfplay_workers)
    try:
        for r in range(completed + 1, args.rounds + 1):
            progress.update(round=r, phase="自博弈", completed=0, ply=0, step=0, live=None, curve=[])
            search_records = []
            if workers is None:
                samples, games, example = play_round(model, args.games, args.simulations, rng, progress,
                                                     search_records=search_records)
            else:
                source = args.out / (f"round-{r-1:02d}.pt" if r > 1 else "initial.pt")
                samples, games, example, search_records = workers.play(source, rng, progress)

            prefix = args.out / f"round-{r:02d}"
            save_text(prefix.with_suffix(".jsonl"), "".join(pack(game) + "\n" for game in games))
            archive = dict(zip(("boards", "pi", "z"), samples, strict=True))
            for key, parts in zip(("visits", "proofs"), zip(*search_records, strict=True), strict=True):
                archive[key] = np.concatenate(parts)
            np.savez_compressed(prefix.with_suffix(".npz"), **archive)
            del archive, search_records
            replay.append(samples)
            loss, curve = learn(model, optimizer, replay, args.steps, args.batch, rng, progress)
            torch.save(model.state_dict(), prefix.with_suffix(".pt"))
            state_path = args.out / f"round-{r:02d}-state.pt"
            tmp = state_path.with_suffix(".tmp")
            torch.save(dict(optimizer=optimizer.state_dict(), rng=rng.bit_generator.state), tmp)
            tmp.replace(state_path)
            outcomes = [game["winner"] for game in games]
            lengths = [len(game["moves"]) for game in games]
            item = dict(round=r, states=len(samples[2]), black=outcomes.count(1), white=outcomes.count(-1),
                        draw=outcomes.count(0), nine=lengths.count(9), mean_plies=sum(lengths) / len(lengths),
                        policy_loss=loss, example=example, curve=curve)
            save_text(args.out / f"round-{r:02d}-metrics.json", pack(item))
            progress.data["rounds"].append(item)
            progress.update()
            progress.log(f"第 {r} 轮 · {item['states']} 个局面 · 黑胜/和/白胜 {item['black']}/{item['draw']}/{item['white']} · 策略损失 {loss:.3f}")
    finally:
        if workers is not None:
            workers.close()

    progress.update(phase="评测")
    result = assess(model.eval(), args.out, config, progress.log)
    save_text(args.out / "evaluation.json", pack(result))
    progress.update(phase="完成", evaluation=result)
    progress.log("训练及独立对弈评测完成。")


if __name__ == "__main__":
    main()
