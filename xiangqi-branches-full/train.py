"""Train from this network's own self-play and counterfactual branch searches."""

import argparse
import csv
import fcntl
import io
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model import ARCHITECTURE, HISTORY, STATE, WINDOW, BranchTransformer

HERE = Path(__file__).resolve().parent


def atomic(path, write):
    tmp = path.with_suffix(path.suffix + ".tmp")
    write(tmp)
    os.replace(tmp, path)


LOSS_WEIGHTS = {
    "policy": 1.0,
    "value": 1.0,
    "branchGap": 0.5,
    "ranking": 0.6,
    "worstReply": 0.5,
    "terminal": 0.7,
    "mate": 0.15,
    "danger": 0.15,
    "wdl": 0.2,
    "capture": 0.1,
}
LOSSES = ("loss", *LOSS_WEIGHTS)


@torch.inference_mode()
def predict(model, inputs, device):
    root, board, prefix, legal, history, state = zip(*inputs)
    span = max(1, max(map(len, legal)))
    ids = [m + [0] * (span - len(m)) for m in legal]
    tensors = [
        torch.as_tensor(np.asarray(v), device=device) for v in (root, board, prefix)
    ]
    features = [
        torch.as_tensor(np.asarray(v, dtype=np.float32), device=device)
        for v in (history, state)
    ]
    actions = torch.as_tensor(np.asarray(ids), device=device)
    logits, values, *_ = model(*tensors, *features, actions)
    predictions = torch.cat((values[:, None], logits), dim=1).tolist()
    return [
        {"logits": row[1 : 1 + len(m)], "value": row[0]}
        for row, m in zip(predictions, legal)
    ]


class SearchBatch:
    """Reuse a CUDA graph for the many short, synchronous self-play batches."""

    @torch.inference_mode()
    def __init__(self, model, device, size):
        self.device = device
        self.model = model
        self.size = size
        self.capacity = 64
        self.buffer = torch.zeros(
            (size, 180 + WINDOW + HISTORY + STATE + self.capacity), device=device
        )
        self.buffer[:, 180 : 180 + WINDOW] = 8100
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.run()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.output = self.run()

    def run(self):
        root, board, prefix, history, state, actions = self.buffer.split(
            (90, 90, WINDOW, HISTORY, STATE, self.capacity), dim=1
        )
        scores, values, *_ = self.model(
            root.long(), board.long(), prefix.long(), history, state, actions.long()
        )
        return torch.cat((values[:, None], scores), dim=1)

    @torch.inference_mode()
    def __call__(self, inputs):
        if len(inputs) > self.size or any(
            len(row[3]) > self.capacity for row in inputs
        ):
            return predict(self.model, inputs, self.device)
        batch = np.asarray(
            [
                root
                + board
                + prefix
                + history
                + state
                + moves
                + [0] * (self.capacity - len(moves))
                for root, board, prefix, moves, history, state in inputs
            ],
            dtype=np.float32,
        )
        self.buffer[: len(inputs)].copy_(torch.from_numpy(batch))
        self.graph.replay()
        rows = self.output[: len(inputs)].tolist()
        return [
            {"logits": row[1 : 1 + len(x[3])], "value": row[0]}
            for row, x in zip(rows, inputs)
        ]


class Progress:
    def __init__(self, out, history, opts, elapsed):
        self.out = out
        self.start = time.monotonic() - elapsed
        self.state = {
            "lossWeights": LOSS_WEIGHTS,
            "history": history,
            "gamesPerRound": opts.games,
            "updates": opts.updates,
            "simulations": opts.simulations,
            "branchSimulations": opts.branch_simulations,
            "targetSeconds": opts.minutes * 60 if opts.rounds is None else None,
            "targetRounds": opts.rounds,
            "startRound": len(history),
            "seed": opts.seed,
        }

    def update(self, **kw):
        self.state.update(
            kw,
            updated=time.strftime("%Y-%m-%d %H:%M:%S"),
            elapsed=round(time.monotonic() - self.start, 1),
        )
        template = (HERE / "web/progress.html.in").read_text()
        content = json.dumps(self.state, ensure_ascii=False, allow_nan=False)
        atomic(self.out / "progress.json", lambda p: p.write_text(content))
        atomic(
            self.out / "progress.html",
            lambda p: p.write_text(template.replace("/*DATA*/", content)),
        )
        if self.out == HERE / "selfplay":
            panel = self.state.copy()
            if "board" in panel:
                panel["board"] = os.path.relpath(self.out / panel["board"], HERE)
            data = json.dumps(panel, ensure_ascii=False, allow_nan=False)
            atomic(
                HERE / "progress.html",
                lambda p: p.write_text(template.replace("/*DATA*/", data)),
            )


def collect(model, options, number, progress, device, records_only=False):
    model.eval()
    batch_predict = None
    if torch.device(device).type == "cuda" and not records_only:
        # Avoid evaluating dozens of empty boards after most self-play games finish.
        buckets = [
            SearchBatch(model, device, size)
            for size in sorted(
                {min(n, options.games) for n in (4, 12, 24, 48, options.games)}
            )
        ]

        def batch_predict(inputs):
            result = []
            for at in range(0, len(inputs), options.games):
                rows_in = inputs[at : at + options.games]
                engine = next(b for b in buckets if b.size >= len(rows_in))
                result.extend(engine(rows_in))
            return result

    cmd = [
        "node",
        str(HERE / "training.js"),
        str(options.games),
        str(options.simulations),
        str(options.seed + number * 104729),
        str(options.branch_every),
        str(int(records_only)),
        str(options.branch_simulations),
    ]
    rows, pairs, focus, games = [], [], [], []
    last = time.monotonic()
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            for line in proc.stdout:
                x = json.loads(line)
                if "game" in x:
                    g = x["game"]
                    if records_only:
                        games.append(g)
                        continue
                    rows.extend(g.pop("rows"))
                    pairs.extend(g.pop("pairs"))
                    focus.extend(g.pop("focus"))
                    games.append(g)
                    progress.update(
                        completed=len(games), positions=len(rows), pairs=len(pairs)
                    )
                else:
                    result = (
                        batch_predict(x["leaves"])
                        if batch_predict
                        else predict(model, x["leaves"], device)
                    )
                    proc.stdin.write(
                        json.dumps(result, separators=(",", ":"), allow_nan=False)
                        + "\n"
                    )
                    proc.stdin.flush()
                    if progress and time.monotonic() - last > 4:
                        progress.update(batches=x["batches"])
                        last = time.monotonic()
            if proc.wait() or len(games) != options.games:
                raise RuntimeError("自博弈没有全部完成")
        finally:
            if proc.poll() is None:
                proc.kill()
    return rows, pairs, focus, games


def mirror(actions, flip):
    a = actions[flip]
    orig, dst = a // 90, a % 90
    reflected = (orig + 8 - 2 * (orig % 9)) * 90 + dst + 8 - 2 * (dst % 9)
    actions[flip] = np.where(a == 8100, 8100, reflected)


def masked_mean(items, mask):
    return (items * mask).sum() / mask.sum().clamp_min(1)


def binary_loss(logits, labels, valid):
    # Balance the few verified tactical moves against ordinary legal actions.
    positive = valid & labels
    negative = valid & ~labels
    return masked_mean(F.softplus(-logits), positive) + masked_mean(
        F.softplus(logits), negative
    )


def capture_targets(rows, flip, width, device):
    """Expand sparse square flags after applying the same reflection as the move."""
    codes = np.zeros((len(rows), width, 90), dtype=np.uint8)
    for i, candidates in enumerate(rows):
        if candidates is None:
            continue
        for j, captures in enumerate(candidates):
            for code in captures:
                square, flags = divmod(code, 4)
                if flip[i]:
                    square += 8 - 2 * (square % 9)
                codes[i, j, square] = flags
    bits = torch.as_tensor(codes, device=device)
    return torch.stack((bits != 0, (bits & 1) != 0, (bits & 2) != 0), dim=-1)


def capture_loss(logits, labels, occupied, legal):
    # Balance positives/negatives per channel, ignoring padding and all non-mover squares.
    valid = (occupied & legal.unsqueeze(-1)).unsqueeze(-1)
    positive = valid & labels
    negative = valid & ~labels

    def mean_per_channel(values, mask):
        dims = (0, 1, 2)
        return (values * mask).sum(dims) / mask.sum(dims).clamp_min(1)

    return (
        mean_per_channel(F.softplus(-logits), positive)
        + mean_per_channel(F.softplus(logits), negative)
    ).mean()


def group_losses(values, targets, raw_ranks, lengths, priorities):
    """Same min over replies as in the board, then compare two candidates from one root."""
    n = len(priorities)
    if len(lengths) != 2 * n or min(lengths) < 1 or sum(lengths) != values.numel():
        raise ValueError("分支配对结构错误")
    device = values.device
    widths = torch.tensor(lengths, device=device)
    cols = torch.arange(max(lengths), device=device)
    ids = (widths.cumsum(0) - widths)[:, None] + cols
    valid = cols < widths[:, None]
    ids = ids.masked_fill(~valid, 0)

    def grouped(x):
        return x[ids].masked_fill(~valid, 2.0)

    pred = grouped(values)
    truth = grouped(targets)
    scores = pred.amin(1)
    labels = truth.amin(1)
    ranking_scores = grouped(raw_ranks.tanh()).amin(1)
    # Supervise both the group's worst score and which opponent line is critical.
    worst_error = masked_mean(
        F.smooth_l1_loss(scores, labels, reduction="none"), widths > 1
    )
    weakest = pred.gather(1, truth.argmin(1, keepdim=True))
    distinguish = valid & ((truth - labels[:, None]) >= 0.15)
    worst = worst_error + masked_mean(F.relu(0.12 + weakest - pred), distinguish)
    diff = scores[:n] - scores[n:]
    raw_diff = ranking_scores[:n] - ranking_scores[n:]
    target_diff = labels[:n] - labels[n:]
    exact = torch.tensor(priorities, dtype=torch.bool, device=device)
    gap = masked_mean(F.smooth_l1_loss(diff, target_diff, reduction="none"), ~exact)
    direction = torch.where(exact, 1.0, target_diff.sign())
    margin = torch.where(exact, 0.30, 0.12)
    rank = masked_mean(
        F.relu(margin - direction * diff) + 0.5 * F.relu(margin - direction * raw_diff),
        exact | (target_diff.abs() >= 0.15),
    )
    return gap, rank, worst


def update(model, optimizer, replay, pair_replay, hard_pairs, focus, size, device):
    focused = size // 4 if focus else 0
    ordinary = random.choices(replay, k=size - focused) + random.choices(
        focus, k=focused
    )
    n = size // 6 if pair_replay else 0
    hard = n // 2 if hard_pairs else 0
    pairs = random.choices(pair_replay, k=n - hard) + random.choices(hard_pairs, k=hard)
    groups = [p[0] for p in pairs] + [p[1] for p in pairs]
    data = ordinary + [leaf for group in groups for leaf in group]
    (
        roots,
        boards,
        prefixes,
        moves,
        history,
        state,
        counts,
        z,
        terminal,
        tactics,
        known,
        captures,
    ) = zip(*data)
    pair_flip = [random.random() < 0.5 for _ in pairs]
    flip = np.array(
        [random.random() < 0.5 for _ in ordinary]
        + [flag for flag, group in zip(pair_flip + pair_flip, groups) for _ in group]
    )
    tensors = []
    for boards_in in (roots, boards):
        x = np.array(boards_in, dtype=np.int64).reshape(-1, 10, 9)
        x[flip] = x[flip, :, ::-1]
        tensors.append(torch.as_tensor(x.reshape(-1, 90), device=device))
    prefixes = np.asarray(prefixes, dtype=np.int64)
    mirror(prefixes, flip)
    tensors.append(torch.as_tensor(prefixes, device=device))
    for feature in (history, state):
        tensors.append(
            torch.as_tensor(np.asarray(feature, dtype=np.float32), device=device)
        )
    width = max(1, max(map(len, moves)))
    ids = np.zeros((len(data), width), np.int64)
    visits = np.zeros((size, width), np.float32)
    mask = np.zeros((size, width), bool)
    tactics_array = np.full((size, width), np.nan, np.float32)
    for i, (m, c, t) in enumerate(zip(moves[:size], counts[:size], tactics[:size])):
        if m and (captures[i] is None or len(captures[i]) != len(m)):
            raise ValueError("吃子风险标签和合法候选未对齐")
        ids[i, : len(m)] = m
        visits[i, : len(m)] = c
        mask[i, : len(m)] = True
        tactics_array[i, : len(m)] = t
    mirror(ids, flip)
    logits, v, end_logits, wdl_logits, action_logits, rank, risk, occupied = model(
        *tensors, torch.as_tensor(ids, device=device), return_capture=True
    )
    visits /= np.maximum(visits.sum(axis=1, keepdims=True), 1)
    legal = torch.as_tensor(mask, device=device)
    masked = logits[:size].masked_fill(~legal, -1e9)
    ce = masked_mean(
        -(torch.as_tensor(visits, device=device) * masked.log_softmax(1)).sum(1),
        legal.any(1),
    )
    tags = torch.as_tensor(tactics_array, device=device)
    mate = binary_loss(action_logits[:size, :, 0], tags == 1, legal)
    danger = binary_loss(
        action_logits[:size, :, 1], tags == -1, legal & tags.isfinite()
    )
    capture = capture_loss(
        risk[:size],
        capture_targets(captures[:size], flip, width, device),
        occupied[:size],
        legal,
    )
    targets = torch.tensor(z, dtype=torch.float32, device=device)
    end_classes = torch.tensor(terminal, dtype=torch.long, device=device)
    terminal_loss = F.cross_entropy(end_logits, end_classes)
    value = F.mse_loss(v, targets)
    # Fractional search estimates teach expected value, not fabricated draw probabilities.
    decisive = torch.tensor(known, device=device, dtype=torch.bool)
    outcomes = (1 - targets).round().long()
    wdl = masked_mean(F.cross_entropy(wdl_logits, outcomes, reduction="none"), decisive)
    gap = ranking = worst = v.sum() * 0
    if n:
        gap, ranking, worst = group_losses(
            v[size:],
            targets[size:],
            rank[size:],
            [len(g) for g in groups],
            [p[2] for p in pairs],
        )
    terms = {
        "policy": ce,
        "value": value,
        "branchGap": gap,
        "ranking": ranking,
        "worstReply": worst,
        "terminal": terminal_loss,
        "mate": mate,
        "danger": danger,
        "wdl": wdl,
        "capture": capture,
    }
    loss = sum(terms[k] if w == 1.0 else w * terms[k] for k, w in LOSS_WEIGHTS.items())
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return torch.stack([loss, *(terms[k] for k in LOSS_WEIGHTS)]).detach().tolist()


def run(options):
    out = options.out.resolve()
    checkpoint = out / "checkpoint.pt"
    if options.resume and not checkpoint.exists():
        raise SystemExit("没有可续训检查点")
    if not options.resume and any(p.name != ".training.lock" for p in out.iterdir()):
        raise SystemExit("从零训练需要新目录")
    torch.set_num_threads(2)
    torch.manual_seed(options.seed)
    random.seed(options.seed)
    device = torch.device(options.device)
    saved = (
        torch.load(checkpoint, map_location="cpu", weights_only=True)
        if options.resume
        else None
    )
    if saved and saved.get("architecture") != ARCHITECTURE:
        raise SystemExit("只能恢复此完整版自博弈检查点")
    model = BranchTransformer(**(saved["config"] if saved else {})).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr)
    replay = []
    pool = []
    focus = []
    history = []
    elapsed = 0
    if saved:
        if saved["seed"] != options.seed:
            raise SystemExit("续训种子不同")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        replay, pool, history, elapsed = (
            saved[k] for k in ("replay", "pairs", "history", "elapsed")
        )
        random.setstate(saved["rng"])
        focus = saved.get("focus", [])
    dash = Progress(out, history, options, elapsed)
    dash.state["architecture"] = ARCHITECTURE
    dash.state.update(
        params=sum(p.numel() for p in model.parameters()),
        device=str(device),
        window=WINDOW,
    )
    page = options.live_board
    if page is None and out == HERE / "selfplay":
        page = HERE / "latest/board.html"
    if page:
        page = page.resolve()
        dash.state["board"] = os.path.relpath(page, out)

    def save_weights():
        weights = {
            "config": model.config,
            "model": model.state_dict(),
            "round": len(history),
            "seed": options.seed,
            "architecture": ARCHITECTURE,
        }

        def stage(tmp):
            torch.save(weights, tmp)
            if page:
                subprocess.run(
                    [
                        sys.executable,
                        str(HERE / "export.py"),
                        "--weights",
                        str(tmp),
                        "--output",
                        str(page),
                    ],
                    check=True,
                )

        atomic(out / "weights.pt", stage)
        if len(history) in (1, options.rounds) or len(history) % 6 == 0:
            archive = out / "snapshots"
            archive.mkdir(exist_ok=True)
            archive_file = archive / f"round-{len(history):04d}.pt"
            if not archive_file.exists():
                atomic(
                    archive_file,
                    lambda p: p.write_bytes((out / "weights.pt").read_bytes()),
                )
        buf = io.StringIO()
        w = csv.DictWriter(
            buf,
            fieldnames=list(dict.fromkeys(k for row in history for k in row)),
            lineterminator="\n",
        )
        w.writeheader()
        w.writerows(history)
        atomic(out / "loss.csv", lambda p: p.write_text(buf.getvalue()))

    def reached_target():
        if options.rounds is not None:
            return len(history) >= options.rounds
        return time.monotonic() - dash.start >= options.minutes * 60

    if saved:
        save_weights()
        if reached_target():
            dash.update(
                phase="已完成",
                round=len(history),
                completed=history[-1]["games"],
                step=history[-1]["updates"],
                batches=0,
            )
            return
    print(
        "训练设备",
        device,
        "参数",
        sum(p.numel() for p in model.parameters()),
        flush=True,
    )
    keys = LOSSES
    try:
        while not reached_target():
            num = len(history) + 1
            start = time.monotonic()
            dash.update(
                phase="自博弈",
                round=num,
                completed=0,
                positions=0,
                pairs=0,
                batches=0,
                step=0,
                live=None,
                error="",
            )
            rows, pairs, priority, games = collect(model, options, num, dash, device)
            replay = (replay + rows)[-options.replay :]
            pool = (pool + pairs)[-options.pair_replay :]
            focus = (focus + priority)[-20000:]
            dash.update(phase="参数更新")
            model.train()
            hard_pairs = [p for p in pool if p[2] or p[3]]
            sums = np.zeros(len(keys))
            for step in range(1, options.updates + 1):
                sums += update(
                    model,
                    optimizer,
                    replay,
                    pool,
                    hard_pairs,
                    focus,
                    options.batch_size,
                    device,
                )
                if step % 8 == 0 or step == options.updates:
                    means = dict(zip(keys, (sums / step).tolist()))
                    dash.update(step=step, live=means)
            outcomes = [g["ending"]["winner"] for g in games]
            h = {
                "round": num,
                "games": len(games),
                "updates": options.updates,
                "plies": sum(g["plies"] for g in games),
                "samples": len(rows),
                "pairs": len(pairs),
                "prioritySamples": len(priority),
                "criticalPairs": sum(p[2] for p in pairs),
                "mistakes": sum(g["mistakes"] for g in games),
                "branchPolicyGames": sum(bool(g["directSide"]) for g in games),
                "historySize": HISTORY,
                "multiGroups": sum(g["multiGroups"] for g in games),
                "visits": sum(g["visits"] for g in games),
                "branchVisits": sum(g["branchVisits"] for g in games),
                "depthCounts": [
                    sum(g["depthCounts"][i] for g in games) for i in range(WINDOW)
                ],
                "red": outcomes.count(1),
                "black": outcomes.count(-1),
                "draw": outcomes.count(0),
                **means,
                "seconds": round(time.monotonic() - start, 1),
            }
            archive = out / "games"
            archive.mkdir(exist_ok=True)
            raw = json.dumps(
                {
                    "round": num,
                    "games": [
                        {"played": g["played"], "ending": g["ending"]} for g in games
                    ],
                },
                ensure_ascii=False,
            )
            atomic(
                archive / f"round-{num:04d}.json",
                lambda p, content=raw: p.write_text(content),
            )
            history.append(h)
            record = {
                "architecture": ARCHITECTURE,
                "config": model.config,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "replay": replay,
                "pairs": pool,
                "focus": focus,
                "history": history,
                "elapsed": time.monotonic() - dash.start,
                "seed": options.seed,
                "rng": random.getstate(),
            }
            atomic(checkpoint, lambda p, current=record: torch.save(current, p))
            save_weights()
            print(json.dumps(h, ensure_ascii=False), flush=True)
        dash.update(phase="已完成", round=len(history))
    except BaseException as err:
        dash.update(phase="已中断", error=str(err) or type(err).__name__)
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "selfplay")
    target = p.add_mutually_exclusive_group()
    target.add_argument(
        "--minutes", type=float, default=60, help="累计训练分钟数，默认 60"
    )
    target.add_argument(
        "--rounds", type=int, help="达到指定累计轮数后停止，含已完成的轮次"
    )
    p.add_argument("--games", type=int, default=48)
    p.add_argument("--simulations", type=int, default=160)
    p.add_argument("--branch-simulations", type=int, default=64)
    p.add_argument("--branch-every", type=int, default=16)
    p.add_argument("--updates", type=int, default=600)
    p.add_argument("--batch-size", type=int, default=96)
    p.add_argument("--replay", type=int, default=90000)
    p.add_argument("--pair-replay", type=int, default=12000)
    p.add_argument("--seed", type=int, default=12149011)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--live-board",
        type=Path,
        help="完整轮次发布到此离线棋盘，默认主实验使用 latest/board.html",
    )
    a = p.parse_args()
    if (
        min(
            a.rounds if a.rounds is not None else a.minutes,
            a.games,
            a.simulations,
            a.branch_simulations,
            a.branch_every,
            a.updates,
            a.batch_size,
            a.replay,
            a.pair_replay,
            a.lr,
        )
        <= 0
    ):
        p.error("训练参数须大于零")
    if a.batch_size < 12:
        p.error("批次大小至少 12，确保含候选对和优先样本")
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    a.out.mkdir(parents=True, exist_ok=True)
    with (a.out / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(a)
