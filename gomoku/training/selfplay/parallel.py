"""并行执行同一权重下的独立自博弈批次。"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from queue import Empty

import numpy as np
import torch

from training.selfplay.model import SelfPlayCNN
from training.selfplay.train import play_round


def init_worker(queue):
    global updates, network
    updates = queue
    network = None
    torch.set_num_threads(1)


class ChunkProgress:
    def __init__(self, worker, config, round_number, games):
        self.worker = worker
        self.games = games
        self.data = dict(config=config, round=round_number, live=None)

    def update(self, **changes):
        self.data.update(changes)
        ply = changes["ply"]
        done = changes["completed"]
        if ply == 1 or ply % 4 == 0 or done == self.games:
            trace = changes["live"] if self.worker == 0 else None
            updates.put((self.data["round"], self.worker, ply, done, trace))

    def log(self, _message):
        pass


def play_chunk(worker, source, config, round_number, count, seed):
    global network
    weights = torch.load(source, map_location="cpu", weights_only=True)
    if network is None:
        network = SelfPlayCNN.from_weights(weights).to(config["device"]).eval()
    else:
        network.load_policy_weights(weights)
    progress = ChunkProgress(worker, config, round_number, count)
    search_records = []
    samples, games, example = play_round(network, count, config["simulations"],
                                         np.random.default_rng(seed), progress,
                                         search_records=search_records)
    return samples, games, example, search_records


def merge_chunks(chunks):
    """按全轮手数和原始盘序拼接，保留现有棋谱与训练样本的对应关系。"""
    games = [game for chunk in chunks for game in chunk[1]]
    lengths = [np.asarray([len(game["moves"]) for game in chunk[1]]) for chunk in chunks]
    pointers = [0] * len(chunks)
    samples = [[], [], []]
    search = []
    for ply in range(max(map(np.max, lengths))):
        records = []
        for i, (data, _games, _trace, proof) in enumerate(chunks):
            n = int((lengths[i] > ply).sum())
            if n == 0:
                continue
            take = slice(pointers[i], pointers[i] + n)
            for j, values in enumerate(data):
                samples[j].append(values[take])
            pointers[i] += n
            if proof:
                records.append(proof[ply])
        if records:
            search.append(tuple(np.concatenate(values) for values in zip(*records, strict=True)))
    return tuple(np.concatenate(x) for x in samples), games, chunks[0][2], search


class ParallelSelfPlay:
    def __init__(self, count):
        ctx = multiprocessing.get_context("spawn")
        self.queue = ctx.Queue()
        self.executor = ProcessPoolExecutor(count, mp_context=ctx, initializer=init_worker,
                                            initargs=(self.queue,))
        self.count = count

    def play(self, source, rng, progress):
        config = progress.data["config"]
        round_number = progress.data["round"]
        counts = [config["games"] // self.count + (i < config["games"] % self.count)
                  for i in range(self.count)]
        seeds = rng.integers(0, 2**63 - 1, size=self.count)
        futures = [self.executor.submit(play_chunk, i, source, config, round_number, n, int(seeds[i]))
                   for i, n in enumerate(counts)]
        completed = [0] * self.count
        ply_now = 0
        last_logged = 0
        live = None
        while not all(f.done() for f in futures):
            if any(f.done() and f.exception() is not None for f in futures):
                for f in futures:
                    if f.done():
                        f.result()
            try:
                reported_round, worker, ply, done, trace = self.queue.get(timeout=1)
            except Empty:
                continue
            if reported_round != round_number:
                continue
            completed[worker] = done
            ply_now = max(ply_now, ply)
            if worker == 0:
                live = trace
            total = sum(completed)
            progress.update(phase="自博弈", ply=ply_now, completed=total, live=live)
            if ply_now >= last_logged + 16 or total == config["games"]:
                progress.log(f"第 {round_number} 轮 · 最深第 {ply_now} 手 · {self.count} 个进程 · 完赛 {total}/{config['games']}")
                last_logged = ply_now
        merged = merge_chunks([f.result() for f in futures])
        progress.update(phase="自博弈", completed=config["games"], live=merged[2])
        return merged

    def close(self):
        self.executor.shutdown()
        self.queue.close()
