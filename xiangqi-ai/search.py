"""Batch one MCTS leaf per active game, with values from the side to move."""
from math import sqrt

import numpy as np

from board import UNFINISHED
from model import inference


class Node:
    __slots__ = ("state", "moves", "result", "ids", "prior", "counts", "totals", "children")

    def __init__(self, state):
        self.state = state
        self.moves, self.result = state.legal()
        self.ids = state.actions(self.moves)
        self.prior = None
        if self.result == UNFINISHED:
            self.counts = np.zeros(len(self.moves), dtype=np.int32)
            self.totals = np.zeros(len(self.moves), dtype=np.float32)
            self.children = [None] * len(self.moves)

    def descend(self):
        path = []
        node = self
        while node.prior is not None:
            q = node.totals / np.maximum(node.counts, 1)
            u = 1.6 * sqrt(max(1, node.counts.sum())) * node.prior / (1 + node.counts)
            edge = int(np.argmax(q + u))
            path.append((node, edge))
            if node.children[edge] is None:
                node.children[edge] = Node(node.state.child(node.moves[edge]))
            node = node.children[edge]
        return node, path


def search(model, roots, simulations, rng=None):
    priors, _ = inference(model, [node.state for node in roots], [node.ids for node in roots])
    for root, prior in zip(roots, priors, strict=True):
        if rng is not None:
            prior = (.75 * prior + .25 * rng.dirichlet(np.full(len(prior), .3))).astype(np.float32)
        root.prior = prior

    for _ in range(simulations):
        pending = []
        for node, path in (root.descend() for root in roots):
            if node.result == UNFINISHED:
                pending.append((node, path))
            else:
                backup(path, node.result)
        if pending:
            nodes, paths = zip(*pending, strict=True)
            priors, values = inference(model, [node.state for node in nodes], [node.ids for node in nodes])
            for node, path, prior, value in zip(nodes, paths, priors, values, strict=True):
                node.prior = prior
                backup(path, value)


def backup(path, value):
    for node, edge in reversed(path):
        value = -value
        node.counts[edge] += 1
        node.totals[edge] += value
