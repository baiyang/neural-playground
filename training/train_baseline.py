"""Train three small PyTorch Gomoku policies on the same synthetic puzzles."""

import argparse
from pathlib import Path
from dataclasses import dataclass
import random
from time import perf_counter

import torch
from models.board import BOARD_SIZE, BOARD_CELLS, five_cell_windows, encode
from models.networks import MLP, CNN, ResNet
from inference.policy import legal_logits, predict_moves
from torch.nn import functional as F


BATCH_SIZE = 64
LEARNING_RATE = 0.003


@dataclass(frozen=True)
class Position:
    ours: frozenset[int]
    theirs: frozenset[int]
    last_move: int
    target: int
    attack: bool  # True: win this turn. False: block the opponent's only win.


def immediate_wins(stones, occupied, windows):
    """Return the winning moves, or None when this side has already won."""
    wins = set()
    for window in windows:
        missing = window - stones
        if not missing:
            return None
        if len(missing) == 1 and missing.isdisjoint(occupied):
            wins.update(missing)
    return wins


def make_positions(count, rng, seen):
    """Generate balanced, nonterminal puzzles and exclude exact duplicate boards."""
    patterns = list(five_cell_windows())
    windows = [frozenset(pattern) for pattern in patterns]
    positions = []
    while len(positions) < count:
        attack = len(positions) % 2 == 0
        pattern = rng.choice(patterns)
        target = rng.choice(pattern)
        line_stones = set(pattern) - {target}
        ours = line_stones if attack else set()
        theirs = set() if attack else line_stones

        # Equal stone counts mean black is to move. One extra opposing stone
        # means white is to move. In both cases the opponent moved last.
        our_count = rng.randint(4, 7)
        their_count = our_count + rng.randrange(2)
        extra_ours = our_count - len(ours)
        extra_theirs = their_count - len(theirs)
        free = [cell for cell in range(BOARD_CELLS) if cell not in pattern]
        extras = rng.sample(free, extra_ours + extra_theirs)
        ours.update(extras[:extra_ours])
        theirs.update(extras[extra_ours:])

        occupied = ours | theirs
        our_wins = immediate_wins(ours, occupied, windows)
        their_wins = immediate_wins(theirs, occupied, windows)
        expected = ({target}, set()) if attack else (set(), {target})
        if (our_wins, their_wins) != expected:
            continue

        key = (frozenset(ours), frozenset(theirs))
        if key in seen:
            continue
        seen.add(key)
        last_move = rng.choice(sorted(theirs))
        positions.append(Position(*key, last_move, target, attack))
    return positions


def as_tensors(positions):
    boards = torch.stack([
        encode(position.ours, position.theirs, position.last_move)
        for position in positions
    ])
    targets = torch.tensor([position.target for position in positions], dtype=torch.long)
    return boards, targets


@torch.no_grad()
def trace_shapes(model, boards):
    def report(name):
        def show_layer(module, inputs, output):
            print(f"    {name:<16} {list(inputs[0].shape)} -> {list(output.shape)}")
        return show_layer

    print(f"  {type(model).__name__} input {list(boards.shape)}")
    hooks = [
        layer.register_forward_hook(report(name))
        for name, layer in model.named_modules()
        if name
    ]
    try:
        model(boards)
    finally:
        for hook in hooks:
            hook.remove()


def train(model, boards, targets, epochs, batch_seed):
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    shuffle = torch.Generator().manual_seed(batch_seed)
    started = perf_counter()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for indices in torch.randperm(len(boards), generator=shuffle).split(BATCH_SIZE):
            batch = boards[indices]
            scores = legal_logits(model(batch), batch)
            loss = F.cross_entropy(scores, targets[indices])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
        if epoch in (1, epochs):
            print(f"  {type(model).__name__:6} epoch {epoch:2}/{epochs} "
                  f"train loss {total_loss / len(boards):.4f}")
    return perf_counter() - started


def coordinate(index):
    row, col = divmod(int(index), BOARD_SIZE)
    return f"({row + 1}, {col + 1})"


def show_position(position, moves):
    print(f"\n{'Win now' if position.attack else 'Block now'} | "
          f"last move {coordinate(position.last_move)} | "
          f"target {coordinate(position.target)}")
    print("    " + " ".join(str(col + 1) for col in range(BOARD_SIZE)))
    for row in range(BOARD_SIZE):
        marks = []
        for col in range(BOARD_SIZE):
            cell = row * BOARD_SIZE + col
            mark = "."
            if cell in position.ours:
                mark = "X"
            elif cell in position.theirs:
                mark = "O"
            marks.append(mark)
        print(f"{row + 1:>2}  " + " ".join(marks))
    print("  " + ", ".join(f"{name} {coordinate(move)}" for name, move in moves.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-size", type=int, default=1536)
    parser.add_argument("--test-size", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=Path, default=Path("runs/baseline"),
                        help="directory for newly trained MLP, CNN and ResNet weights")
    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    if min(args.train_size, args.test_size) < 2 or args.epochs < 1:
        parser.error("train-size and test-size must be at least 2, and epochs at least 1")
    torch.set_num_threads(2)

    rng = random.Random(args.seed)
    seen = set()
    train_positions = make_positions(args.train_size, rng, seen)
    test_positions = make_positions(args.test_size, rng, seen)
    train_boards, train_targets = as_tensors(train_positions)
    test_boards, test_targets = as_tensors(test_positions)
    attack = torch.tensor([position.attack for position in test_positions])
    print(f"{BOARD_SIZE}x{BOARD_SIZE}, freestyle | train {len(train_positions)} | "
          f"test {len(test_positions)} | seed {args.seed} | CPU")

    models = []
    for model_class in (MLP, CNN, ResNet):
        torch.manual_seed(args.seed)
        models.append(model_class())
    print("\nShapes on one shared batch of size 2")
    for model in models:
        trace_shapes(model, train_boards[:2])

    print("\nTraining")
    results = {}
    for model in models:
        elapsed = train(model, train_boards, train_targets, args.epochs, args.seed)
        torch.save(model.state_dict(), args.save_dir / (type(model).__name__.lower() + ".pt"))
        moves = predict_moves(model, test_boards)
        params = sum(parameter.numel() for parameter in model.parameters())
        results[type(model).__name__] = moves, params, elapsed

    random_accuracy = sum(
        1 / (BOARD_CELLS - len(position.ours) - len(position.theirs))
        for position in test_positions
    ) / len(test_positions)
    print(f"\nHeld-out top-1 | uniform legal baseline {random_accuracy:.1%}")
    print(f"{'Model':<8}{'Params':>10}{'All':>9}{'Win':>9}{'Block':>9}{'Train s':>10}")
    for name, (moves, params, elapsed) in results.items():
        hit = (moves == test_targets).float()
        print(f"{name:<8}{params:>10,}{hit.mean():>9.1%}{hit[attack].mean():>9.1%}"
              f"{hit[~attack].mean():>9.1%}{elapsed:>10.2f}")

    print("\nHeld-out examples (X to move, O opponent, coordinates are 1-based)")
    for index in (0, 1):
        show_position(
            test_positions[index],
            {name: moves[index] for name, (moves, _, _) in results.items()},
        )


if __name__ == "__main__":
    main()
