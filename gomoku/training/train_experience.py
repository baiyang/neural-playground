"""Continue training the 8x8 CNN; compare more puzzles with full-game experience.

Run from the gomoku directory: python -m training.train_experience --work runs/experience
The external teacher is used only to prepare training and evaluation labels.
"""
import argparse
import hashlib
import io
from itertools import groupby
import json
from pathlib import Path
import pickle
import random
import urllib.request

import numpy as np
import torch
from torch.nn import functional as F
from training import train_baseline as gm

ROOT = Path(__file__).resolve().parents[1]
REV = "0b4917ccd84ea2771706701015eb26182c1159f4"
URL = f"https://raw.githubusercontent.com/junxiaosong/AlphaZero_Gomoku/{REV}/best_policy_8_8_5.model"
SHA = "c089392ec7aa62d34c4cc9c710603d84263388d35901e5cac81ebb3eb3fa996d"
WINDOWS = np.array(list(gm.five_cell_windows()))
STAGES = ((0, 7), (8, 15), (16, 64))


class ArrayReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
                   ("numpy", "dtype"): np.dtype, ("numpy", "ndarray"): np.ndarray}
        return allowed[(module, name)]


class Teacher:
    """Batched port of the author's NumPy inference, plus one-ply value lookahead."""
    def __init__(self, directory, device):
        file = directory / "best_policy_8_8_5.model"
        raw = file.read_bytes() if file.exists() else urllib.request.urlopen(URL, timeout=40).read()
        if hashlib.sha256(raw).hexdigest() != SHA:
            raise ValueError("Teacher weight hash mismatch")
        if not file.exists():
            file.write_bytes(raw)
        arrays = ArrayReader(io.BytesIO(raw), encoding="latin1").load()
        self.params = [torch.tensor(a, device=device).float() for a in arrays]
        for index in (0, 2, 4, 6, 10):
            self.params[index] = self.params[index].flip((-2, -1))
        self.device = device
        self.windows = torch.as_tensor(WINDOWS, device=device)

    def forward(self, x):
        p = self.params
        h = x.flip((-2,))  # upstream board.current_state reverses its row axis
        for i in (0, 2, 4):
            h = F.relu(F.conv2d(h, p[i], p[i + 1], padding=1))
        pol = F.relu(F.conv2d(h, p[6], p[7])).flatten(1) @ p[8] + p[9]
        v = F.relu(F.conv2d(h, p[10], p[11])).flatten(1)
        v = F.relu(v @ p[12] + p[13]) @ p[14] + p[15]
        return pol, v.flatten().tanh()

    @torch.inference_mode()
    def distribution(self, states, ply):
        x = torch.from_numpy(states).to(self.device, torch.float32)
        black = torch.full_like(x[:, :1], float(ply % 2 == 0))
        p, _ = self.forward(torch.cat((x, black), dim=1))
        p = gm.legal_logits(p, x)
        k = min(5, 64 - ply)
        scores, choices = p.topk(k, dim=1)
        # Evaluate successors from the next player's perspective.
        child = x[:, [1, 0, 2]].repeat_interleave(k, dim=0).flatten(2)
        ids = torch.arange(len(child), device=self.device)
        moves = choices.flatten()
        child[:, 2] = 0
        child[ids, 1, moves] = 1
        child[ids, 2, moves] = 1
        wins = child[:, 1, self.windows].bool().all(-1).any(-1)
        child = child.reshape(-1, 3, 8, 8)
        side = torch.full_like(child[:, :1], float(ply % 2 == 1))
        _, child_v = self.forward(torch.cat((child, side), dim=1))
        value = (-child_v).reshape_as(scores) if ply < 63 else torch.zeros_like(scores)
        ranked = scores + 2.5 * value
        ranked = torch.where(wins.reshape_as(scores), scores + 100, ranked)
        result = torch.full_like(p, -torch.inf).scatter_(1, choices, ranked)
        return result.softmax(-1).cpu().numpy()


def states_of(boards, last, side, board_size=8):
    x = np.zeros((len(boards), 3, board_size**2), dtype=np.uint8)
    x[:, 0] = boards == side
    x[:, 1] = boards == -side
    valid = last >= 0
    x[np.nonzero(valid)[0], 2, last[valid]] = 1
    return x.reshape(-1, 3, board_size, board_size)


def finished(boards, player, windows=WINDOWS):
    return (boards[:, windows] == player).all(axis=2).any(axis=1)


def games(teacher, total_games, seed):
    rng = np.random.default_rng(seed)
    xx, yy, lengths = [], [], []
    for start in range(0, total_games, 96):
        size = min(96, total_games - start)
        boards = np.zeros((size, 64), dtype=np.int8)
        last = np.full(size, -1)
        for ply in range(64):
            side = 1 if ply % 2 == 0 else -1
            states = states_of(boards, last, side)
            prob = teacher.distribution(states, ply)
            xx.append(states)
            yy.append(prob.argmax(axis=1))
            # Train on the teacher's best legal move; sample played moves for variety.
            epsilon = .18 if ply < 8 else .06
            prob = (1-epsilon)*prob + epsilon*(boards == 0)/(64-ply)
            cumul = prob.cumsum(axis=1)
            cumul[:, -1] = 1
            moves = (cumul <= rng.random(len(boards))[:, None]).sum(axis=1)
            assert (boards[np.arange(len(boards)), moves] == 0).all()
            boards[np.arange(len(boards)), moves] = side
            stop = finished(boards, side) | (ply == 63)
            lengths.extend([ply + 1] * int(stop.sum()))
            boards, last = boards[~stop], moves[~stop]
            if not len(boards):
                break
    assert len(lengths) == total_games
    return np.concatenate(xx), np.concatenate(yy), lengths


def symmetry(arr, code):
    arr = np.rot90(arr, code % 4, axes=(-2,-1))
    return np.flip(arr, -1) if code >= 4 else arr


def keys_for(x):
    # Canonical occupancy, ignoring last move: even identical boards from different
    # histories, rotations and reflections stay out of the independent test.
    variants = [np.packbits(symmetry(x[:, :2], i).reshape(len(x), -1), axis=1)
                for i in range(8)]
    return [min(row.tobytes() for row in group) for group in zip(*variants)]


def unique_data(x, y, seen):
    keep = []
    for i, key in enumerate(keys_for(x)):
        if key not in seen:
            seen.add(key)
            keep.append(i)
    return x[keep], y[keep]


def puzzles(positions):
    x, y = gm.as_tensors(positions)
    return x.numpy().astype("uint8"), y.numpy()


def fresh_puzzles(n, rng, seen):
    xs, ys = [], []
    while n:
        x, y = puzzles(gm.make_positions(min(n, 2048), rng, set()))
        x, y = unique_data(x, y, seen)
        xs.append(x)
        ys.append(y)
        n -= len(x)
    return np.concatenate(xs), np.concatenate(ys)


def load_student(device):
    m = gm.CNN().to(device)
    m.load_state_dict(torch.load(ROOT / "weights" / "gomoku-cnn.pt", weights_only=True, map_location=device))
    return m


def fit(x, y, device, name, directory):
    m = load_student(device)
    m.train()
    opt = torch.optim.Adam(m.parameters(), lr=.001)
    rng = np.random.default_rng(648)
    xt = torch.as_tensor(x, device=device)
    yt = torch.as_tensor(y, device=device)
    # Map original flattened indices to the transformed indices.
    perm = np.stack([np.argsort(symmetry(np.arange(64).reshape(8,8), i).flatten())
                     for i in range(8)])
    perm = torch.as_tensor(perm, device=device)
    for epoch in range(12):
        if epoch == 9:
            opt.param_groups[0]['lr'] = .00035
        for indices in np.array_split(rng.permutation(len(x)), (len(x)+127)//128):
            idx = torch.as_tensor(indices, device=device)
            code = int(rng.integers(8))
            b = xt[idx].float().rot90(code % 4, (-2,-1))
            if code >= 4:
                b = b.flip((-1,))
            out = gm.legal_logits(m(b), b)
            loss = F.cross_entropy(out, perm[code, yt[idx]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (0,5,11):
            print(name, "epoch", epoch+1, flush=True)
    torch.save({k:v.detach().cpu() for k,v in m.state_dict().items()}, directory / (name + ".pt"))
    return m.eval()


@torch.inference_mode()
def predict(model, x):
    device = next(model.parameters()).device
    x = torch.as_tensor(x, device=device, dtype=torch.float32)
    return torch.cat([gm.legal_logits(model(b), b).argmax(1)
                      for b in x.split(256)]).cpu().numpy()


def metrics(model, x, y, groups):
    hits = predict(model, x) == y
    return {k: [int(hits[mask].sum()), int(mask.sum())] for k,mask in groups.items()}


def opening_bank(exclusions, seed):
    rng = np.random.default_rng(seed)
    bank = []
    seen = set()
    for length in (3, 4, 5):
        kept = 0
        while kept < 32:
            moves = rng.choice(64, length, replace=False)
            b = np.zeros((1,64), dtype=np.int8)
            b[0,moves] = np.where(np.arange(length)%2 == 0, 1, -1)
            x = states_of(b, moves[-1:], (-1)**length)
            key = keys_for(x)[0]
            if key in exclusions or key in seen:
                continue
            seen.add(key)
            bank.append(moves.tolist())
            kept += 1
    return bank


def match(black, white, openings, board_size=8, *, select_moves=None):
    """All openings here have the same length. Batch only the still-live games."""
    size = len(openings)
    area = board_size**2
    windows = WINDOWS if board_size == 8 else np.array(list(gm.five_cell_windows(board_size)))
    boards = np.zeros((size, area), dtype=np.int8)
    last = np.full(size, -1)
    for ply, cells in enumerate(zip(*openings)):
        boards[np.arange(size), cells] = (-1)**ply
        last[:] = cells
    alive = np.arange(size)
    results = np.zeros(size,dtype=int)
    for ply in range(len(openings[0]), area):
        side = (-1)**ply
        model = black if side == 1 else white
        if select_moves is None:
            moves = predict(model, states_of(boards, last, side, board_size))
        else:
            moves = select_moves(model, side * boards, last)
        assert (boards[np.arange(len(alive)), moves] == 0).all()
        boards[np.arange(len(alive)), moves] = side
        stop = finished(boards, side, windows)
        results[alive[stop]] = side
        alive,boards,last = alive[~stop],boards[~stop],moves[~stop]
        if not len(alive):
            break
    return results


def arena(candidate, opponent, bank, board_size=8, *, select_moves=None):
    def games(black, white, openings):
        return match(black, white, openings, board_size, select_moves=select_moves)

    pairs = []
    # Keep scores in bank order while batching openings of equal length.
    for _, group in groupby(bank, key=len):
        openings = list(group)
        pairs.extend(zip(games(candidate, opponent, openings), -games(opponent, candidate, openings)))
    pairs = np.array(pairs)
    counts = lambda a: [int((a==v).sum()) for v in (1,0,-1)]
    score = .5 + .5 * pairs.mean(1)
    bootstrap = np.random.default_rng(98).choice(score,(10000,len(score))).mean(1)
    return dict(WDL=counts(pairs), black_WDL=counts(pairs[:,0]), white_WDL=counts(pairs[:,1]),
                results_by_opening_black_white=pairs.tolist(),
                score=float(score.mean()), paired_CI95=np.quantile(bootstrap,[.025,.975]).tolist(),
                empty_board_black_white=[int(games(candidate, opponent, [[]])[0]),
                                         int(-games(opponent, candidate, [[]])[0])])


def read_archived_data():
    def read_split(split, name):
        with np.load(ROOT / "data" / split / (name + ".npz"), allow_pickle=False) as data:
            return data["boards"], data["moves"]

    gx, gy = read_split("train", "teacher_games")
    cx, cy = read_split("train", "extra_tactics")
    px, py = read_split("train", "shared_tactics")
    mixed = np.concatenate((gx, px)), np.concatenate((gy, py))
    control = np.concatenate((cx, px)), np.concatenate((cy, py))
    with np.load(ROOT / "data/test/baseline_tactics.npz", allow_pickle=False) as data:
        puzzles_test = data["boards"], data["moves"], data["attack"]
    game_test = read_split("test", "teacher_games")
    bank = json.loads((ROOT / "data/test/openings.json").read_text())
    archived = json.loads((ROOT / "results/gomoku-experience-results.json").read_text())
    return mixed, control, puzzles_test, game_test, bank, archived["raw_game_states"], archived["game_length_range"], len(gx), len(px)



def generate_data(device):
    teacher = Teacher(ROOT / "weights" / "teacher", device)
    rng, old_seen = random.Random(42), set()
    old_train = gm.make_positions(1536,rng,old_seen)
    old_test = gm.make_positions(384,rng,old_seen)
    tx,ty = puzzles(old_test)
    atk = np.array([p.attack for p in old_test])
    original_keys = set(keys_for(puzzles(old_train)[0])) | set(keys_for(tx))
    seen = set(original_keys)
    gx,gy,lengths = games(teacher,768,713)
    game_raw = len(gx)
    gx,gy = unique_data(gx,gy,seen)
    # 3 parts full-game labels + 1 part fresh immediate tactics.
    train_rng = random.Random(153)
    px,py = fresh_puzzles(len(gx)//3,train_rng,seen)
    cx,cy = fresh_puzzles(len(gx),train_rng,seen)
    mixed = (np.concatenate((gx,px)),np.concatenate((gy,py)))
    control = (np.concatenate((cx,px)),np.concatenate((cy,py)))
    ex,ey,_ = games(teacher,128,879)
    ex,ey = unique_data(ex,ey,seen)
    bank = opening_bank(seen,991)
    return mixed, control, (tx, ty, atk), (ex, ey), bank, game_raw, [min(lengths), max(lengths)], len(gx), len(px)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path("runs/experience"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--regenerate", action="store_true", help="generate data again with the teacher")
    args = ap.parse_args()
    d = args.work
    d.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(648)
    device = torch.device(args.device)
    datasets = generate_data(device) if args.regenerate else read_archived_data()
    mixed, control, (tx, ty, atk), (ex, ey), bank, game_raw, length_range, game_count, puzzle_count = datasets
    models = {"old":load_student(device).eval()}
    models["tactics"] = fit(*control,device,"tactics",d)
    models["experience"] = fit(*mixed,device,"experience",d)
    ply = ex[:,:2].sum(axis=(1,2,3))
    stages = {f"{lo}-{hi}":(ply>=lo)&(ply<=hi) for lo,hi in STAGES}
    stages["all"] = np.ones(len(ex),bool)
    report = dict(teacher_revision=REV,teacher_sha256=SHA,device=str(device),torch=torch.__version__,
                  teacher_train_games=768,teacher_test_games=128,raw_game_states=game_raw,
                  distinct_game_states=game_count,tactical_replay=puzzle_count,states_per_training_arm=len(mixed[1]),
                  game_length_range=length_range,openings=bank)
    report["puzzles"] = {k:metrics(m,tx,ty,dict(attack=atk,block=~atk,all=np.ones(len(tx),bool)))
                         for k,m in models.items()}
    report["games"] = {k:metrics(m,ex,ey,stages) for k,m in models.items()}
    report["arena"] = {f"{a}_vs_{b}":arena(models[a],models[b],bank)
                       for a,b in (("experience","old"),("tactics","old"),("experience","tactics"))}
    (d/"results.json").write_text(json.dumps(report,indent=2))
    print(json.dumps({k:report[k] for k in ("puzzles","games","arena")},indent=2))


if __name__ == "__main__":
    main()
