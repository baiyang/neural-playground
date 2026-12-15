"""为离线的网络回放重新采样。用法见根目录 README。"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


def observe(modules):
    """记录同一次前向计算经过的层，按注册顺序取值。"""
    outputs = {}

    def save(module, inputs, output):
        outputs[module] = output[0].detach()

    for layer in modules:
        layer.register_forward_hook(save)
    return outputs


def heatmaps(samples):
    # 每层的所有样例共用一个色阶。只压缩热图，原始计算不受影响。
    for k, images in enumerate(zip(*(s["maps"] for s in samples), strict=True)):
        stack = torch.stack(images)
        low, high = stack.amin(), stack.amax()
        scaled = ((stack - low) / (high - low).clamp_min(1e-9) * 255).round().byte()
        for sample, image in zip(samples, scaled):
            h, w = image.shape
            sample["maps"][k] = [w, h, image.numpy().tobytes().hex()]


def gomoku():
    from models.board import legal_logits, states_of
    from training.selfplay.model import SelfPlayCNN
    from training.selfplay.line_policy import line_geometry

    state = torch.load(folder / "weights/immediate-260.pt", map_location="cpu", weights_only=True)
    model = SelfPlayCNN.from_weights(state).eval()
    layers = observe(m for m in model.features.modules() if isinstance(m, nn.ReLU))
    raw = observe([model.policy])
    windows, slots = line_geometry(16, "cpu")
    samples = []
    for black, white in [
        ([0, 40, 170, 219], [1, 2, 3, 4]),
        ([1, 2, 3, 4], [0, 40, 170, 219]),
        ([119, 136, 153], [135, 120, 102]),
    ]:
        board = np.zeros((1, 256), dtype=np.int8)
        board[0, black], board[0, white] = 1, -1
        x = torch.from_numpy(states_of(board, np.array([white[-1]]), 1, 16)).float()
        scores = legal_logits(model(x), x)[0]
        maps = [layer.mean(0) for layer in layers.values()]
        prob = scores.softmax(0)
        context = raw[model.policy].flatten()
        bound = model.line.context_bound
        adjustment = bound * (context / bound).tanh()
        # 找出每个入选落点实际用到的五格线段，核对两路相加的分数。
        cells = (x[0, 0] + 2 * x[0, 1]).flatten().long()
        ids = (cells[windows] * model.line.powers).sum(1)
        line_scores = model.line.pattern_scores()[ids].flatten()
        moves = []
        for i in scores.topk(3).indices.tolist():
            valid = slots[i][slots[i] < len(line_scores)]
            winner = valid[line_scores[valid].argmax()]
            line = line_scores[winner]
            torch.testing.assert_close(line + adjustment[i], scores[i])
            moves.append(dict(
                cell=i, line=windows[winner // 5].tolist(), count=len(valid),
                local=line.item(), raw=context[i].item(), delta=adjustment[i].item(),
                total=scores[i].item(), p=prob[i].item(),
                means=[layer.flatten()[i].item() for layer in maps],
            ))
        samples.append(dict(black=black, white=white, moves=moves, maps=maps))
    heatmaps(samples)
    return samples


def dino():
    from stable_baselines3 import PPO
    from game import ChromeSession, DinoEnv

    model = PPO.load(folder / "weights/visual-ppo.zip", device="cpu")
    cnn = model.policy.features_extractor
    layers = observe(m for m in cnn.cnn if isinstance(m, nn.ReLU))
    dense = observe([cnn.linear])
    session = ChromeSession()
    samples = []
    try:
        env = DinoEnv(session, skip_runway=False)
        obs, _ = env.reset(seed=10000)
        for step in range(1, 129):
            x = torch.as_tensor(obs[None])
            dist = model.policy.get_distribution(x).distribution
            action = dist.probs.argmax().item()
            if step >= 126:
                frames = torch.nn.functional.avg_pool2d(x[0].float(), 4)
                maps = [a.mean(0) for a in layers.values()]
                value = model.policy.predict_values(x).item()
                samples.append(dict(step=step, p=dist.probs[0].tolist(), value=value,
                                    frames=[f.round().byte().numpy().tobytes().hex() for f in frames],
                                    maps=maps + [dense[cnn.linear].reshape(16, 16)]))
            obs, _, done, _, _ = env.step(action)
            if done:
                raise RuntimeError("本机 Chrome 在样例步数前已结束，请核对浏览器版本")
        heatmaps(samples)
        return dict(chrome=session.browser.version, samples=samples)
    finally:
        session.close()


def xiangqi():
    from evaluate import evaluate, load

    weights = folder / "latest/weights.pt"
    model, _ = load(weights, "cpu")
    # 让离线对弈逻辑选择分支，再逐个重放前缀，取每一层的中间结果。
    report = evaluate(weights, None, "one", 2, 1, 53037, ["b2e2"], "cpu", depth=3, replies=2)
    branches = report["examples"][0]["branches"]
    paths = [line for b in branches for line in b["lines"]]
    prefixes = {tuple(line["path"][:i]): None for line in paths for i in range(4)}
    node = """
    const X = require('./rules'), B = require('./branch');
    const move = (s, m) => X.legal(s).find(a => X.iccs(a) === m);
    const start = X.initial(), root = X.play(start, move(start, 'b2e2'));
    const inputs = JSON.parse(process.argv[1]).map(path => {
      let s = root;
      const played = [], names = [];
      for (const code of path) {
        const m = move(s, code);
        names.push(X.notation(s, m));
        played.push(m);
        s = X.play(s, m);
      }
      const moves = X.legal(s);
      return {names, moves: moves.map(m => X.notation(s, m)),
              input: B.input(root, s, played, moves)};
    });
    console.log(JSON.stringify(inputs));
    """
    data = subprocess.check_output(
        ["node", "-e", node, json.dumps(list(prefixes))], cwd=folder, text=True
    )
    layers = observe(model.encoder.layers)
    heads = observe([model.policy, model.combine_policy, model.capture.policy])
    for path, entry in zip(prefixes, json.loads(data), strict=True):
        root, board, prefix, legal, history, state = entry["input"]
        # 终点只读估值。与对弈程序一样，给没有走法输入的张量留一个占位。
        args = [torch.tensor([a]) for a in (root, board, prefix, history, state, legal if len(path) < 3 else [0])]
        logits, value, terminal, wdl, aux, rank = model(*args)
        top = []
        if len(path) < 3:
            for i in logits[0].topk(2).indices.tolist():
                top.append(dict(name=entry["moves"][i], score=logits[0, i].item(),
                                policy=heads[model.policy][i].item(), risks=aux[0, i].tolist(),
                                combined=heads[model.combine_policy][i].item(),
                                capture=heads[model.capture.policy][i].item()))
        # 固定为黑方视角。只画 90 个棋盘 token，汇总行和着法行不属于棋盘。
        maps = [x[1:91].square().mean(1).sqrt().reshape(10, 9) for x in layers.values()]
        prefixes[path] = dict(names=entry["names"], board=board, count=len(legal),
                              top=top, maps=maps, value=value.item(), rank=rank.item(),
                              wdl=wdl.softmax(-1)[0].tolist(), terminal=terminal.softmax(-1)[0].tolist())
    heatmaps(list(prefixes.values()))
    for line in paths:
        assert abs(prefixes[tuple(line["path"])]["value"] - line["score"]) < 1e-5
    return dict(blend=model.blend.sigmoid().item(), paths=[line["path"] for line in paths],
                states={"/".join(k): v for k, v in prefixes.items()})


if __name__ == "__main__":
    games = {"gomoku": gomoku, "dino-ai": dino, "xiangqi-branches-full": xiangqi}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=games)
    game = parser.parse_args().game
    folder = Path(__file__).resolve().parents[1] / game
    sys.path.insert(0, str(folder))
    torch.set_num_threads(1)
    with torch.no_grad():
        data = games[game]()
    output = folder / "docs/trace.js"
    # 棋盘和热图等单层数组各占一行，方便对照两次采样的差异。
    payload = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)
    payload = re.sub(r"\[[^\[\]{}]+\]", lambda m: json.dumps(
        json.loads(m[0]), ensure_ascii=False
    ), payload)
    output.write_text(
        "// 由 docs/capture.py 从仓库权重采样。\nconst trace = " + payload + ";\n",
        encoding="utf-8",
    )
    print(output)
