# 五子棋自博弈实验

[网络结构](../../README.md#网络结构) · [一步成五和堵棋](../../README.md#规则怎么学) · [策略损失](../../README.md#loss-怎么算) · [安装和首次训练](../../README.md#运行)

先在[决策回放](../../docs/replay.html)里选「挡住白棋」，对比 F1 和 G1 的两项得分。下面的脚本会重建同一局面，检查你训练的模型能否找到 F1。

## 运行

先完成上面的首次训练。以下命令都在 `gomoku/` 目录、已激活虚拟环境的终端中执行。训练入口是 [train_immediate.py](train_immediate.py)。

### 用同一道题比较两份权重

轮到黑棋。黑棋在 A1、I3、K11、L14，白棋在 B1、C1、D1、E1，上一手是 E1。F1 是唯一能阻止白棋下一手成五的位置。下面直接读取网络的预测，不调用搜索。

```bash
python - <<'PY'
import numpy as np
import torch
from models.board import legal_logits, states_of
from training.selfplay.model import SelfPlayCNN

# 从 A1 开始按行编号，A1 是 0，F1 是 5。
board = np.zeros((1, 256), dtype=np.int8)
board[0, [0, 40, 170, 219]] = 1
board[0, 1:5] = -1
x = torch.from_numpy(states_of(board, np.array([4]), 1, 16)).float()

with torch.inference_mode():
    for path in ("runs/first/round-01.pt", "weights/immediate-260.pt"):
        weights = torch.load(path, map_location="cpu", weights_only=True)
        model = SelfPlayCNN.from_weights(weights).eval()
        p = legal_logits(model(x), x).softmax(1)[0]
        choice = "堵住" if p.argmax().item() == 5 else "漏堵"
        print(f"{path}  {choice}  p(F1) = {p[5]:.2%}  loss = {-p[5].log():.4f}")
PY
```

按入门命令在 CPU 上实测，短训练给 F1 的概率约为 0.41%，单题 loss 约为 5.4972。第 260 轮的概率约为 99.53%，单题 loss 约为 0.0047。两次训练的每轮盘数和搜索次数也不同。可以替换权重路径，在相同训练配置下比较自己保存的不同轮次。

### 在哪里找训练数据

以 `runs/first/` 的第一轮为例。换到第 260 轮时，把文件名中的 `01` 换成 `260`。

| 文件 | 内容 |
| --- | --- |
| `index.html` 和 `progress.js` | 浏览器查看进度、曲线和每轮第一盘棋。进度文件也记录已完成轮次和恢复配置。 |
| `config.json` 和 `training.log` | 训练参数和运行日志。 |
| `round-01.jsonl` | 每行一盘棋，包含按顺序记录的落子和胜方。 |
| `round-01.npz` | 落子前的棋盘 `boards`、目标分布 `pi`、终局结果 `z`、访问次数 `visits`、搜索证明 `proofs`。 |
| `round-01-metrics.json` | 本轮局面数、胜和负统计、平均手数、`policy_loss` 和轮内曲线。 |
| `round-01.pt` 和 `round-01-state.pt` | 模型权重，以及优化器和随机数生成器的状态。 |

[搜索](search.py)先用[胜负判定](proofs.py)过滤落点。若过滤后访问次数总和为 0，就改用保留落点的网络概率。若这些概率也全为 0，就在保留落点间均分。因此 `pi` 可能与直接归一化的 `visits` 不同。

### 续训与检查

续训请保留原目录。默认经验池使用最近 8 轮的 `.npz`，例如从第 260 轮恢复需要第 253 至 260 轮的数据。仓库中的[第 260 轮权重](../../weights/immediate-260.pt)可用于预测，运行目录需要在本地训练生成。

```bash
# 在已完成一轮的短实验上继续，目标是累计两轮
python -m training.selfplay.train_immediate --out runs/first --resume --stop-after 2

# 检查棋规和搜索。最后一条需要 Node.js，检查的是试玩页内嵌的权重
python -B -m unittest discover -s training/selfplay -p 'test_*.py'
node web/check_browser.cjs 16
```
