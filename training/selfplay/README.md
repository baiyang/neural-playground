# 第 1750 轮自博弈源码阅读指南

当前自博弈流程只有一种模式。用策略头引导搜索，用棋盘终局证明排除已证败着，最后用访问分布训练策略。整理保留了第 1701 至 1750 轮全部训练数据和检查点。第 1700 轮只保留一份起始权重，供复跑和基准对照。

[神经网络与自博弈训练报告](report-terminal-proof.md)有层形状、参数量、训练配置、D6 防守复盘和评测数据。

## 按一手棋的执行顺序读

| 顺序 | 源码 | 阅读时看什么 |
|---|---|---|
| 1 | [model.py](model.py) 与 [line_policy.py](line_policy.py) | 三张棋盘输入如何变成 256 个落点评分。共 10,262 个策略参数。 |
| 2 | [proofs.py](proofs.py) | 四手终局证明如何把首着分成已证胜、已证败、已证和和未知。 |
| 3 | [search.py](search.py) | 每次模拟怎么选边、展开、换手反号回传，以及如何把访问次数变成 `π`。 |
| 4 | [train.py](train.py) | `play_round` 从空盘开始收集棋谱，`learn` 抽取局面训练策略交叉熵。 |
| 5 | [parallel.py](parallel.py) | 每进程用同一份冻结权重下独立棋局，最后按手数和盘序重新拼接数据。 |
| 6 | [纯策略对弈](../../evaluation/size_transfer.py) 与 [第六手防守](../../evaluation/early_defense.py) | 只用单次策略前向评测实际落子。 |

旧检查点保持原始字节，里面的 `value.*` 张量在加载时跳过。当前的 `SelfPlayCNN` 只定义策略网络，新存档也只保存策略张量。

## 运行目录里有什么

[第 1701 至 1750 轮运行目录](../../runs/selfplay-line16-terminal200/)的编号从本段起点计数。`round-50.pt` 就是累计第 1750 轮。

| 文件 | 内容 |
|---|---|
| `round-50.jsonl` | 最后一轮 256 盘的落子序列和赢家 |
| `round-50.npz` | 落子前的棋盘、搜索目标 `pi`、终局标签 `z`、真实访问数和终局证明状态 |
| `round-50-metrics.json` | 最后一轮的真实策略 loss 和本轮首盘回放 |
| `round-50.pt` / `round-50-state.pt` | 最终权重及优化器、随机数状态 |
| `progress.js` / `index.html` | 这 50 轮的训练曲线和逐手回放 |
| `results-summary.json` / `study-evaluation/` | 最新纯策略终测，以及可复测的 491 个第六手开局 |

## 从小实验开始

在项目根目录运行。下面命令只下一小轮，便于逐步跟读，写到新的目录。

```bash
.venv/bin/python -m training.selfplay.train \
  --out runs/study-one-round \
  --initial-weights runs/selfplay-line16-terminal200/round-50.pt \
  --round-offset 1750 --rounds 1 --games 8 --simulations 32 --steps 8 --batch 16
```

复测原来的第六手防守题，或执行搜索回归检查。

```bash
.venv/bin/python -m evaluation.early_defense
.venv/bin/python -m unittest training.selfplay.test_search training.selfplay.test_proofs
```
