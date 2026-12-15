# 第 1750 轮自博弈源码阅读指南

历史实验用策略头引导搜索，用棋盘终局证明排除已证败着，最后用访问分布训练策略。第 1701 至 1750 轮的训练数据和检查点可用于复跑和对照。第 1700 轮保留一份起始权重。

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

以下命令在 `gomoku/` 目录运行，使用仓库根目录的 `.venv`。这个小实验只训练一轮，结果写入新目录。

```bash
../.venv/bin/python -m training.selfplay.train \
  --out runs/study-one-round \
  --initial-weights runs/selfplay-line16-terminal200/round-50.pt \
  --round-offset 1750 --rounds 1 --games 8 --simulations 32 --steps 8 --batch 16
```

复测原来的第六手防守题，或执行搜索回归检查。

```bash
../.venv/bin/python -m evaluation.early_defense
../.venv/bin/python -m unittest training.selfplay.test_search training.selfplay.test_proofs
```

## 仅判实际终局的自博弈

[train_terminal_only.py](train_terminal_only.py) 是独立入口。新实验从随机 CNN 权重和空棋盘开始。MCTS 每次新落一子才检查成五或满盘，未决的新叶子回传 0。搜索引导仍来自学出的策略先验。训练目标是 MCTS 访问分布，棋局的最终结果也随样本保存。

```bash
../.venv/bin/python -m training.selfplay.train_terminal_only \
  --out runs/terminal-only-reproduction --board-size 16 --rounds 32 \
  --games 64 --simulations 256 --steps 128 --batch 128 --window 8 --seed 612071
```

运行目录里的 `index.html` 会自动读取进度、轮内与跨轮损失、首盘回放。中断后用同一入口和输出路径加 `--resume`，恢复权重、优化器、随机状态和经验池。通过 `--stop-after` 可以延长原实验。

用 [selfplay_duel.py](../../evaluation/selfplay_duel.py) 在固定随机开局上交换先后手，JSON 保存对局结果、两份权重的 SHA-256 和按开局配对的得分区间。默认双方直接落子。可选 `--mode terminal-only` 让双方用仅判实际终局的搜索，或用 `--mode respective` 比较新搜索和历史四手证明搜索。搜索对局接受公共预算 `--simulations`。

```bash
../.venv/bin/python -m evaluation.selfplay_duel \
  runs/terminal-only-reproduction/round-32.pt \
  runs/selfplay-line16-terminal200/round-50.pt \
  --seed 954721 --per-length 128 --output runs/terminal-only-reproduction/duel-direct.json
```

## 双方一步成五检查

[train_immediate.py](train_immediate.py) 从随机权重和空棋盘开始。每个新搜索局面检查双方立即成五的空点。己方能成五时，成五着优先。只剩一个对方成五点时，堵住该点可消除眼前的威胁。对方有两个或更多成五点时，己方一手至多堵住一个。搜索以这些一手能确定的结果引导 MCTS。

```bash
../.venv/bin/python -m training.selfplay.train_immediate \
  --out runs/immediate-reproduction --board-size 16 --rounds 100 \
  --games 64 --simulations 256 --steps 128 --batch 128 --window 8 --seed 612071
```

用运行目录里的 `index.html` 查看训练进度和损失。完成后将 [换色评测](../../evaluation/selfplay_duel.py) 的候选权重换为 `round-100.pt`，即可用双方的网络直接落子。
