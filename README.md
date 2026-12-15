# 五子棋纯策略自博弈

当前研究版本是五格策略第 1750 轮。从第 1700 轮权重起步，用 16×16 自博弈和四手终局证明训练 50 轮。每手选搜索访问分布中概率最高的落点，并列时随机选。网络训练只学策略分布，离线对弈每手直接用一次策略前向评分。

[详细架构与训练报告](training/selfplay/report-terminal-proof.md) · [源码阅读顺序](training/selfplay/README.md) · [离线试玩](web/gomoku-duel.html)

## 当前自博弈的入口

| 内容 | 文件 |
|---|---|
| 网络与五格线段策略头 | [model.py](training/selfplay/model.py) · [line_policy.py](training/selfplay/line_policy.py) |
| 成五与四手终局证明 | [proofs.py](training/selfplay/proofs.py) |
| MCTS 和访问分布 | [search.py](training/selfplay/search.py) |
| 自博弈、经验池、策略损失和训练 | [train.py](training/selfplay/train.py) |
| 4 进程合并自博弈样本 | [parallel.py](training/selfplay/parallel.py) |
| 最新 50 轮棋谱、样本、检查点 | [第 1701 至 1750 轮运行目录](runs/selfplay-line16-terminal200/) |
| 起始权重与最终权重 | [第 1700 轮种子](weights/selfplay-seed-1700.pt) · [第 1750 轮模型](runs/selfplay-line16-terminal200/round-50.pt) |
| 训练曲线和纯模型测试 | [运行回放](runs/selfplay-line16-terminal200/index.html) · [评测汇总](runs/selfplay-line16-terminal200/results-summary.json) |

另有一个从随机权重开始的自博弈实验。搜索在模拟落子后只检查成五与满盘。入口、配置和换色评测命令见 [仅判实际终局的自博弈](training/selfplay/README.md#仅判实际终局的自博弈)。

[双方一步成五检查](training/selfplay/README.md#双方一步成五检查) 也是从随机权重开始。搜索先找出当前双方一步能成五的空格，再用 MCTS 产生策略训练目标。

## 监督训练教学

监督训练的三个 CNN 对手、数据及教学资料单独保留。可从[图文教程](tutorial/gomoku-lab.html)、[交互笔记本](tutorial/gomoku-lab.ipynb)和[数据说明](data/README.md)开始。相关入口为 [监督初训](training/train_baseline.py)、[监督微调](training/train_experience.py)和[监督评测](evaluation/evaluate.py)。

## 中国象棋自博弈

[分支象棋完整版](xiangqi-branches-full/README.md)使用 90 格 Transformer 从零自博弈，支持 1～10 着推演。可查看[实时进度和 loss](xiangqi-branches-full/progress.html)或打开[最新权重的离线棋盘](xiangqi-branches-full/latest/board.html)。

## Chrome 小恐龙视觉强化学习

[小恐龙项目](dino-ai/README.md)使用连续四帧游戏画面训练 CNN 和 PPO，包含训练曲线、示例回放和本机实时监控面板。
