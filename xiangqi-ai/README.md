# 中国象棋 AI

独立的象棋自博弈实验。模型用当前局面和前两手局面组成 `42 × 10 × 9` 输入。共享 ResNet 包含六个 64 通道残差块，策略头为每个起点预测 50 种位移，价值头预测当前行棋方的期望赛果。Python 训练和浏览器共用 C++ 走法规则。

## 对弈和训练记录

- 双击 [离线对弈网页](web/xiangqi-offline.html)。网页内置 WebAssembly 和训练权重，断网时也能对弈。可选择执红、执黑和搜索次数，支持悔棋。
- 本次训练完成 24 轮，累计自博弈 2,048 盘。可查看[进度快照](results/selfplay-01/progress.html)、[损失曲线](results/selfplay-01/loss.png)和[逐步损失](results/selfplay-01/loss.csv)。
- [第 24 轮权重](results/selfplay-01/model.pt)可以重新导出网页。新训练期间，对应 `runs/` 目录的 `progress.html` 每三秒刷新。续跑读取同一运行目录的 `latest.pt` 和回放样本。

规则包含将军、将死和困毙。三次重复时单方长将判负，其余循环判和。赛事长捉规则尚未实现。自博弈到达手数上限而未判定结果时，局面只训练策略头，价值标签留空。

## 独立运行

训练脚本适用于 Linux，依赖 Python、C++ 编译器、NumPy 和 PyTorch。第一次运行会编译 `rules.cpp`。有 CUDA 时默认用 GPU，也可传 `--device cpu`。在本目录执行以下命令，从随机权重开始。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py --out runs/example --rounds 8 --games 64 --simulations 16 --max-plies 160 --steps 200
```

本次训练用上述规模完成前 8 轮，随后用以下参数续跑到 24 轮。轮数表示累计目标。

```bash
python train.py --out runs/example --resume --rounds 24 --games 96 --simulations 32 --max-plies 180 --steps 256 --lr 0.0007
```

导出独立网页需要 `clang++` 和 `wasm-ld`。导出的网页只依赖浏览器。

```bash
python export_web.py results/selfplay-01/model.pt --out web/xiangqi-offline.html
```

策略 loss 是 MCTS 访问分布与合法走法预测之间的交叉熵。价值 loss 是已知赛果的均方误差。每轮重新生成训练目标，阅览曲线时应结合对弈结果。
