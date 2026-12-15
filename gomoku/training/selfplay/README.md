# 一步成五自博弈

第 260 轮模型使用 16×16 棋盘，从随机初始化开始自博弈 16,640 盘。每轮 64 盘，每手搜索 256 次模拟。模型有 10,262 个参数，输入是当前方棋子、对方棋子、上一手三个棋盘平面，输出每个落点的策略分数。[网络](model.py) · [五格线段策略头](line_policy.py)

搜索检查双方能否一步成五。己方有成五点就优先获胜，对方只有一个成五点时优先堵住。搜索访问分布用作策略训练目标。训练从最近 8 轮抽取样本，每轮做 128 次更新，每批 128 个局面。[一步成五判定](proofs.py) · [搜索](search.py) · [训练](train_immediate.py)

## 运行

以下命令在 `gomoku/` 目录执行，使用仓库根目录的 `.venv`。Python 依赖见 [requirements.txt](../../requirements.txt)。默认训练配置与第 260 轮实验一致。输出目录需要是新目录。

```bash
../.venv/bin/python -m training.selfplay.train_immediate --out runs/reproduce-immediate
```

中断后在原运行目录加 `--resume`。已跑完的实验可用 `--resume --stop-after <目标轮次>` 继续训练。运行目录内的 `index.html` 可以查看进度、损失曲线和棋局回放。

```bash
../.venv/bin/python -B -m unittest discover -s training/selfplay -p 'test_*.py'
node web/check_browser.cjs 16
```

## 第 260 轮数据

- [试玩页](../../web/gomoku-duel.html)内嵌了最终策略权重，也可以单独读取 [PyTorch 权重](../../weights/immediate-260.pt)。
- 本地 `runs/selfplay-immediate-from-zero/` 保存了 `progress.js` 和最后一轮的棋谱与指标。`round-260-state.pt` 以及第 253 至 260 轮的 `.npz` 样本可用于恢复优化器、随机状态和经验池。
