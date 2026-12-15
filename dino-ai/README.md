# Chrome 小恐龙 · 看画面学跳跃和下蹲

前方有一棵仙人掌，现在该跳，还是再等一会儿？模型把最近 **4 帧画面**放在一起看，从障碍物的位置变化判断它接近得有多快。训练时它尝试不同按键，用之后跑出的距离判断这次选择好不好。

[游戏回放](results/game.gif) · [已训练权重](weights/visual-ppo.zip) · [规则怎么学](#规则怎么学) · [Loss 怎么算](#loss-怎么算) · [开始训练](#运行) · [训练日志](results/training.jsonl) · [损失曲线](results/loss.png)

## 网络结构

一帧是高 64、宽 256 的灰度图。开局时把第一帧复制 4 次，之后每次丢掉最旧的一帧、在末尾加入最新的一帧。图中省略批次，卷积层的尺寸按**通道数 × 高 × 宽**读。

![小恐龙的四帧输入经过三层卷积，展平成 7168 个数，压缩到 256 维后分成 3 个动作分数和 1 个价值预测。](docs/network.svg)

1. **卷积找图案。** 例如第一层用 8×8 的窗口，每次移动 4 个像素。窗口不越界，因此竖着能放 15 次、横着能放 63 次。32 个不同的卷积核各生成一张图，得到 `32 × 15 × 63`。ReLU 将负数置零。
2. **全连接汇总画面。** 第三层输出 `64 × 4 × 28 = 7,168` 个数。把它们排成一行，由全连接层组合成 256 个特征，供两个输出层共用。每个输出层负责回答一个问题，也叫一个「头」。
3. **策略头选按键，价值头估回报。** 策略头用 Softmax 将三个分数转为概率，依次对应松开两键、按住跳跃、按住下蹲。价值头估计从现在起还能拿到多少奖励，越晚拿到的奖励权重越低。

网络用 Stable-Baselines3 的 `NatureCNN`，共 **1,914,276 个可训练参数**。[游戏环境](game.py)负责叠帧，[训练入口](train.py)设置特征数和训练参数。

## 规则怎么学

Chrome 执行跳跃、下蹲、碰撞和计分规则。[采样代码](bridge.js)把游戏画布转成像素，模型看不到单独提供的障碍坐标、速度或碰撞标记。

- **试动作。** 训练时按策略概率抽取动作。重复选同一个动作会保持按键。每次决策最多推进两个 60 Hz 游戏帧，遇到碰撞就停止。
- **给奖励。** 每步奖励是 `(本步结束时的距离 − 开始时的距离) / 100`。例如向前跑 12 个游戏距离单位就得 0.12。碰撞会结束本局，没有额外撞击罚分。跳过障碍能继续赚取奖励，过早起跳后撞上障碍就失去了后续奖励。
- **再试一轮。** 收集一批画面、动作和奖励后，比较哪些选择让恐龙跑得比预期更远。训练跳过开局的空跑段，测试从完整开局开始，直接选概率最大的动作。

## Loss 怎么算

这里用近端策略优化（PPO）。它同时考虑**动作选得怎样、回报估得准不准、是否还会尝试别的动作**。在 `progress.jsonl` 中可以找到下面三个分项。

```text
loss = policy_gradient_loss + 0.5 × value_loss + 0.01 × entropy_loss
```

| 日志字段 | 用哪些数计算 | 怎么理解 |
| --- | --- | --- |
| `policy_gradient_loss` | 已选动作在新旧策略下的概率比，以及这步比预期好多少 | 鼓励有效的动作，同时限制单次更新追求的收益。 |
| `value_loss` | 价值头预测和目标回报之差的平方，再取平均 | 预测是 3、目标是 5，平方误差为 4。 |
| `entropy_loss` | 三个动作的概率分布的负熵，再取平均 | 概率越分散，这一项越负，给继续尝试其他动作留出机会。 |

**用日志算一次。** [第 1,024 步](results/training.jsonl)的三个平均值约为 −0.000344、0.427481 和 −1.098226。代入得到 `−0.000344 + 0.5 × 0.427481 + 0.01 × (−1.098226) ≈ 0.2024`，这是这轮更新的平均损失。

`approx_kl` 观察策略变化幅度，`training_score_median` 是最近至多 100 局已结束训练局的分数中位数。两者都不加到 loss 里。要知道模型能否稳定跑到 500 分，看独立测试的达标局数。

<details>
<summary>展开看策略裁剪和目标回报的算法</summary>

设 `r` 为同一个已选动作的「新概率 ÷ 采样时的旧概率」，`A` 为这一步相对原先预期的优势，策略计算前在小批次内标准化。

```text
裁剪后概率比 = min(1.2, max(0.8, r))
策略损失 = −平均值[min(r × A, 裁剪后概率比 × A)]
负熵     = 平均值[Σ 动作概率 × ln(动作概率)]
```

例如 `A = 1`，跳跃的概率从 0.4 提高到 0.6，`r = 1.5`。两项中较小的是 1.2，这条样本的策略损失是 −1.2。这个限制作用在损失公式中，动作概率本身仍可以从 0.4 变成 0.6。

优势用广义优势估计（GAE）计算。先算每步的预测偏差，再把后面的偏差按时间衰减加回来。碰撞时，下一步估值和下一步优势都取 0。若只是这一批数据采完了，仍用最后画面的估值，下一步优势取 0。

```text
本步偏差 = 本步奖励 + 0.99 × 下一步旧估值 − 本步旧估值
原始优势 = 本步偏差 + 0.99 × 0.95 × 下一步原始优势
目标回报 = 本步旧估值 + 本步原始优势
```

[训练参数](train.py) · [PPO 论文](https://arxiv.org/abs/1707.06347) · [对应版本的 Chrome 游戏代码](https://chromium.googlesource.com/chromium/src/+/refs/tags/155.0.8059.79/components/neterror/resources/dino_game/offline.ts)

</details>

## 运行

准备 Linux、Python 3.12 和本机 Chrome 或 Chromium。**从仓库根目录开始**，已有 `.venv` 可跳过第一行。找不到浏览器时，给 `train.py` 或 `play.py` 加 `--chrome /实际路径/浏览器可执行文件`。

```bash
python3 -m venv .venv
source .venv/bin/activate
cd dino-ai
python -m pip install -r requirements.txt
```

以下命令都在 `dino-ai/` 执行。想先看已训练的模型，运行 `python play.py --show --games 1`。它会打开独立的浏览器窗口，默认跑到 500 分或碰撞后结束。

### 先用 CPU 完成一次更新

```bash
python train.py --out runs/first --device cpu --envs 2 --steps 256
python play.py --model runs/first/final.zip --fixed-clock --games 1 --target 100
```

2 个游戏页面各走 128 步，正好凑齐一次 PPO 更新。看到 `runs/first/progress.jsonl` 中有 `"steps": 256` 且生成了 `final.zip`，就说明训练流程跑通了。第二行测试自己的新模型，分数低很正常。省略 `--model` 会使用仓库附带的权重。

### 完整训练和面板

```bash
python train.py --out runs/full --steps 131072
```

默认用 8 个页面，每次收集 `8 × 128 = 1,024` 步，分成每批 128 条，重复学 4 遍，学习率 0.0003。有 CUDA 就用 GPU，否则用 CPU。建议把 `--steps` 设为整批步数的倍数，训练会收满一批才停止。每 8 次更新保存一次 `ppo-步数.zip`，正常结束时另存 `final.zip`。

在第二个终端从仓库根目录启动[本机面板](http://127.0.0.1:8782/)，查看训练画面、损失曲线和最近一局结束前的回放。有检查点后可点「现场跑一局」。

```bash
source .venv/bin/activate
cd dino-ai
python dashboard.py --run runs/full --port 8782
```

### 续训与测试

每次训练都用新的输出目录。`--resume` 保留模型、优化器和累计步数，若原目录有日志也会复制截至检查点的记录。游戏重新开局。`--steps` 是这次**追加**的步数，下面会从 256 步练到 512 步。

```bash
python train.py --out runs/second --device cpu --envs 2 --steps 256 --resume runs/first/final.zip
```

<details>
<summary>复现仓库的两阶段训练、查看实时评估和比较基线</summary>

```bash
python train.py --seed 37 --steps 81920 --out runs/phase1
python train.py --resume runs/phase1/ppo-81920.zip --seed 593 --steps 81920 --out runs/phase2
```

普通时钟约每秒决策 30 次，用真实键盘事件控制 Chrome。以下第一条把仓库权重的实时评估画面送到上面的面板。第二条在固定时钟下按种子逐局测试，便于重复比较。

```bash
python play.py --show --games 3 --target 500 --preview runs/full/evaluation-preview
python play.py --fixed-clock --seed 10000 --games 30 --json runs/test.json
```

`--seed` 是第一局的种子，后续每局加 1。给第二条加 `--baseline idle`、`--baseline random` 或 `--baseline rule`，分别比较不操作、随机按键和固定区域触发跳跃。每次改用不同的 `--json` 文件名以保留结果。

</details>

## 已发布模型的测试结果

[训练记录](results/selection.json)共 163,840 步、160 次 PPO 更新。131,072 和 163,840 步的模型在相同的 6 个验证种子中都达到 650 分，仓库保留较早的 **131,072 步**权重。下表来自 Chrome 155.0.8059.79 的独立测试，普通时钟使用种子 20,000～20,029，固定时钟使用 10,000～10,099。首次达到 500 分就结束，所以 500 是测试上限。

| 测试方式 | 达到 500 分 | 中位分 | 最低分 |
| --- | ---: | ---: | ---: |
| [普通时钟，模型按键](results/test-real.json) | 30 / 30 | 500 | 500 |
| [固定时钟，模型按键](results/test-fixed.json) | 99 / 100 | 500 | 424 |
| 固定时钟，仅取上行前 30 个种子 | 30 / 30 | 500 | 500 |
| [同样 30 个种子，固定区域触发跳跃](results/rule.json) | 15 / 30 | 489.5 | 104 |
| [同样 30 个种子，随机按键](results/random.json) | 0 / 30 | 46 | 46 |
