# 用视觉 PPO 玩 Chrome 小恐龙

打开[本机训练面板](http://127.0.0.1:8781/)可以看训练步数、两条 loss 曲线和实际游戏画面。「训练抽样」显示第一个训练环境，每四个决策采一帧，约每游戏秒 7.5 帧；「实时评估」显示使用普通浏览器时钟、由模型发出键盘操作的对局；「训练回放」保留最近结束一局的最后 30 秒。点「现场跑一局」会另外启动真实时钟的 Chrome 游戏，随时可以观看已保存模型的实际操作。面板上的分数、步数和动作是观察用的标注。

### 本次实测

共训练 163,840 个环境步，完成 160 次 PPO 更新。131,072 步和 163,840 步两个候选权重在相同的 6 个普通时钟验证种子上均达到 650 分，发布较早的 131,072 步权重。普通时钟最终测试使用 20,000 至 20,029 共 30 个新种子，固定时钟测试使用 10,000 至 10,099 共 100 个种子。所有最终测试在显示分数首次达到 500 时结束。

| 方式 | 500 分达标局数 | 中位分 | 最低分 |
|---|---:|---:|---:|
| 普通时钟 Chrome，模型按键 | 30 / 30 | 500 | 500 |
| 固定时钟 Chrome，模型按键 | 99 / 100 | 500 | 424 |
| 固定时钟，同前 30 个种子，模型按键 | 30 / 30 | 500 | 500 |
| 固定时钟，同前 30 个种子，固定区域触发跳跃 | 15 / 30 | 489.5 | 104 |
| 固定时钟，同前 30 个种子，随机按键 | 0 / 30 | 46 | 46 |

[模型权重](weights/visual-ppo.zip) · [损失曲线](results/loss.png) · [真实游戏回放](results/game.gif) · [普通时钟逐局记录](results/test-real.json) · [固定时钟逐局记录](results/test-fixed.json) · [模型选择记录](results/selection.json)

### 运行

项目使用本机 Chrome 或 Chromium。已验证 Chrome 155.0.8059.79。训练和评估均启动独立的临时浏览器配置。下面从仓库根目录运行；已有的 Python 虚拟环境可以直接使用。

```bash
.venv/bin/python -m pip install -r dino-ai/requirements.txt
.venv/bin/python dino-ai/play.py --show --games 1
```

训练新模型，在第二个终端启动面板。每次训练使用新的输出目录。默认在 CUDA 可用时使用 GPU，评估在 CPU 上运行。

```bash
.venv/bin/python dino-ai/train.py --out dino-ai/runs/my-training --steps 163840
.venv/bin/python dino-ai/dashboard.py --run dino-ai/runs/my-training --port 8782
```

本次训练先以种子 37 从零训练 81,920 步，在接入训练画面采样后从该检查点恢复，再以环境种子 593 采集 81,920 步。恢复时保留网络权重、优化器和历史 loss，重启游戏局面。复现实验可以按以下两个阶段运行。

```bash
.venv/bin/python dino-ai/train.py --seed 37 --steps 81920 --out dino-ai/runs/phase1
.venv/bin/python dino-ai/train.py --resume dino-ai/runs/phase1/ppo-81920.zip --seed 593 --steps 81920 --out dino-ai/runs/phase2
```

打开 [8782 端口的面板](http://127.0.0.1:8782/)。用已训练权重做真实时钟评估，并把画面送入原先的 8781 面板：

```bash
.venv/bin/python dino-ai/play.py --show --games 3 --target 500 --preview dino-ai/runs/live-ppo/evaluation-preview
```

实时评估对齐浏览器动画帧，以约 30 Hz 采样，并在下一次物理更新前发送按键。固定时钟测试也使用原版 Chrome 游戏。每次决策推进两个 60 Hz 物理帧。用 `--seed` 指定首局种子，后续每局递增；`--target` 是单局停止分数，达到后计入达标局数。加 `--baseline idle`、`--baseline random` 或 `--baseline rule` 可跑相同种子的基线。浏览器位置可用 `--chrome /path/to/chrome` 指定。

```bash
.venv/bin/python dino-ai/play.py --fixed-clock --seed 10000 --games 30 --json dino-ai/runs/test.json
```

### 模型与训练

每次决策从游戏 canvas 取得一帧，缩放到高 64、宽 256，每个像素保存前景的灰度强度。原版精灵为灰色，透明度与明暗共同决定输入值。采用画布内的亮度可以统一处理页面的昼夜 CSS 反色。模型按从旧到新的顺序堆叠最近四次决策的图像，开局时复制首帧四次。策略训练和评估使用相同的像素变换。界面播放时用白底呈现这些像素。

| 层 | 单个局面的张量形状 |
|---|---|
| 输入，灰度值除以 255 | 1 × 4 × 64 × 256 |
| 8×8 卷积，步长 4，ReLU | 1 × 32 × 15 × 63 |
| 4×4 卷积，步长 2，ReLU | 1 × 64 × 6 × 30 |
| 3×3 卷积，步长 1，ReLU | 1 × 64 × 4 × 28 |
| 展平、全连接、ReLU | 1 × 7168 → 1 × 256 |
| 策略头、Softmax | 1 × 3，依次对应松开两键、按住跳跃、按住下蹲 |
| 价值头 | 1 × 1，用于估计未来累计奖励 |

训练使用 Stable-Baselines3 的 PPO。策略头和价值头共享视觉特征，训练时采样动作，测试时取最大概率动作。重复选同一个动作会保持按键。距离每增加 100 个游戏单位奖励 1，碰撞终止本局。累计奖励、障碍坐标及碰撞信息均未作为模型输入。训练跳过开局无障碍的直线路段，测试从完整开局开始。

8 个独立的 Chrome 游戏页面分别收集轨迹，每个实例每批提供 128 个环境步。每累计 1024 步，PPO 更新 4 轮，批大小 128，学习率 0.0003，折扣因子 0.99，GAE 系数 0.95，裁剪系数 0.2。每次 PPO 更新完成后记录该次的策略损失、价值损失和最近已结束训练局的得分中位数。模型质量用独立测试局的得分评价。浏览器的碰撞、速度、障碍物生成和显示计分均由安装版本的 Chrome 执行。[Chromium 原版实现](https://chromium.googlesource.com/chromium/src/+/refs/tags/155.0.8059.79/components/neterror/resources/dino_game/offline.ts) · [PPO 原论文](https://arxiv.org/abs/1707.06347)
