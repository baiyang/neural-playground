# 游戏 AI 项目

三个游戏都从当前局面或画面出发，最后选一个动作。沿着每一行从左往右看，留意**哪几路输出共同决定了这一步**。

![五子棋合并两路落点分，象棋先选候选再比较棋路，小恐龙用动作概率按键。](docs/networks.svg)

点开游戏名称，从一张总图看清每层尺寸、分支和最终决策，再往下读训练方法和 loss 算例。

| 游戏指南 | 交互回放 | 其他入口 |
| --- | --- | --- |
| [五子棋](gomoku/README.md) | [换棋局、换落点，看两路分数怎样相加](gomoku/docs/replay.html) | [离线对弈](gomoku/web/gomoku-duel.html) · [自博弈训练](gomoku/training/selfplay/README.md) |
| [中国象棋](xiangqi-branches-full/README.md) | [沿四条棋路推演，比较两招的最低分](xiangqi-branches-full/docs/replay.html) | [离线对弈](xiangqi-branches-full/latest/board.html) · [训练进度](xiangqi-branches-full/progress.html) |
| [Chrome 小恐龙](dino-ai/README.md) | [对比起跳前后的画面、特征和按键概率](dino-ai/docs/replay.html) | [运行方法](dino-ai/README.md#运行) · [游戏回放](dino-ai/results/game.gif) |

**怎么打开回放？** GitHub 上可以直接看总图。要操作回放，下载并解压整个仓库，保留目录结构，用浏览器打开任一游戏目录下的 `docs/replay.html`。顶部可切换游戏。页面读取仓库权重预先算好的样例，断网可用，无需安装 Python。

<details>
<summary>如何用仓库中的权重重新生成回放数据</summary>

按对应游戏指南安装依赖，激活虚拟环境。在仓库根目录运行需要的那一行，会覆盖该游戏的 `docs/trace.js`。

```bash
python -B docs/capture.py gomoku
python -B docs/capture.py xiangqi-branches-full  # 需要 Node.js
python -B docs/capture.py dino-ai                # 需要本机 Chrome 或 Chromium
```

[采样脚本](docs/capture.py)在 CPU 上记录网络中间层和输出，只对展示用的热图进行缩放和量化。象棋用离线对弈程序选出棋路，再逐着采样。小恐龙使用固定时钟和种子 10000，浏览器版本可能影响画面和决策。

</details>
