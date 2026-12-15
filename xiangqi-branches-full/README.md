# 中国象棋 · 比较几种走法，学会应对反击

假设有两种走法。走 A 能吃一个子，但对手有一招可以反杀。走 B 吃不到子，却能守住。模型怎样学会选 B？

这个项目先让模型找出几个值得考虑的走法，再把每个走法往后推演几着。**一个候选的分数取决于它遇到的最不利应手。** 训练时，模型自己对弈，用棋规和搜索产生的答案校正判断。

[离线棋盘](latest/board.html) · [规则怎么学](#规则怎么学) · [Loss 怎么算](#loss-怎么算) · [开始训练](#运行) · [训练进度](progress.html) · [第 60 轮权重](latest/weights.pt) · [复测报告](selfplay/evaluation/round-0060.md)

## 网络结构

先看一条棋路。假如红走、黑应、红再走，这就叫 **3 着**。模型同时看到走之前的棋盘、这 3 着走法和走完后的棋盘。模型要判断**下一着优先考虑哪些走法**，还要估计**这条棋路对起点一方有多好**。

### 第一步，把一条棋路读成 101 行

每行是一个信息单元（token），用 128 个数表示。图中省略批次，`90 × 128` 表示 90 个棋盘位置，每个位置有 128 个特征。

![象棋编码器。1 个汇总位置、90 个棋盘位置和 10 个着法位置拼成 101 × 128，经过 6 层四头自注意力与前馈网络。](docs/encoder.svg)

- **棋盘占 90 行。** 棋盘有 10 行、9 列。起点和当前棋盘的同一格共用一行，所以两张棋盘合起来仍是 90 行。
- **着法占 10 行。** 上面的例子用了 3 行，剩下 7 行补空位。起点和每着各带 4 个历史特征，包括位置是否有效、重复次数、未吃子着数和总着数，共 `11 × 4 = 44` 个数。
- **汇总占 1 行。** 7 个状态数记录行棋方、是否被将、合法走法数的两种表示、重复次数、未吃子着数和总着数。模型不会直接收到胜负答案。

Transformer 编码器让每一行参考其他行。例如，要判断炮能不能吃掉远处的马，需要把炮、马和它们中间的棋子联系起来。每层用 4 组自注意力分别计算这些联系，再由前馈网络整理信息。连续做 6 层，每层仍输出 `101 × 128`。

### 第二步，七个输出头分别打分

「头」是网络末端负责一项判断的部分。图中的 `M` 是当前合法走法数，随局面变化。比如有 36 种合法走法，左侧就输出 36 个策略分，右侧给整条棋路一个估值。

![四个走法头分别预测策略、一步胜、危险和吃子风险。三个棋路头分别预测胜和负、是否终局和候选排序，合成一个估值。](docs/heads.svg)

左侧决定哪些着法值得继续看。吃子风险对策略分的影响由训练学出，没有规定丢车扣几分。右侧的估值统一从**这条棋路起点的行棋方**看，越接近 +1 越有利，越接近 −1 越不利。整套网络有 **1,264,137 个可训练参数**。

<details>
<summary>展开看输入尺寸和估值的合成公式</summary>

[输入编码](branch.js)提供 `root[90]`、`board[90]`、`prefix[10]`、`history[44]`、`state[7]` 和 `legal[M]`。最后一项在输出侧用来取走法的起格和落格，不增加 token。

[模型](model.py)把棋子、行列、起格、落格和次序分别查表映射到 128 维。每组历史用 `4 → 128`，局面状态用 `7 → 128` 的线性层转换。在终局头和排序头中，64 维隐藏层后都有 SiLU 激活。GELU、SiLU、Sigmoid 和 tanh 都是逐个改变数值、保持尺寸的函数。

```text
未结束时的分数 = (1 − w) × (最终胜率 − 最终负率) + w × tanh(排序分)
棋路估值       = 已胜概率 − 已负概率 + 未结束概率 × 未结束时的分数
```

`w` 是模型学出的混合权重。胜和负、终局这两个头分别用 Softmax 把分数转换成概率。比如红方开局时，「现在还没结束」和「最终红胜」可以同时是正确答案。

</details>

## 规则怎么学

**棋规负责判定。** [棋规程序](rules.cpp)生成合法走法，[对局逻辑](rules.js)处理着法历史与终局。将死和困毙都算负。单方长将判负，其他三次重复、连续 120 着未吃子或达到 320 着判和。长捉按简化的重复规则处理。

**训练负责学选择。** 模型从随机权重开始，只使用自己的对局和[训练搜索](search.js)。每轮先固定模型参数，让它同时执红、执黑下棋。搜索多次试走，给出值得走的着法和局面估值。[样本生成程序](training.js)还会从同一局面挑两个不同首着，分别尝试多种对手应手，留下可比较的棋路。下一轮用更新后的模型重新下棋。

**实战只比较实际展开的棋路。** 离线棋盘默认取 4 个候选，各推演 3 着，每次看对手 1 种应手。可以改成 2～10 个候选、1～10 着、1～3 种应手。己方后续每次只走策略分最高的一着。实战不运行训练用的蒙特卡洛树搜索。

把对手应手数调到 2，假设得到以下分数。每行先取最低分，然后在这一列选最高分。

| 首着 | 对手应手一 | 对手应手二 | 该首着的分数 |
| --- | ---: | ---: | ---: |
| A，吃子 | +0.80 | −0.90 | −0.90 |
| B，防守 | +0.25 | +0.10 | **+0.10** |

模型会选 B。若只看第一种应手，它会选 A。模型可能没选中关键应手，也可能看到了却估错分。

### 掉子和下一着输棋有什么区别

红方「炮八平五」后，黑方若走「炮8进7」吃马，红方可以「车一平二」吃回黑炮。这说明黑炮能被吃掉。但红方没有任何一步能立刻获胜，所以黑方这步棋不会被标记为「危险」。

训练时，[吃子检查](capture.js)对每个候选落子后的每枚己方棋子分别问三个问题。

1. 对手有没有合法走法能吃它？
2. 有没有一种吃法，我方下一着可以立即回吃？
3. 有没有一种吃法，我方下一着无法立即回吃？

若有两个攻击者，只有其中一个能被回吃，后两项就都为真。让开线路后暴露的其他棋子同样参与训练。实战使用模型的预测，训练时才枚举这些吃法来生成答案。

## Loss 怎么算

**七个输出头会产生十项损失。** 除了检查各头的预测，训练还检查组合估值、两条棋路的分差和最不利应手。下表的字段名和 [loss.csv](selfplay/loss.csv) 一致。每项先算平均误差，再乘权重，最后相加。

| 任务 | 日志字段 | 权重 | 计算依据 |
| --- | --- | ---: | --- |
| 选招 | `policy` | 1 | 合法着法的预测概率与搜索给出的目标占比，算交叉熵。 |
| 估值 | `value` | 1 | 比较棋路估值与目标分数，算均方误差。 |
| 终局 | `terminal` | 0.7 | 对照棋规给出的未结束、已胜、已和、已负四类，算交叉熵。 |
| 胜和负 | `wdl` | 0.2 | 对照已知的胜、和、负三类算交叉熵。仅有搜索估计的分支不计入。 |
| 一步胜 | `mate` | 0.15 | 对每个合法着法判断走完是否立即获胜。 |
| 危险 | `danger` | 0.15 | 走完即负或对手下一着能赢记为正例。跳过没有检查的着法。 |
| 吃子风险 | `capture` | 0.1 | 对照上面的三个独立标签，只统计候选走完后的己方棋子。 |
| 候选分差 | `branchGap` | 0.5 | 比较两个候选最低分之差与目标分差，明确战术优先的配对跳过此项。 |
| 候选排序 | `ranking` | 0.6 | 检查较好候选是否排在前面，且领先足够多。同时考查合成估值和排序头。 |
| 最不利应手 | `worstReply` | 0.5 | 检查最低分是否准确，是否把最危险的应手排在最低。 |

**怎样读这些数。** 交叉熵衡量模型给正确答案分了多少概率，给得越少，损失越大。均方误差看预测离目标多远。实际下过的局面优先用搜索已证明的结果，否则用本局结局，胜、和、负分别记为 +1、0、−1。比如目标为胜，模型只给 +0.4，这条样本的估值损失就是 `(1 − 0.4)² = 0.36`。模拟分支若还无法确定结果，直接用搜索估值作目标。

**再看上面的 A 和 B。** 假设表格里是搜索给出的目标，B 应领先 A 共 `0.10 − (−0.90) = 1.00`。如果网络只让 B 领先 0.20，它已经排对顺序，但仍然低估了两招的差距。这就是分开计算排序和分差的原因。

**对照第 60 轮。** `capture` 原值约 0.4077，乘 0.1 后对总损失贡献约 0.0408。`policy` 贡献约 2.1407。十项按未舍入值相加，总 loss 约为 **2.3919**。红胜局数、黑胜局数、和棋数和用时是观察指标，不再加进公式。

<details>
<summary>展开看精确公式、筛选条件和默认训练量</summary>

```text
loss = policy + value + 0.5 × branchGap + 0.6 × ranking + 0.5 × worstReply
     + 0.7 × terminal + 0.15 × mate + 0.15 × danger + 0.2 × wdl + 0.1 × capture
```

- `policy` 只统计有策略目标的局面。通常使用过滤后的搜索访问次数占比。若已证明结果，则在达到已证最佳结果的走法间均分。
- `mate`、`danger` 分别求正例和负例的二分类损失均值，再把两者相加。`capture` 对每个通道做同样的计算，最后在三个通道间取平均。
- `branchGap` 用平滑 L1 误差，小偏差按平方的一半计，大偏差线性增长。`ranking` 对普通配对只在目标分差绝对值至少 0.15 时计分，要求领先 0.12。明确战术配对要求领先 0.30，例如一步胜优先于不能一步胜的着法。欠多少就罚多少，排序头的这部分另乘 0.5。
- `worstReply` 对一组应手的最低分算平滑 L1 误差。对目标比最坏应手高至少 0.15 的其他应手，还要求预测分至少高 0.12。
- 默认每轮 48 局、600 次更新。通常根局面搜索 160 次，分支搜索 64 次。受将或发现反杀威胁时预算提高到 256、128 次，结果已证明可提前结束。
- 每批抽 96 条常规样本，其中 24 条优先抽取关键局面。另抽 16 对候选，其中 8 对优先取自战术局面或实战选择失误。随机做左右镜像时，棋盘、着法和吃子标签一起变换。
- 每轮有 12 局从第 9 着起由一方采用离线棋盘的决策方法，红黑各 6 局，用于发现模型在实际选择中犯的错。训练分支深度覆盖 1～10 着。

代码见 [train.py](train.py) 中的 `LOSS_WEIGHTS`、`update` 和 `group_losses`。

</details>

## 运行

只想下棋时，在本地浏览器打开 `latest/board.html`，保留同目录的 `weights.js`。训练需要 Python 和 Node.js。以下按 Linux、Python 3.12 和 Node.js 24 演示，训练脚本用到了 `fcntl`。棋规文件 `rules.wasm` 已随仓库提供。

**从仓库根目录开始**，已有 `.venv` 可跳过第一行。

```bash
python3 -m venv .venv
source .venv/bin/activate
cd xiangqi-branches-full
python -m pip install -r requirements.txt
node --version
```

### 先用 CPU 跑一轮

```bash
python -B train.py --out runs/first --device cpu --rounds 1 \
  --games 1 --simulations 2 --branch-simulations 2 --updates 2 --batch-size 12
```

这个例子只下 1 局、更新 2 次。即使缩小了搜索量，CPU 仍可能需要几分钟。打开 `runs/first/progress.html`，自博弈时看评估批次数是否增加，等对局结束并更新参数后才会看到 loss。首轮完成后检查以下文件。

| 文件 | 用途 |
| --- | --- |
| `runs/first/loss.csv` | 每轮一行，记录总损失、十项分值和对局统计。 |
| `runs/first/weights.pt` | 本轮模型，可用于评估、导出棋盘。 |
| `runs/first/checkpoint.pt` | 续训状态，包含模型、优化器和历史样本。 |
| `runs/first/games/round-0001.json` | 第一轮的实际棋谱和结局。 |

在同一目录**续训到累计第 2 轮**，沿用短实验的参数。`--resume` 需要同版本、同种子的检查点，仓库附带的 `latest/weights.pt` 不包含这些续训状态。

```bash
python -B train.py --out runs/first --device cpu --rounds 2 \
  --games 1 --simulations 2 --branch-simulations 2 --updates 2 --batch-size 12 --resume
```

### 完整配置和离线棋盘

后续都在 `xiangqi-branches-full/` 执行。新实验请使用空目录。下面先安装导出所需的依赖，再用默认每轮训练量跑 10 轮。有 CUDA 时自动使用 GPU。

```bash
python -m pip install -r requirements-export.txt
npm ci
python -B train.py --out runs/full --rounds 10 --live-board runs/full/latest/board.html
```

可以将 `--rounds 10` 换成 `--minutes 60`，按累计时间训练，到时完成当前轮再停。中断后在原命令末尾加 `--resume`。进度页训练时每 4 秒刷新，参数更新时每 8 步刷新本轮均值。曲线和近 10 轮统计只包含已完成的轮次。

首轮导出后可打开 `runs/full/latest/board.html`。AI 每次推演前检查新权重，棋谱保留每着的实际版本和候选分支。想把短实验做成可单独复制的棋盘，可运行下面的命令。单文件的权重固定，更新后需重新导出。

```bash
python -B export.py --weights runs/first/weights.pt --output runs/first/board.html --standalone
```

## 怎么判断棋力有没有提高

先看相同局面，再用相同开局交换红黑对战。比如[第 60 轮复测](selfplay/evaluation/round-0060.md)中，模型对第 50 轮的得分率为 52.73%，但同一组防守题的失误从 41 次增加到 52 次。每轮自博弈产生的题目会变，单看总 loss 下降无法判断棋力。

下面用第 60 轮权重检查「炮八平五」之后的选择。比较自己训练的模型时，追加 `--weights runs/first/weights.pt`。

```bash
python -B evaluate.py one --moves b2e2 --width 4 --depth 6 --replies 2
```

<details>
<summary>棋规、网络、离线一致性与换色评测命令</summary>

```bash
node --test tests/*.test.js
python -B -m unittest discover -s tests -p 'test_*.py'

# 用仓库附带的样例核对第 60 轮 ONNX 输出，需要先运行 npm ci
node tests/check_graph.js

# 在独立目录重新生成核对样例
python -B evaluate.py examples --pairs 48 --seed 710731 --out runs/verify/onnx-examples.json
node tests/check_graph.js runs/verify/

# 使用已有题集测试一步胜、防守和三着制胜
python -B evaluate.py tactics --corpus selfplay/evaluation/holdout.json
python -B evaluate.py defense --corpus selfplay/evaluation/defense-set.json
python -B evaluate.py forced --corpus selfplay/evaluation/forced-set.json

# 同一开局各执一次红棋，对比两轮权重
python -B evaluate.py arena --weights latest/weights.pt \
  --opponent selfplay/snapshots/round-0001.pt --pairs 64 --seed 14122026
```

防守题只保留同时有安全和危险走法的局面。三着制胜题排除一步能赢的局面，既看首着是否选对，也看能否应对每一种合法防守。下列命令另生成仅供评测的棋谱，不回流训练。没有 CUDA 时，把第一条的 `--device cuda` 换成 `--device cpu`。

```bash
python -B evaluate.py sample-games --weights selfplay/snapshots/round-0001.pt \
  --pairs 48 --seed 64009 --device cuda --out runs/verify/holdout.json
python -B tests/check_capture.py --corpus runs/verify/holdout.json \
  --weights selfplay/snapshots/round-0001.pt latest/weights.pt --out runs/verify/capture.json
node tests/defense_set.js runs/verify/holdout.json runs/verify/defense-set.json
node tests/forcing_set.js runs/verify/holdout.json runs/verify/forced-set.json
```

安装导出依赖及 Playwright 后，可以用本机 Chrome 校验实际发布文件、断网走棋和对弈中切换权重。

```bash
python -m pip install playwright
python -B tests/check_board.py --published latest --chrome /usr/bin/google-chrome \
  --earlier selfplay/snapshots/round-0001.pt
```

如需重编棋规，准备支持 WebAssembly 的 Clang 和 wasm-ld，或设置 `ZIG` 指向 Zig 可执行文件，再运行 `bash build_rules.sh`。

</details>
