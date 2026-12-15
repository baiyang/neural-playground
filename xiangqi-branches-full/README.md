# 中国象棋 · 为什么排在第二的棋最后被选中了

红方开局走「炮八平五」。第 60 轮模型先把「炮8进7」排在第一，推演之后，黑方却走了「炮2进4」。这中间发生了什么？

[离线棋盘](latest/board.html) · [规则怎么学](#规则怎么学) · [Loss 怎么算](#loss-怎么算) · [开始训练](#运行) · [训练进度](progress.html) · [第 60 轮权重](latest/weights.pt) · [复测报告](selfplay/evaluation/round-0060.md)

## 网络结构

**同一个网络，反复回答两个问题。** 输入一条走到当前的棋路，网络会给每个合法走法一个**策略分**，还会给整条棋路一个**估值**。棋盘程序用策略分决定往下试什么，等试走到指定深度，再用估值决定实际下哪一着。

实线是网络里的一次计算，左侧虚线是棋盘试走后再次调用同一网络。`M` 表示当前合法走法数。图中用第 60 轮权重实测，只比较 2 个首着，每个看 2 种红方应手，向后推演 3 着。

![红走炮八平五后，三类输入汇入同一套六层 Transformer。四个头合成走法分，三个头合成棋路估值。反复试走后比较四条棋路，黑选炮2进4。](docs/network.svg)

**[交互回放](docs/replay.html)** · 下载完整仓库后，用浏览器打开 `xiangqi-branches-full/docs/replay.html`。从「起点」依次点到第 3 着，留意棋盘、六层特征和两路输出怎样变。停在第 3 着切换上方四条棋路，就能直接比较终点估值。

### 跟着「炮2进4」走一遍

**第一次输入**时，起点和当前棋盘相同，10 个着法位置全空。网络把 90 个棋盘位置、10 个着法位置和 1 个汇总位置放在一起，形成 `101 × 128` 的表。每行用 128 个数描述一个位置。经过 6 层 Transformer，每行都能参考其他行。例如，炮所在的格子可以同时参考远处的马和中间的炮架。

同一张表现在有两种读法。沿绿色这一路，读棋盘的 90 行，给黑方的 45 种合法走法各打一个分。「炮8进7」得 0.7405，「炮2进4」得 −1.7489，排在前两名。沿紫色这一路，读汇总的 1 行，只会得到**对整个起始局面的一个估值**。这时两种走法都还没试过，不能拿这一个数比较它们。

**沿虚线再走一遍。** 棋盘程序在副本上走「炮2进4」。起点棋盘不动，当前棋盘更新，第一个着法位置填入「炮2进4」。同一个网络这次给红方的 35 种合法走法打分。比如接着试「炮二进二」，黑方又有 40 种合法走法，策略分最高的是「炮8进7」。现在已经模拟了黑、红、黑共 3 着，再把走完的棋路送入网络，读出黑方视角的估值 **−0.08797**。

其他棋路也这样计算。下表每行是一条完整棋路，最后一列来自图里紫色的输出。

| 黑方候选 | 红方应手 | 黑方再走 | 棋路估值 |
| --- | --- | --- | ---: |
| 炮8进7 | 炮二进二 | 炮8平6 | −0.03326 |
| 炮8进7 | 炮二进五 | 炮8平6 | **−0.08817** |
| 炮2进4 | 炮二进二 | 炮8进7 | **−0.08797** |
| 炮2进4 | 炮五进四 | 炮8进7 | −0.00679 |

**最后只下一着。** 每个首着都按对黑方最不利的应手计分，也就是表中加粗的较低值。`−0.08797 > −0.08817`，所以黑方实际走「炮2进4」。两者只差约 0.0002，这说明了程序如何选择，不能据此断定哪招棋更强。

<details>
<summary>沿总图核对每层尺寸、七个输出头和估值公式</summary>

[棋盘程序](branch.js)组装输入，[同一个模型](model.py)完成整张图里的计算。共 1,264,137 个可训练参数。下表省略批次，每个信息单元称为一行或一个 token。

| 沿着图读 | 尺寸和连接方式 |
| --- | --- |
| 棋盘 | 两个棋盘各 90 格。把同一格的起点棋子、当前棋子、行号和列号各映射到 128 维后相加，得到 `90 × 128`。 |
| 着法与历史 | 起点和 10 着各有 4 个历史数，包括位置是否有效、重复次数、未吃子着数和总着数。`44 → 11 × 4 → 11 × 128`。后 10 行与起格、落格、次序的向量相加，得到 `10 × 128`，未用位置补零。 |
| 汇总 | 行棋方、受将、合法着数的两种表示、重复次数、未吃子着数、总着数，共 `7 → 128`。加上起点历史，得到 `1 × 128`。 |
| 共享编码器 | 拼接后归一化，连续通过 6 层，每层输入输出都是 `101 × 128`。每层先归一化并做 4 头自注意力，每头 32 维，比较 `101 × 101` 对位置。再归一化并逐行做 `128 → 512 → 128` 的前馈变换，中间用 GELU。两步都把各自的输入加回来，最后再做一次归一化。 |
| 每招的特征 | 根据 `M` 个合法走法取起格和落格。各自从 128 维压到 32 维，再加上相对敌将的行列偏移各 4 维，合计每格 40 维。两格拼接后经全连接和 SiLU，`M × 80 → M × 96`。 |
| ① 策略、② 一步胜、③ 危险 | 每个头都读同一份走法特征，各做 `96 → 1`，再将三个分数通过 `3 → 1` 合并。 |
| ④ 吃子风险 | 棋盘每格 `128 → 16`，每招 `96 → 3 × 16`。点积得到 `M × 90 × 3`，落格另加 `96 → 3` 的修正。取己方各通道最高分与刚走棋子的三个分数，合成 6 维，经过 Sigmoid 和 `6 → 1` 后加到前三项的合并分上。 |
| ⑤ 胜和负 | 汇总行 `128 → 3`，用 Softmax 得到最终胜、和、负三种概率。 |
| ⑥ 终局、⑦ 排序 | 汇总行拼上 7 维状态，各自经 `135 → 64` 和 SiLU。终局头 `64 → 4` 后用 Softmax 得到未结束、已胜、已和、已负的概率。排序头 `64 → 1`。 |

最后三个头合成棋路估值，范围是 −1 到 +1。`w` 是模型学出的混合权重。比如开局时，「现在还没结束」和「最终红胜」可以同时是正确答案。

```text
未结束时的分数 = (1 − w) × (最终胜率 − 最终负率) + w × tanh(排序分)
棋路估值       = 已胜概率 − 已负概率 + 未结束概率 × 未结束时的分数
```

</details>

## 规则怎么学

**棋规负责判定。** [棋规程序](rules.cpp)生成合法走法，[对局逻辑](rules.js)处理着法历史与终局。将死和困毙都算负。单方长将判负，其他三次重复、连续 120 着未吃子或达到 320 着判和。长捉按简化的重复规则处理。

**训练负责学选择。** 模型从随机权重开始，只使用自己的对局和[训练搜索](search.js)。每轮先固定模型参数，让它同时执红、执黑下棋。搜索多次试走，给出值得走的着法和局面估值。[样本生成程序](training.js)还会从同一局面挑两个不同首着，分别尝试多种对手应手，留下可比较的棋路。下一轮用更新后的模型重新下棋。

**实战只比较展开的棋路。** 离线棋盘默认取 4 个候选，各推演 3 着，每次看对手 1 种应手。可以改成 2～10 个候选、1～10 着、1～3 种应手。己方后续每次只走策略分最高的一着。实战不运行训练用的蒙特卡洛树搜索。改变候选数、深度或应手数，可能改变最后的选择。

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

**为什么还要单独训练排序？** 如果训练搜索给出的目标是两招相差 1.00，而模型只让较好的那招领先 0.20，它虽然排对了顺序，仍然低估了差距。上面实测的两个候选最低分就很接近。训练时碰到普通配对，如果目标分差小于 0.15，就不强求模型把两招分出先后。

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

下面复现总图里的「炮八平五」。第一条使用与图中相同的设置，第二条把候选增加到 4 个、深度增加到 6 着。比较自己训练的模型时，追加 `--weights runs/first/weights.pt`。

```bash
python -B evaluate.py one --moves b2e2 --width 2 --depth 3 --replies 2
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
