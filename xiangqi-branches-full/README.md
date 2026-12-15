# 分支象棋 · 完整版

[训练进度和 loss](progress.html) · [最新离线棋盘](latest/board.html) · [逐轮数据](selfplay/loss.csv) · [当前权重](latest/weights.pt) · [第 60 轮复测](selfplay/evaluation/round-0060.md)

训练从随机初始化开始，唯一的数据来源是本模型自己的自博弈与训练搜索。训练不接受预训练权重、棋谱文件或外部引擎。默认种子为 `12149011`。恢复只读本实验同版本、同种子的检查点。棋盘用本地 ONNX Runtime Web 执行模型，合法走法、走子、历史和终局裁定来自本目录的 `rules.cpp` 和 `rules.js`。

## 训练页和对弈

进度页训练时每 4 秒刷新。每轮先并行走完 48 局，按已结束的局数和模型评估批次显示自博弈进度，再进行 600 次参数更新。更新期间每 8 步显示本轮累计平均损失。曲线和近 10 轮统计只使用已经完成的轮次。首轮更新前损失留空。曲线下方展示总 loss 公式及各分项权重、加权贡献。计算时使用未舍入的值。按轮数训练时，进度条显示本次完成的整轮数，达到目标轮次后保存快照并停止。按时间训练时，到时会完成当轮、保存检查点并导出权重。

首轮发布后可直接打开 `latest/board.html`。同目录的 `weights.js` 包含模型、轮次和校验摘要。每次 AI 开始推演前检查最新完整轮次，对弈中能切换新权重。导出的棋谱记录每着使用的实际版本和候选分支。便携单文件版需手动再次导出才能更新。

实战默认比较 4 个候选，每个推演 3 着，每次考虑 1 种对手应手。可选 2～10 个首着、1～10 着推演、1～3 种对手应手。双方各走一次算两着。每个候选取所有展开棋路中的最低模型分数，AI 选择其中最高的候选。设置很大时，单个候选最多会展开 243 条棋路。棋盘显示实际分支及终点估值。实战不运行蒙特卡洛搜索，不用子力打分或强行覆盖模型评分。

## 网络

`model.py` 使用 PyTorch 官方 `TransformerEncoder`。默认 6 层、隐藏维 128、4 个注意力头、前馈维度 512，共 1,264,137 个参数。每次输入包含下列 101 个 token。

- 90 个棋盘位置分别编码起点棋盘和当前模拟棋盘上的棋子，并叠加行列位置向量。
- 10 个着法位置编码来源格、目标格、着数顺序和每一步的历史。空位补齐。根局面与 10 个后续局面的历史共 44 维。1～10 着的完整推演始终保留初始棋盘，只有训练搜索继续深入时才移动窗口。
- 1 个汇总位置编码行棋方、受将、合法着数及变换、重复次数、未吃子着数和当前总着数。终局答案不作为输入。

共享编码器接七个头。策略、一步胜、危险着法和吃子风险预测共同参与合法着法的策略分数。胜和负、终局分类和候选排序给出棋路估值。未终局时，胜负概率差和排序头的评分按模型学习的权重混合。终局的已胜、已和、已负及未结束概率由模型输出。所有分值统一换算到本次行棋方视角。

### 吃子风险预测

训练时对每个合法候选落子，枚举对手下一着的合法吃法。对每个被吃的己方棋子，枚举己方下一着能否合法吃掉刚刚落到该格的对手棋子。牵制、自将和终局都按棋规处理。每个候选的每个己方棋子有三个独立标签。

- 是否存在吃掉这枚子的走法。
- 是否存在一种吃法，己方可立即回吃。
- 是否存在一种吃法，己方无法立即回吃。

例如炮八平五后，黑方走炮8进7，红方可以车一平二吃炮，黑方无法立刻吃回这辆车。若两个攻击者吃同一棋子，只有一种吃法允许回吃，后两项都为真。原本未移动、因让开线路而暴露的棋子同样参与监督。起点视角转换和左右镜像会同步变换标签位置。

对每个候选，模型把三个通道在己方棋子上的最大预测分和所走棋子的三个预测分交给可学习的线性层。该层权重从零开始，由自博弈学习对策略的影响。没有预设扣分或子力价值。实战只用模型预测，离线棋盘不含生成吃子风险标签的代码。训练按每个通道的正负例分别取平均，分数不视为已校准的概率。

## 训练内容

| 项目 | 已实现的方式 |
| --- | --- |
| 终局和一步杀 | 自博弈终局、搜索证明、每个合法首着的即时结果与对方下一着反杀标签 |
| 候选排序 | 同一起点两个候选分组训练，明确胜负的分支优先，较小的普通分差不强制排序 |
| 策略与搜索输入 | `branch.js` 和 `training.js` 共用相同的起点、10 着窗口、合法着顺序、历史和颜色变换 |
| 训练搜索 | 常规根局面 160 次模拟，后续分支每局面 64 次。受将或发现反杀时分别提高到 256 和 128。已证明胜负时提前结束。初期访问覆盖低概率动作 |
| 错误优先重放 | 每批 96 条普通样本中优先抽取 24 条关键样本，另取 16 对分支。有足够样本时 8 对优先来自战术局面或模型失误 |
| 多应手与多深度 | 采样 1～10 着。训练配对在第一次对方应手处展开 2～3 个候选，较长分支再抽取一个后续应手点展开。对一组应手的最低分及最危险棋路直接监督。每轮 12 局在前 8 着后由一方按多种实际棋盘设置落子，红黑各 6 局 |
| 空间与规模 | 90 格独立编码，6 层共享注意力，百万级参数 |

**危险着法**指自己走完立即判负，或对手下一着至少有一种走法可以获胜。检查过且不存在上述风险的走法为阴性。未知标签不参与危险损失。单纯掉子、亏子和需要更长时间才发生的威胁由自博弈估值与分支训练学习。例子是炮八平五后黑炮8进7吃马，车一平二可以吃炮，但红方没有立即获胜的应手。

总损失为策略交叉熵、估值均方误差、0.5 × 候选分差、0.6 × 排序、0.5 × 最不利应手、0.7 × 终局、0.15 × 一步胜、0.15 × 危险、0.2 × 胜和负分类和 0.1 × 吃子风险损失之和。自博弈局面每轮都在变化，应配合同题测试与相同开局换色对局评估棋力。

## 运行

命令在本目录执行，工作区可以用 `../.venv/bin/python`。独立安装时准备 PyTorch 和 Node.js，运行 `python -m pip install -r requirements-export.txt` 及 `npm ci`。已包含棋规 WASM。如需重编，使用支持 WebAssembly 的 Clang 和 wasm-ld 或设置 `ZIG` 后执行 `bash build_rules.sh`。

```bash
# 用空目录进行全新的实验
python -B train.py --out runs/new --device cuda --minutes 60 --live-board runs/new/latest/board.html
# 主实验续训，目标时间是累计训练分钟数
python -B train.py --out selfplay --device cuda --minutes 120 --resume
# 新实验按轮数训练。中断后加 --resume，目标轮数仍为 10
python -B train.py --out runs/ten-rounds --device cuda --rounds 10 --live-board runs/ten-rounds/latest/board.html
# 导出可单独复制的固定权重棋盘
python -B export.py --weights latest/weights.pt --output selfplay/board.html --standalone
# 检查炮八平五之后的实际选择
python -B evaluate.py one --moves b2e2 --width 4 --depth 6 --replies 2
```

仓库附带第 60 轮发布权重、进度和复测资料。`selfplay/checkpoint.pt` 包含优化器和经验池，由本地训练生成。使用 `--resume` 前需要对应实验的检查点。

## 验证

```bash
node --test tests/*.test.js
python -B -m unittest discover -s tests -p 'test_*.py'
python -B evaluate.py examples --pairs 48 --seed 710731 --out selfplay/evaluation/onnx-examples.json
node tests/check_graph.js
# 用 Playwright 和本地 Chrome 校验实际发布文件、断网走棋、分支和对弈中切换权重（需至少两轮）
python -B tests/check_board.py --published latest --chrome /usr/bin/google-chrome --earlier selfplay/snapshots/round-0001.pt
# 另行生成留给评测的自博弈对局，不回流训练
python -B evaluate.py sample-games --weights selfplay/snapshots/round-0001.pt --pairs 48 --seed 64009 --device cuda --out selfplay/evaluation/holdout.json
python -B tests/check_capture.py --corpus selfplay/evaluation/holdout.json --weights selfplay/snapshots/round-0001.pt latest/weights.pt --out selfplay/evaluation/capture.json
node tests/defense_set.js selfplay/evaluation/holdout.json selfplay/evaluation/defense-set.json
node tests/forcing_set.js selfplay/evaluation/holdout.json selfplay/evaluation/forced-set.json
python -B evaluate.py tactics --corpus selfplay/evaluation/holdout.json
python -B evaluate.py defense --corpus selfplay/evaluation/defense-set.json
python -B evaluate.py forced --corpus selfplay/evaluation/forced-set.json
# 完整版内部的不同轮次换色复测
python -B evaluate.py arena --weights latest/weights.pt --opponent selfplay/snapshots/round-0001.pt --pairs 64 --seed 14122026
```

一步胜题包含将死和困毙。防守题仅保留既有安全着法又有危险着法的局面。三着强制制胜题排除一步已能赢的局面，逐一验证所有合法防守后都能立即取胜，同时统计选对第一着和实际应对每种防守的成功数。棋规采用单方长将判负，其他三次重复、连续 120 着未吃子或达到 320 着判和，长捉采用简化重复判定。
