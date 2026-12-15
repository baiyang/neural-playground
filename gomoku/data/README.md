# 棋盘数据

每个 NPZ 都包含两组一一对应的数组。第 i 个 boards 是落子前的棋盘，第 i 个 moves 是本手的监督标签。所有棋盘均为 8×8。

| 文件 | 样本数 | 来源和用途 |
|---|---:|---|
| [train/baseline_tactics.npz](train/baseline_tactics.npz) | 1,536 | 初始训练题，一半是一步获胜，一半是一步必挡。按原生成器、种子 42 和原顺序导出 |
| [train/teacher_games.npz](train/teacher_games.npz) | 9,402 | 整盘经验版独用。768 盘教师对局提供 13,326 个局面，筛除重复与旧数据重合后保留的局面。标签是教师首选 |
| [train/extra_tactics.npz](train/extra_tactics.npz) | 9,402 | 只补战术题版独用的额外战术题 |
| [train/shared_tactics.npz](train/shared_tactics.npz) | 3,134 | 两条续训分支共用的战术题 |
| [test/baseline_tactics.npz](test/baseline_tactics.npz) | 384 | 独立战术题，进攻、防守各 192 道，与初训同时按原顺序导出 |
| [test/teacher_games.npz](test/teacher_games.npz) | 1,556 | 另取 128 盘教师对局，留下独立局面，测试学生对教师首选的命中数 |
| [test/openings.json](test/openings.json) | 96 种开局 | 每项是黑白交替的着手编号列表，长度 3、4、5 各 32 种。每种开局交换先后手，用于整盘胜负测试 |

两个续训分支都使用 12,536 个位置。只补战术题版按顺序拼接 extra_tactics 和 shared_tactics；整盘经验版拼接 teacher_games 和 shared_tactics。初始战术题按精确摆子排重；后续生成对局及补充样本时，会进一步将旋转或镜像得到的同一摆子归为一类并忽略上一手位置。测试局面仅用于评测。

## 读一个训练样本

在 `gomoku/` 目录运行下面的 Python 代码。

```python
import numpy as np

with np.load("data/train/teacher_games.npz", allow_pickle=False) as data:
    x = data["boards"][0]       # uint8, [3, 8, 8]
    move = int(data["moves"][0])
    print("我方棋子平面", x[0], sep="\n")
    print("对方棋子平面", x[1], sep="\n")
    print("上一手位置", x[2], sep="\n")
    row, col = divmod(move, 8)
    print("教师首选落点", "ABCDEFGH"[col] + str(row + 1))
```

boards 的完整形状是 [样本数, 3, 8, 8]，1 表示该处有标记，0 表示无标记。我方始终是轮到下棋的一方。moves 是长度等于样本数的整数数组，落点按行编号 0～63，从 A1 到 H8。两个 baseline_tactics 文件还提供布尔数组 attack，True 是进攻题，False 是防守题。opening JSON 使用相同编号。
