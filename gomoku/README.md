# 五子棋 · 一步成五训练版

[离线试玩](web/gomoku-duel.html) · [第 260 轮权重](weights/immediate-260.pt) · [自博弈训练说明](training/selfplay/README.md)

模型从随机权重开始，在 16×16 棋盘上自博弈 260 轮，每轮 64 盘，共 16,640 盘。训练搜索检查双方下一手能否成五，并用蒙特卡洛树搜索的访问分布训练 CNN 的策略。试玩时每手计算一次网络分数，选择评分最高的空位。

本地运行目录 `runs/selfplay-immediate-from-zero/` 保存了 260 轮进度、第 260 轮棋谱和继续训练所需的检查点与样本。打开该目录的 `index.html` 可以查看训练回放。
