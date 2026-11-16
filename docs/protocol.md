# 实验协议（冻结）

本文件是项目 4 的实验协议。任何偏离都要记录在 `docs/experiments.md`，不能悄悄改配置后当作原设置。

## 1. 数据与四段划分

| 集合 | 来源 | 用途 |
|---|---|---|
| train | 官方 train 的 85% | 拟合模型参数 |
| calib | 官方 train 的 15% | 拟合温度 T、选择阈值 |
| val | 官方 val | 监控训练曲线，不参与任何选择 |
| test | 官方 test | 方案冻结后评估一次 |

- 分层切分，固定种子 `2026`。
- 索引写入 `data/splits/pneumonia.json`，提交到仓库。
- 测试集不参与调参、早停、温度拟合或阈值选择。

## 2. 训练预算

- 固定 **100 epoch**，不做早停。
- 三种损失共用同一优化器、学习率、调度器、批大小和数据管道。
- 不为任何一种损失单独调参；若某次训练发散，记录为失败案例，不换配置重跑后冒充原设置。

## 3. 超参数

| 项目 | 取值 |
|---|---|
| 优化器 | AdamW |
| 学习率 | 1e-3 |
| weight decay | 1e-4 |
| 调度器 | cosine |
| batch size | 128 |
| Focal | gamma = 2，alpha = 1（不做类别加权） |
| BSCE-GRA | alpha、beta 按论文设置，核对后写入 config |
| 归一化 | 只用 train 统计量 |

## 4. 数据增强

不做几何增强。胸片左右不对称，水平翻转会改变解剖语义。三种损失统一只做归一化；这一取舍写进论文局限。

## 5. 种子与确定性

- 主实验使用种子 0、1、2。
- `seed_everything(seed)` 覆盖 Python、NumPy、PyTorch、CUDA，并设置 `torch.use_deterministic_algorithms(True, warn_only=True)`。
- 每个 run 记录 Python、torch、CUDA、驱动、GPU 型号和 git commit。
- 三个种子必须真正影响初始化、数据顺序和 dropout，不能只改一个不参与训练的随机数。

## 6. 统计口径

- 主表报 3 个种子的均值 ± 标准差。
- 对最优方法在 test 上做 1000 次 bootstrap，报 ECE 与准确率的 95% 置信区间。
- 区分两种不确定性：
  - 种子方差：换初始化重训带来的波动。
  - 采样方差：bootstrap 换测试样本带来的波动。
- 不以单次最好运行代表方法性能。

## 7. 主实验矩阵（P0）

| 编号 | 损失 | 模型 | 分辨率 | 种子 |
|---|---|---|---|---|
| M1–M3 | CE | ResNet-18 | 64 | 0, 1, 2 |
| M4–M6 | Focal | ResNet-18 | 64 | 0, 1, 2 |
| M7–M9 | BSCE-GRA | ResNet-18 | 64 | 0, 1, 2 |
| A1–A3 | BSCE-GRA 无 stop-grad | ResNet-18 | 64 | 0, 1, 2 |

## 8. 评估指标

- 性能：Accuracy、AUROC、Macro-F1。
- 校准：NLL、Brier、ECE（15 bins）、可靠性图（同时报告每箱样本数）。
- 选择性预测：Risk–Coverage 曲线、AURC、80%/90%/100% 覆盖率处的风险。
- 效率：参数量、batch-1 延迟、峰值显存、训练墙钟时间。
