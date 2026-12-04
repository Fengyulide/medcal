# 论文结构卡（Day 1 交付物）

> 读完论文后填写，禁止直接复制摘要。所有 `TODO` 必须由作者本人核对论文后补全。

## 1. 基本信息

| 字段 | 内容 |
|---|---|
| 标题 | Uncertainty Weighted Gradients for Model Calibration |
| 作者 | TODO |
| 发表 | CVPR 2025 |
| 论文链接 | TODO |
| 官方代码 | <https://github.com/Jinxu-Lin/BSCE-GRA> |
| 固定 commit | `659f0dcc0b30205a3cbfaec5f7fb0fd025c60de8`（2024-11-14） |
| 许可证 | MIT（Copyright (c) 2020 Torr Vision Group） |

## 2. 问题

- 论文要解决的核心问题：TODO（一句话）
- 为什么现有校准方法不够：TODO
- 与温度缩放、标签平滑、Focal Loss 的关系：TODO

## 3. 方法

### 3.1 广义 Brier 不确定性

```text
ugBS(p, y) = ( sum_c |p_c - y_c|^alpha )^(beta / alpha)
```

- `alpha`、`beta` 的论文取值：norm `p = 2`，指数 `gamma = 4`；对应本仓库
  `alpha = 2.0`、`beta = 4.0`（上游参数名为 `norm` 与 `gamma`）
- 特定取值如何退化为经典 Brier Score：当 `alpha = 2`、`beta = 2` 时，
  `ugBS(p, y) = ||p - y||_2^2 = sum_c (p_c - y_c)^2`

### 3.2 BSCE-GRA

```text
L_BSCE-GRA = mean( stopgrad(ugBS(p, y)) * CE(z, y) )
```

- stop-gradient 的作用：把每个样本的权重当作常数，梯度只经过 CE 项回传
- 若不对权重 detach，梯度会多出哪一项：`CE(z, y) * d ugBS(p, y) / dz`，
  即同时把加权函数本身当作优化目标
- 实现中最容易错的三处：`detach` 位置、`pow`/`sum` 顺序、`eps` 放在开方之前

## 4. 实验设置（论文原设置）

| 项目 | 论文设置 | 本课程设置 |
|---|---|---|
| 数据 | TODO | PneumoniaMNIST 64×64 |
| 模型 | TODO | ResNet-18 |
| 训练轮数 | TODO | 固定 100 epoch，无早停 |
| 优化器/学习率 | TODO | AdamW / 1e-3 |
| 种子 | TODO | 0, 1, 2 |
| 校准集 | TODO | 官方 train 的 15% |

## 5. 主结果

| 方法 | 准确率 | ECE | NLL | Brier |
|---|---|---|---|---|
| CE | TODO | TODO | TODO | TODO |
| Focal | TODO | TODO | TODO | TODO |
| BSCE-GRA | TODO | TODO | TODO | TODO |

## 6. 可检验假设与成功判据

| 假设 | 可检验形式 | 成功判据 |
|---|---|---|
| H1 | BSCE-GRA 相对 CE 的 AUROC 下降不超过种子波动，同时 ECE 下降 | 3 种子均值上 ECE 更低，AUROC 差异在 ±1 个标准差内 |
| H2 | 温度缩放前后 NLL/ECE 均改善，且只使用 calib 集拟合 T | 测试集 ECE 进一步下降；T 的拟合过程不接触 test |
| H3 | 全局 ECE 更低的方法不一定 AURC 更低 | 同时报告 Risk–Coverage 与 80/90/100% 覆盖率风险 |

## 7. 局限与本课程缩减

- TODO：论文局限
- 本课程：单一二分类数据集、64×64、固定预算、无几何增强、无临床验证；
  损失取 batch 均值，上游默认对 batch 求和
- 结论措辞：只写“在该公开基准上的表现”，不写“可用于诊断”
