# 架构与模块职责

## 流水线

```text
configs/*.yaml
      |
      v
  config.py ──> data.py ──> models.py ──> train.py ──> calibrate.py
                   |                          |              |
                   |                          v              v
                   |                    results/raw/<run>  metrics.py
                   |                          |              |
                   +---- splits/*.json --------+              v
                                                    selective.py / plots.py
                                                             |
                                                             v
                                              scripts/aggregate.py -> results/tables
```

## 目录职责

| 路径 | 职责 | 状态 |
|---|---|---|
| `src/medcal/config.py` | 读取 YAML，解析 `_base_` 继承，深度合并 | 已实现 |
| `src/medcal/utils.py` | 随机种子、环境信息、git commit | 已实现 |
| `src/medcal/losses.py` | ugBS、Focal、BSCE-GRA（含 detach 开关） | 已实现 |
| `src/medcal/metrics.py` | Acc、AUROC、Macro-F1、NLL、Brier、ECE、Risk–Coverage、AURC | 已实现 |
| `src/medcal/data.py` | MedMNIST 加载、分层 train/calib 划分、归一化 | 计划 Day 2 |
| `src/medcal/models.py` | ResNet-18（64×64 适配）、小 CNN 容量对照 | 计划 Day 2–3 |
| `src/medcal/train.py` | 固定预算训练循环、日志、checkpoint、环境记录 | 计划 Day 2 |
| `src/medcal/calibrate.py` | 温度缩放（LBFGS 优化 log T） | 计划 Day 3 |
| `src/medcal/selective.py` | 阈值选择、覆盖率–风险汇总 | 计划 Day 3 |
| `src/medcal/corruptions.py` | 5 种损坏 × 3 强度，仅推理 | 计划 Day 5 |
| `src/medcal/plots.py` | 可靠性图、Risk–Coverage、训练曲线、消融图 | 计划 Day 4 |
| `src/medcal/cli.py` | `train` / `evaluate` / `calibrate` 子命令 | 计划 Day 3 |
| `scripts/make_splits.py` | 生成并校验划分索引 | 计划 Day 2 |
| `scripts/run_matrix.py` | 批量运行 12 个 P0 run，支持失败续跑 | 计划 Day 3 |
| `scripts/aggregate.py` | 原始结果 → 主表 CSV | 计划 Day 4 |
| `scripts/make_figures.py` | 表格 → 论文图 | 计划 Day 4 |

## 单次 run 目录

```text
results/raw/pneumonia_bsce_s0/
├── config.yaml          # 解析后的完整配置
├── env.txt              # Python / torch / CUDA / GPU / 驱动
├── git_commit.txt
├── train_log.jsonl      # 每 epoch 一行
├── metrics_val.json
├── metrics_test.json
├── predictions_test.npz # probs, labels
├── calibration.json     # T 与拟合前后 NLL
└── timing.json          # 训练时长、延迟、显存峰值
```

模型权重（`*.pt` / `*.pth` / `*.ckpt`）被 `.gitignore` 排除；轻量日志、配置、指标和预测小文件随结果保留。

## 边界

- Notebook 只做探索与展示，核心逻辑必须放在 `src/medcal/`。
- 训练、验证、测试、校准职责分离；test 只在方案冻结后使用。
- 所有主表由脚本从原始结果生成，禁止手工抄写数字。
