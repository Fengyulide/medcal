# MedCal

[![CI](https://github.com/Fengyulide/medcal/actions/workflows/ci.yml/badge.svg)](https://github.com/Fengyulide/medcal/actions/workflows/ci.yml)

MedCal 在 MedMNIST 上复现 **BSCE-GRA** 的梯度校准方法，并评估「低置信度转人工」的选择性预测风险。研究的核心不是准确率，而是**置信度是否可信**：如果 BSCE-GRA 的准确率与 CE 持平而 ECE 明显更低，这本身就是一次成功的复现。

> 当前状态：Day 1 脚手架。配置加载、随机种子、BSCE-GRA/Focal 损失和核心指标已实现；数据管道、训练入口、校准与绘图会在 Day 2–3 补齐。

## 研究问题与假设

- **H1**：BSCE-GRA 在不显著牺牲 AUROC/准确率的前提下，改善 ECE、NLL 或 Brier Score。
- **H2**：训练期校准与后处理温度缩放互补，但温度只能在 calib 集上拟合，不能用测试集。
- **H3**：更好的全局 ECE 不一定带来更优的选择性风险，必须同时报告 Risk–Coverage 曲线。

三条假设的可检验形式、成功判据和数据划分见 [`docs/protocol.md`](docs/protocol.md)。

## 方法概述

1. 在 PneumoniaMNIST（64×64 二分类）上训练 ResNet-18，对比 CE、Focal、BSCE-GRA 三种损失。
2. BSCE-GRA 用广义 Brier 不确定性 `ugBS(p, y)` 给交叉熵加权，并对权重做 **stop-gradient**：

   ```text
   L_BSCE-GRA = mean( stopgrad(ugBS(p, y)) * CE(z, y) )
   ```

3. 在独立 calib 集上拟合温度 `T`，再在 test 集上评估 Acc、AUROC、Macro-F1、ECE、NLL、Brier 和 Risk–Coverage。
4. 关键消融：去掉 stop-gradient，其余设置完全不变；用梯度测试证明两种实现确实不同。

## 仓库结构

```text
medcal/
├── .github/
│   ├── workflows/ci.yml          # ruff + pytest，不跑训练
│   └── PULL_REQUEST_TEMPLATE.md
├── configs/                      # base + 三种损失 + detach 消融 + 主矩阵
├── data/
│   ├── README.md                 # 数据来源、许可、划分说明
│   ├── raw/                      # 原始数据，gitignore
│   └── splits/                   # 划分索引 json，提交
├── docs/
│   ├── architecture.md           # 流水线与模块职责
│   ├── experiments.md            # 实验记录模板
│   ├── paper_card.md             # 一页论文结构卡
│   ├── protocol.md               # 实验协议（冻结）
│   └── references.md             # 论文、数据与第三方代码
├── notebooks/                    # 探索性分析，不承载核心实现
├── paper/                        # 报告与图表
├── results/
│   ├── raw/                      # 每次 run 一个目录
│   └── tables/                   # 由 aggregate.py 生成的主表
├── scripts/                      # 数据、批量运行、汇总与绘图入口
├── src/medcal/
│   ├── __init__.py
│   ├── config.py                 # YAML 配置与 _base_ 继承
│   ├── losses.py                 # Focal、BSCE-GRA、ugBS
│   ├── metrics.py                # Acc/AUROC/F1/NLL/Brier/ECE/Risk-Coverage
│   └── utils.py                  # 种子、环境信息、git commit
├── tests/
│   ├── unit/
│   └── integration/
├── .gitignore
├── LICENSE
├── README.md
└── pyproject.toml
```

尚未实现的模块（`cli.py`、`data.py`、`models.py`、`train.py`、`calibrate.py`、`selective.py`、`corruptions.py`、`plots.py`）已列在 [`docs/architecture.md`](docs/architecture.md) 的路线图中，不提交空壳实现。

## 环境要求

- Python 3.10 或 3.11
- PyTorch 2.x + torchvision
- CUDA 11.8 / 12.x（GPU 模式）
- 已验证的硬件：RTX 4060 Laptop 8 GB（项目建议 4–8 GB）

## 安装

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
python -m pip install --upgrade pip

# 按 pytorch.org 选择与本机驱动匹配的 CUDA 轮子；下面以 cu128 为例
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

python -m pip install -e ".[dev]"
```

## 数据准备

PneumoniaMNIST 由 MedMNIST 官方包提供，原始文件不进入 Git：

```bash
python -c "from medmnist import PneumoniaMNIST; PneumoniaMNIST(split='train', download=True, size=64)"
```

正式的数据下载、train/calib 分层划分脚本在 Day 2 提供，划分索引将写入 `data/splits/pneumonia.json`。数据来源、许可证与四段划分规则见 [`data/README.md`](data/README.md) 和 [`docs/protocol.md`](docs/protocol.md)。

## 快速开始

```bash
# 代码检查
ruff check .
ruff format --check .

# 单元测试
pytest -q
```

训练、校准、评估命令在入口实现后补充：

```bash
python -m medcal.cli train --config configs/pneumonia_bsce.yaml --seed 0
python -m medcal.cli calibrate --run results/raw/pneumonia_bsce_s0
python -m medcal.cli evaluate --run results/raw/pneumonia_bsce_s0 --split test
```

## 实验协议（摘要）

- 官方 train 按类别分层切成 **train 85% / calib 15%**，固定种子 2026；官方 val 只监控曲线；官方 test 只在方案冻结后评估一次。
- 固定 100 epoch，**不做早停**；三种损失共享 AdamW、学习率 1e-3、weight decay 1e-4、cosine 调度、batch 128。
- 不做几何增强；归一化统计只在 train 上计算。
- 主表报 3 个种子的均值 ± 标准差；最优方法另做 1000 次 bootstrap 置信区间。
- 每个 run 保存 `config.yaml`、`env.txt`、`git_commit.txt`、`train_log.jsonl`、指标、预测和耗时。

完整协议见 [`docs/protocol.md`](docs/protocol.md)。

## 主要结果

待主矩阵完成后由 `scripts/aggregate.py` 从原始结果生成，不手工抄写数字。

## 开发与贡献

本项目为个人课程项目，作者：Fengyulide。仓库使用短生命周期分支和 Pull Request，提交信息采用 Conventional Commits。

**生成式 AI 使用**：仓库脚手架由 AI 辅助生成；提交者需逐行理解、运行测试并在最终报告中说明 AI 的使用范围与人工核验方式。

## 数据与第三方代码来源

- 主论文：Lin et al. *Uncertainty Weighted Gradients for Model Calibration*. CVPR 2025。
- 官方代码：<https://github.com/Jinxu-Lin/BSCE-GRA>（移植前核对许可证，并在文件头或文档中注明来源与 commit）。
- 数据：MedMNIST v2，见 <https://medmnist.com/>；许可证与引用要求以官方数据卡为准。
- 完整文献列表见 [`docs/references.md`](docs/references.md)。

当前仓库不包含上游代码或数据副本。

## 已知限制

- 课程规模设置：PneumoniaMNIST 64×64、ResNet-18、100 epoch，绝对指标不可与论文的完整设置直接比较。
- 单一数据集、无几何增强、无外部临床验证；结论只适用于公开基准上的算法实验。
- 不使用测试集进行调参、温度拟合、阈值选择或早停。

## 许可证

本项目原创代码使用 MIT License，见 [`LICENSE`](LICENSE)。第三方代码与数据保留其各自许可证。
