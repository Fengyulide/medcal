# MedCal

[![CI](https://github.com/Fengyulide/medcal/actions/workflows/ci.yml/badge.svg)](https://github.com/Fengyulide/medcal/actions/workflows/ci.yml)

MedCal 在 MedMNIST 上复现 **BSCE-GRA** 的梯度校准方法，并评估「低置信度转人工」的选择性预测风险。研究的核心不是准确率，而是**置信度是否可信**：如果 BSCE-GRA 的准确率与 CE 持平而 ECE 明显更低，这本身就是一次成功的复现。

课程实验包含 12 组训练，以及类别级校准、置信分数比较、配对 Bootstrap 和官方 PneumoniaMNIST-C 的 64×64 适配评估。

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
│   ├── experiments.md            # 实验记录与结果位置
│   ├── excellent_extensions.md   # 拓展实验与复现命令
│   ├── protocol.md               # 实验协议（冻结）
│   └── references.md             # 论文、数据与第三方代码
├── notebooks/                    # 探索性分析，不承载核心实现
├── results/
│   ├── raw/                      # 每次 run 一个目录
│   └── tables/                   # 主表、拓展实验结果与图表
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
├── pyproject.toml
└── requirements-experiment.txt
```

训练、评估与预测入口见 [`src/medcal/cli.py`](src/medcal/cli.py)，批量入口见 [`scripts/README.md`](scripts/README.md)。

## 环境要求

- Python 3.10 至 3.12，正式实验使用 Python 3.12.7。
- 正式实验使用 PyTorch 2.9.0、torchvision 0.24.0 和 CUDA 12.6。实际依赖版本见 [环境快照](requirements-experiment.txt)。
- 已验证的硬件：RTX 4060 Laptop 8 GB（项目建议 4–8 GB）

## 安装

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
python -m pip install --upgrade pip

# 正式实验使用 CUDA 12.6 轮子
python -m pip install -r requirements-experiment.txt --extra-index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-deps -e ".[dev]"
```

## 数据准备

在仓库根目录运行划分入口，由 MedMNIST 官方包下载数据到 `data/raw/`，使用固定种子生成分层划分。

```bash
python scripts/make_splits.py --config configs/base.yaml
```

划分索引位于 `data/splits/pneumonia.json`。数据来源、许可证与四段划分规则见 [`data/README.md`](data/README.md) 和 [`docs/protocol.md`](docs/protocol.md)。

## 快速开始

```bash
# 代码检查
ruff check .
ruff format --check .

# 单元测试
pytest -q
```

完整复现使用 GPU。在新解压副本中，先将随包提供的 `results/raw` 历史日志目录移到备份位置，再运行以下命令。批处理会检查已有运行目录是否带有完整检查点。

```bash
python scripts/run_matrix.py --matrix configs/matrix.yaml
python scripts/summarize_matrix.py --split test --out results/tables/test
python scripts/analyze_stage.py
```

## 实验协议（摘要）

- 官方 train 按类别分层切成 **train 85% / calib 15%**，固定种子 2026；官方 val 只监控曲线；官方 test 只在方案冻结后评估一次。
- 固定 100 epoch，**不做早停**；三种损失共享 AdamW、学习率 1e-3、weight decay 1e-4、cosine 调度、batch 128。
- 不做几何增强；归一化统计只在 train 上计算。
- 主表报 3 个种子的均值 ± 标准差；最优方法另做 1000 次 bootstrap 置信区间。
- 每个 run 保存 `config.yaml`、`env.txt`、`git_commit.txt`、`train_log.jsonl`、指标、预测和耗时。

完整协议见 [`docs/protocol.md`](docs/protocol.md)。

## 主要结果

主矩阵应生成 12 组训练和校准记录。主表、逐种子结果和曲线见 [测试集结果](results/tables/test)，消融、耗时和自定义扰动见 [附加分析](results/tables/analysis)。四项拓展的运行命令、官方数据来源及预期输出见 [优秀拓展实验](docs/excellent_extensions.md)。

## 开发与贡献

本项目为个人课程项目，作者：Fengyulide。仓库使用短生命周期分支和 Pull Request，提交信息采用 Conventional Commits。

生成式 AI 的使用范围与核验方式见课程报告附录。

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
