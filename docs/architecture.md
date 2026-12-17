# 代码结构

训练配置位于 `configs/`，数据划分索引位于 `data/splits/`。核心实现位于 `src/medcal/`。

| 模块 | 职责 |
|---|---|
| `config.py`、`data.py` | 读取配置、加载数据、划分训练集与校准集、归一化 |
| `models.py`、`losses.py`、`train.py` | 构建 ResNet-18、计算损失、训练并保存检查点 |
| `evaluate.py`、`metrics.py` | 拟合温度和阈值，计算分类、校准和风险–覆盖率指标 |
| `cli.py`、`utils.py` | 单次实验入口、随机种子和环境记录 |

`scripts/run_matrix.py` 依次训练并校准各组模型，`scripts/summarize_matrix.py` 汇总测试指标并生成图表。分析入口见[脚本说明](../scripts/README.md)。

每次运行在 `results/raw/<run_id>/` 下保存解析后的配置、训练日志、验证指标、校准参数、测试评估和计时。重新运行会生成供分析脚本使用的模型权重和逐样本预测。
