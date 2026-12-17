# 脚本目录

从仓库根目录执行。主实验与环境准备见 [项目 README](../README.md)，拓展命令见 [优秀拓展实验](../docs/excellent_extensions.md)。

| 脚本 | 作用 |
|---|---|
| `make_splits.py` | 下载数据并生成 train/calib 划分索引 |
| `run_matrix.py` | 批量训练和校准，跳过已验证的完整运行 |
| `summarize_matrix.py` | 评估模型并生成主表与曲线 |
| `analyze_stage.py` | 统计误判、消融、推理时间与自定义扰动 |
| `analyze_predictions.py` | 比较配对预测并估计 Bootstrap 区间 |
| `analyze_excellent.py` | 类别级校准与置信分数比较 |
| `evaluate_medmnist_c.py` | 评估官方 PneumoniaMNIST-C 扰动 |
| `summarize_medmnist_c.py` | 核验并汇总官方扰动指标 |

约定：

- 带命令行参数的脚本支持 `--help`。默认路径相对于仓库根目录。
- 脚本失败时返回非零退出码，并打印可定位的错误信息。
- 不把训练逻辑写进脚本；脚本只负责编排与文件读写。
