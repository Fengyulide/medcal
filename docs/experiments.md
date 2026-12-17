# 实验记录

主实验包含 CE、Focal、BSCE-GRA 和去停止梯度消融，各使用种子 0、1、2。实验矩阵位于 configs/matrix.yaml，每组运行的配置与日志位于 results/raw/。

| 结果 | 位置 |
|---|---|
| 干净测试集逐种子指标 | results/tables/test/per_seed.csv |
| 均值、标准差及固定覆盖率风险 | results/tables/test/summary.csv |
| 各类别误判、停止梯度消融、推理时间及自定义扰动 | results/tables/analysis/ |
| 官方扰动、类别级校准及置信分数比较 | results/tables/excellent_extensions/ |

正式实验统一用 FP32、批大小 128 和单进程数据加载。测试集评估使用第 100 轮检查点，温度和拒识阈值在校准集拟合。配对 Bootstrap 的比较对象及生成命令见[拓展实验](excellent_extensions.md)。
