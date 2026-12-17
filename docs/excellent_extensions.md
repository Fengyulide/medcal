# 项目 4 优秀拓展实验

课程指导书第 13 页列出 MedMNIST-C 分布偏移、置信分数比较、bootstrap 置信区间和类别级校准。四项实验复用 64×64 PneumoniaMNIST 上训练的四种损失和三个随机种子。

| 实验 | 实验设计 | 结果文件 |
|---|---|---|
| 类别级校准 | 对正常和肺炎分别计算一对其余 ECE 与 Brier，绘制 15 个等宽箱的可靠性图并保存各箱样本数。 | `classwise_per_seed.csv`、`classwise_bins.csv`、`classwise_reliability.pdf` |
| 置信分数比较 | 比较最大 softmax 概率（MSP）与到预测类别特征质心的负欧氏距离。从训练集拟合质心，在校准集确定阈值，在测试集比较 AURC 和风险–覆盖率曲线。 | `confidence_per_seed.csv`、`confidence_paired_bootstrap.csv`、`confidence_risk_coverage.pdf` |
| Bootstrap 置信区间 | 用同一批重采样索引比较两个模型，在每个训练种子上进行 1,000 次测试样本重采样并计算 95% 百分位区间。区间反映给定检查点的测试样本波动。 | `results/tables/test/bsce_vs_ce_s*/paired_bootstrap.csv`、`results/tables/analysis/detach_bootstrap.csv` |
| MedMNIST-C 分布偏移 | 使用官方 PneumoniaMNIST-C 的 13 种扰动及每种 5 档强度。官方干净对照与扰动数据统一从 224×224 抗混叠双线性缩放至 64×64。复用在干净校准集拟合的温度及阈值。 | `medmnist_c_per_seed.csv`、`medmnist_c_by_condition.csv`、`medmnist_c_by_severity.csv`、`medmnist_c_severity.pdf` |

未单列路径的文件位于 `results/tables/excellent_extensions/`。强度汇总先对同一种子的 13 种扰动取等权均值，再计算 3 个种子间的均值和样本标准差。干净对照也使用官方 224×224 原图经相同缩放处理。此前在原生 64×64 测试图像上生成的自定义扰动保留在原主实验结果中。

## 复现命令

在仓库根目录执行以下命令。需要主实验的 12 个检查点、校准记录、测试预测和数据划分，以及可用的 CUDA 环境。将[官方扰动压缩包](https://zenodo.org/records/11471504)和[官方 224×224 数据](https://zenodo.org/records/10519652)分别保存为 `data/raw/medmnist-c/pneumoniamnist.zip` 和 `data/raw/medmnist-c/pneumoniamnist_224.npz`。评估脚本校验两个下载文件的发布方 MD5。

```powershell
python scripts/analyze_excellent.py
0..2 | ForEach-Object {
    python scripts/analyze_predictions.py --baseline "results/raw/pneumonia_ce_s$_/scored_predictions_test.npz" --candidate "results/raw/pneumonia_bsce_s$_/scored_predictions_test.npz" --out "results/tables/test/bsce_vs_ce_s$_" --draws 1000
}
python scripts/evaluate_medmnist_c.py
python scripts/summarize_medmnist_c.py
```
