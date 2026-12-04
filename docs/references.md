# 参考文献与第三方来源

## 主论文

1. Lin et al. *Uncertainty Weighted Gradients for Model Calibration.* CVPR 2025.
   - 官方代码：<https://github.com/Jinxu-Lin/BSCE-GRA>
   - 固定 commit：`659f0dcc0b30205a3cbfaec5f7fb0fd025c60de8`（2024-11-14）
   - 许可证：MIT（Copyright (c) 2020 Torr Vision Group）
   - 阅读快照位于仓库外 `D:\Work\DL\upstream\BSCE-GRA`，不提交
   - 重点阅读：Sec. 4、stop-gradient 实现、主结果表
   - 关键实现：`Losses/brier_score.py` 的 `BSCELossGra`，权重为
     `torch.norm(target_one_hot - pt, p=norm, dim=1) ** gamma`，并用
     `with torch.no_grad():` 实现 stop-gradient
   - 参数对应：本仓库 `alpha` = 上游 `norm` = 2.0，`beta` = 上游 `gamma` = 4.0
   - 已知差异：上游默认 `size_average=False`（对 batch 求和），本仓库取
     batch 均值；两者相差一个依赖批大小的常数因子，写论文时需注明

## 数据

2. Yang et al. *MedMNIST v2: A Large-Scale Lightweight Benchmark for 2D and 3D Biomedical Image Classification.* Scientific Data, 2023.
   - 数据主页：<https://medmnist.com/>
   - 代码：<https://github.com/MedMNIST/MedMNIST>
   - 使用前阅读对应子集的数据卡、许可证与引用要求

## 校准与选择性预测

3. Guo et al. *On Calibration of Modern Neural Networks.* ICML, 2017.
   - 温度缩放与可靠性图；代码：<https://github.com/gpleiss/temperature_scaling>
4. Traub et al. *Overcoming Common Flaws in the Evaluation of Selective Classification Systems.* NeurIPS, 2024.
   - Risk–Coverage、AURC 的评估口径
5. Geifman & El-Yaniv. *SelectiveNet: A Deep Neural Network with an Integrated Reject Option.* ICML, 2019.
   - 选择性预测的基础设定

## 数据集与代码使用边界

- 本仓库不分发原始数据，也不包含上游代码副本。
- 若移植 BSCE-GRA 的代码，必须在文件头或 `docs/` 中注明来源 URL、commit、许可证和修改内容。
- 课程报告只陈述公开基准上的算法实验结果，不写临床诊断结论。
