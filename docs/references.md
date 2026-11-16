# 参考文献与第三方来源

## 主论文

1. Lin et al. *Uncertainty Weighted Gradients for Model Calibration.* CVPR 2025.
   - 官方代码：<https://github.com/Jinxu-Lin/BSCE-GRA>
   - 重点阅读：Sec. 4、stop-gradient 实现、主结果表
   - 移植代码前核对许可证，并记录 commit 与修改内容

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
