# 数据说明

## 来源

| 数据集 | 用途 | 获取方式 | 许可证 |
|---|---|---|---|
| PneumoniaMNIST | 主实验（二分类，64×64） | `medmnist` 官方包自动下载 | 以 MedMNIST 官方数据卡为准 |
| DermaMNIST | P1 多分类扩展（可选） | `medmnist` 官方包自动下载 | 以 MedMNIST 官方数据卡为准 |

- MedMNIST v2 主页：<https://medmnist.com/>
- 数据卡与引用要求以官方发布为准；仓库只记录来源，不再分发原始数据。

## 目录约定

```text
data/
├── raw/          # 原始 .npz 文件，已加入 .gitignore，不提交
├── splits/       # train/calib 划分索引 json，提交
└── README.md
```

原始数据默认放在 `data/raw/`，或由 MedMNIST 包写入其缓存目录；两种位置都必须保持本地化，不进入 Git 历史。

## 划分规则

PneumoniaMNIST 官方提供 train / val / test 三段。本项目在此基础上再切一刀：

1. 官方 train 按类别分层切分为 **train 85% / calib 15%**，固定随机种子 `2026`。
2. 划分索引写入 `data/splits/pneumonia.json`，包含原始 train 索引到 `train` / `calib` 的映射。
3. 官方 val 只用于监控训练曲线，不参与模型选择。
4. 官方 test 只在方案冻结后评估一次，不用于调参、温度拟合或阈值选择。

## 预处理

- 统一缩放到 64×64（P1 可试 128）。
- 三种损失共用同一数据管道，仅做归一化，不做翻转、裁剪、旋转等几何增强。
- 归一化均值和标准差只在 train 上计算，写入配置；不得在 calib/val/test 上重算。
