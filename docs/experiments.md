# 实验记录

每个 run 一行，字段与课程指导书 9.3 节一致。结果数字必须能追溯到 `results/raw/<run_id>/`。

| 实验编号 | 研究问题 | 唯一改动 | 环境与命令 | 结果 | 判断 |
|---|---|---|---|---|---|
| M1 | CE 基线在 seed 0 下是否正常收敛 | 无（基线） | TODO | TODO | TODO |
| M2 | 种子波动 | seed 1 | TODO | TODO | TODO |
| M3 | 种子波动 | seed 2 | TODO | TODO | TODO |
| M4 | Focal 与 CE 的校准差异 | 损失改为 Focal | TODO | TODO | TODO |
| M5 | 种子波动 | seed 1 | TODO | TODO | TODO |
| M6 | 种子波动 | seed 2 | TODO | TODO | TODO |
| M7 | BSCE-GRA 是否降低 ECE | 损失改为 BSCE-GRA | TODO | TODO | TODO |
| M8 | 种子波动 | seed 1 | TODO | TODO | TODO |
| M9 | 种子波动 | seed 2 | TODO | TODO | TODO |
| A1 | 去掉 stop-gradient 的影响 | `detach: false` | TODO | TODO | TODO |
| A2 | 种子波动 | seed 1 | TODO | TODO | TODO |
| A3 | 种子波动 | seed 2 | TODO | TODO | TODO |

## 记录规则

- 每次 run 保存解析后的完整配置、环境信息、git commit、训练日志、指标、预测和耗时。
- 失败或发散的 run 也要保留，并在“判断”列写明原因。
- 主表由 `scripts/aggregate.py` 从原始结果生成，禁止手抄。
