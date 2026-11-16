# 脚本目录

计划中的命令行入口，均在 `src/medcal/` 之上做薄封装：

| 脚本 | 作用 | 状态 |
|---|---|---|
| `make_splits.py` | 生成并校验 train/calib 划分索引 | Day 2 |
| `run_matrix.py` | 按 `configs/matrix.yaml` 批量运行，失败可续跑 | Day 3 |
| `aggregate.py` | 从 `results/raw/` 生成主表 CSV | Day 4 |
| `make_figures.py` | 从表格生成论文图 | Day 4 |

约定：

- 每个脚本支持 `--help`，参数不含绝对路径。
- 脚本失败时返回非零退出码，并打印可定位的错误信息。
- 不把训练逻辑写进脚本；脚本只负责编排与文件读写。
