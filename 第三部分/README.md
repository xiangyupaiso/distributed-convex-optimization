# 3G 分布式鲁棒回归

比较同一个主问题的两种求法。极点枚举（`C0`）为每个极点建立一条约束，紧凑求解（`C2`）直接表示组间权重的转移限制。两者共用加权岭回归和停止条件。

[查看报告结果](../结果/) · [查看实验日志](results/) · [准备数据](../数据/README.md)

| 报告位置 | 实验入口 | 日志与筛选条件 |
|---|---|---|
| 表 3.1、图 3.1 | [加州房价](3g_public_housing.py) | [3g_housing_p4.jsonl](results/systematic/3g_housing_p4.jsonl) 及同目录的 p1、p2。16 区，`delta` 为 0.10 和 0.25，各测 4 次 |
| 表 3.2、图 3.2 | [电影评分](3g.py) | 12 组用 [main-p4.jsonl](results/main-p4.jsonl) 及同目录的 p1、p2。4 组仅用四进程 [extra.jsonl](results/extra.jsonl)。均取 `delta=0.20`，各测 3 次 |
| 补充实验 | [等权合成数据](3g_vertex_phase.py) | [3g_phase_p4.jsonl](results/systematic/3g_phase_p4.jsonl)。48,000 条样本，48 维，12 组，`delta=0.25`，四进程各测 3 次 |

## 如何复核

电影评分日志每轮一行，按组数、方法、进程数和 `rep` 取最后一行。房价和合成数据每次运行只记末态。对 `solved` 的重复运行取 `seconds` 中位数，用单进程与四进程的中位数之比算加速比。`mv`、`calls`、`bytes` 分别记录矩阵向量乘次数、每进程集合通信次数与逻辑输入字节数。

电影评分的主问题用时取 `lp_s_rank0`。房价和合成数据先逐行相加 `vertex_enum_s + lp_build_s + lp_solve_s + sep_s`，再取中位数。两种计时都包含枚举极点的开销，单位为秒。

表 3.2 将主问题用时保留到 0.001 秒。直接用表中数字相减，4 组和 12 组的差分别为 1 ms 和 5.535 s。用日志中未舍入的中位数相减，分别约为 0.266 ms 和 5.536 s。

- 房价在半径 0.25 下有 160,512 个极点。枚举法超出 50,000 个的上限，记录 `vertex_budget_exceeded`，未求解线性规划。
- 合成实验中两法均在第 80 轮达到上限，记录 `outer_limit`。此时相对间隙约为 $2.38\times10^{-4}$，只能比较已用时间。

## 重新运行

在 Linux 环境安装[实验依赖](../实验/requirements.lock.txt)，准备 `实验/data/ml-1m.npz` 和 `第三部分/data/california_housing.csv`。以下命令从仓库根目录开始。合成实验和两项自检无需外部数据。

```bash
cd 第三部分
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python 3g.py check
python 3g_vertex_phase.py --mode check

for p in 1 2 4
do
  mpiexec -bind-to core -n "$p" python 3g_public_housing.py
  mpiexec -bind-to core -n "$p" python 3g.py main
done
mpiexec -bind-to core -n 4 python 3g.py extra
mpiexec -bind-to core -n 4 python 3g_vertex_phase.py
```

默认把新日志写入 `rerun/`，沿用 `results/` 的相对路径，遇到同名文件即停止。另存时可在 `3g.py main` 或 `3g.py extra` 后加输出路径，其他两个脚本使用 `--output`。房价数据可用 `--csv` 指定。正式运行保留原记录中两种方法的相对顺序，限时 60 秒，最多 80 轮，相对间隙阈值为 $10^{-5}$。
