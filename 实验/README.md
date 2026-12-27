# 1K 和 2G 的实验与复核

[1K 汇总](../结果/1K.csv) · [2G 汇总](../结果/2G.csv) · [数据准备](../数据/README.md) · [3G](../第三部分/README.md)

## 1K 块交替最小化

[电影评分求解器](ridge.py)与[分组岭回归求解器](als_general.py)都比较普通交替 A0 和联合校正 A2。航班只校正截距与飞机偏置，电影评分同时校正各类用户系数与电影偏置。

| 位置 | 设置 | 记录 |
|---|---|---|
| 表 1.1、图 1.1 | [纽约航班](1k_public_flights.py)，λ 为 10，原始值与去均值各测 5 次。单、双进程仅保留去均值结果 | [四进程末态](results/systematic/1k_flights_p4.jsonl) · [去均值轨迹](results/systematic/1k_flights_trace_p4.jsonl) |
| 表 1.2、图 1.2 | [电影评分](1k.py)，1M 保留 1、2、4 进程，100K 和 32M 只保留 4 进程 | [100K](results/small-p4.jsonl) · [1M](results/million-p4.jsonl) · [32M](results/ml-32m-cpu.jsonl) |
| 外部对照 | 仅在 1M 四进程下用预条件共轭梯度法 A3 解舒尔补方程 | [筛选 A3 的三个末态](results/million-p4.jsonl) |
| 补充实验 | [合成数据](1k_coupling_regime.py)，8,192 组，γ 为 0.96，λ 为 0.08 或 8 | [四进程记录](results/systematic/1k_regime_p4.jsonl) |

## 2G 非线性凸约束优化

[电影评分](phr.py)与[稠密数据](qcqp_general.py)使用三种内层求解方法。B0 同时更新模型和上界，B1 直接求出上界，B2 在 B1 的基础上缓存回溯所需的系数。

| 位置 | 设置 | 记录 |
|---|---|---|
| 表 2.1、图 2.1 | [超导材料](2g_public_superconduct.py)，8 组，λ/N 为 0.5，ρ 为 2 | [四进程末态](results/systematic/2g_superconduct_p4.jsonl) · [四进程轨迹](results/systematic/2g_superconduct_trace_p4.jsonl) |
| 表 2.2、图 2.2 | [MovieLens 1M](2g.py)，按用户评分次数分成四组 | [单进程](results/million-p1.jsonl) · [双进程](results/million-p2.jsonl) · [四进程](results/million-p4.jsonl) |
| 按电影分组 | [按电影收到的评分数重新分组](ablation.py)，只比较 B1 和 B2 | [四进程记录](results/ablation-b.jsonl) |
| 单卡实验 | [RTX 4090](gpu_batch.py)，按用户分组，1M 各测 3 次，32M 各测 1 次 | [1M](results/ml-1m-gpu.jsonl) · [32M](results/ml-32m-gpu.jsonl) |
| 表 2.3 | [改变组数](2g_tol_and_multiplicity.py)，B0 和 B1，4、16、64、128 组 | [分组实验](results/systematic/2g_multiplicity_p4.jsonl) |
| 表 2.4 | [改变罚参数](2g_stiffness_cache.py)，B1 和 B2，ρ 取 0.5、2、50 | [回溯实验](results/systematic/2g_stiffness_p4.jsonl) |

表 2.1 和表 2.2 的四进程实验共 21 次，每次结束时的六项误差均不超过 $10^{-5}$。按数据集分别取末态 `score` 的最大值，得到 $8.72\times10^{-6}$ 和 $8.86\times10^{-6}$。表 2.3 中 B0 分成 64 或 128 组时均达到 2,000 步上限，记录为 `inner_limit`。

## 读数方法

- 逐轮日志中，`status=running` 表示迭代中。按方法、参数、进程数和重复编号 `rep` 取末行。轨迹日志只用于画图。
- `seconds` 为累计秒数，`calls` 和 `bytes` 为每进程集合通信次数和逻辑输入字节数。矩阵向量乘次数在稠密 2G 日志中为 `mv_total`，其余为 `mv`。四进程加速比用单进程与四进程的中位用时相除。
- [独立核验](real_reference.py)在 100K 上分别使用 LSMR 和 SLSQP 配合 LSMR。[参考目标值](validation/real-reference.jsonl)为 0.41128838 和 0.41961462。[四进程日志](results/small-p4.jsonl)中，A2、B2 末行的 `objective` 分别为 0.41128912 和 0.41961771。

## 重新运行

原环境为 Linux、Python 3.10、MPICH 和 AMD EPYC 7543。每进程绑定一个物理核，BLAS 使用一个线程。以下命令从仓库根目录开始。按需将[下载和转换后的文件](../数据/公开数据集.md)放在 `实验/data/`，合成实验无需外部数据。

```bash
cd 实验
python -m pip install -r requirements.lock.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p data rerun
for p in 1 2 4
do
  mpiexec -bind-to core -n "$p" python -m mpi4py 1k_public_flights.py
  mpiexec -bind-to core -n "$p" python -m mpi4py 2g_public_superconduct.py
done
mpiexec -bind-to core -n 4 python -m mpi4py 1k_coupling_regime.py
mpiexec -bind-to core -n 4 python -m mpi4py 2g_tol_and_multiplicity.py
mpiexec -bind-to core -n 4 python -m mpi4py 2g_stiffness_cache.py
```

### MovieLens

把所需版本的 [MovieLens 压缩包](../数据/README.md)放在 `data/`。以下命令在 `实验/` 运行。只复现 1M 时，可先执行 `python data.py ml-1m`，再运行循环。

```bash
python data.py ml-100k ml-1m ml-32m
python real_reference.py
mpiexec -bind-to core -n 4 python -m mpi4py run.py rerun/small-p4.jsonl --datasets ml-100k --methods A0 A2 B2 --repeat 3 --budget 60
for p in 1 2 4
do
  mpiexec -bind-to core -n "$p" python -m mpi4py 1k.py "rerun/1k-p$p.jsonl" --datasets ml-1m --repeat 3 --budget 180
  mpiexec -bind-to core -n "$p" python -m mpi4py 2g.py "rerun/2g-p$p.jsonl" --datasets ml-1m --repeat 3 --budget 180
done
mpiexec -bind-to core -n 4 python -m mpi4py run.py rerun/pcg.jsonl --datasets ml-1m --methods A3 --repeat 3 --budget 180
mpiexec -bind-to core -n 4 python -m mpi4py 1k.py rerun/ml-32m-cpu.jsonl --datasets ml-32m --repeat 1 --budget 900
python ablation.py
mpiexec -bind-to core -n 4 python -m mpi4py run.py rerun/ablation-b.jsonl --datasets ml-1m-pop --methods B1 B2 --repeat 3 --budget 180
```

单卡实验需兼容的 CUDA 和 CuPy 环境。`b-64-4` 只作预热，结果不计入表格。

```bash
python data.py b-64-4
python gpu_batch.py ml-1m ml-32m
```

新日志写入 `rerun/`，遇到同名文件即停止。已收录的日志按原始文件逐行筛选，同一文件可包含两题的记录。复跑时只调用选定的方法，轮换顺序和机器负载可能影响计时。原批次的完整运行顺序见[实验归档](https://github.com/xiangyupaiso/distributed-convex-optimization/tree/archive/full-experiments)。
