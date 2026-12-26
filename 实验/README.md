# 1k 与 2g 实验记录

实验分两层：**系统边界批**（解耦版报告主体：普适算例族 + 跨领域公开集，日志在 [results/systematic/](results/systematic/)）与**大规模主批**（MovieLens 100K/1M/32M）。核对主批结果时，先打开 [主实验汇总](results/summary.csv)，按 `dataset`、`device`、`p`、`method` 筛选。每行对应一个实验配置。Excel 的“检查点”工作表包含 `file` 和 `line`，分别指向日志文件和原始行号。

| 实验 | 代码入口 | 工作簿 | 日志位置 | 达标 / 总次数 |
|---|---|---|---|---:|
| 1k 交替最小化与 PCG（主批） | [1k.py](1k.py) | [1k.xlsx](1k.xlsx) | [results](results/) 中的 A 系列 | 260 / 260 |
| 2g 增广拉格朗日法与指数加权法（主批） | [2g.py](2g.py) | [2g.xlsx](2g.xlsx) | [results](results/) 中的 B 系列 | 178 / 211 |
| 预条件、验停与初始步长 | [control.py](复核/control.py) | [control.xlsx](复核/control.xlsx) | [control.jsonl](复核/control.jsonl) | 60 / 60 |
| 沿用步长时的残差复用 | [reuse.py](复核/reuse.py) | [reuse.xlsx](复核/reuse.xlsx) | [reuse.jsonl](复核/reuse.jsonl) | 18 / 18 |
| 1k 错位角 / 相图 / 航班（系统批） | [1k_subspace_misalign.py](1k_subspace_misalign.py)、[1k_coupling_regime.py](1k_coupling_regime.py)、[1k_public_flights.py](1k_public_flights.py) | 同名 3 本 xlsx | [results/systematic/](results/systematic/) 1k 系列 | 1,192 / 1,192 |
| 2g 刚性 / 容差 / 重数 / 超导（系统批） | [2g_stiffness_cache.py](2g_stiffness_cache.py)、[2g_tol_and_multiplicity.py](2g_tol_and_multiplicity.py)、[2g_public_superconduct.py](2g_public_superconduct.py) | 同名 3 本 xlsx | [results/systematic/](results/systematic/) 2g 系列 | 585 / 725 |

主批 471 次，另有 78 次配对复核；33 次未达标记录均来自 B3，在第 200 轮停止。系统批 1k/2g 共 1,917 次运行记录，140 次未达标为 B3 外层预算耗尽与 B0 内层触顶，均保留末态误差。各批分别计时，不混算。用 Python 3.10 或以上版本在本目录执行以下命令即可离线比对主批四本 Excel 与 16,237 条检查点记录，无需安装依赖或重新跑实验。

```bash
python check_records.py
```

## 系统边界批（普适算例与跨领域公开集）

通用实现为 [als_general.py](als_general.py)（A0–A3+SC）与 [qcqp_general.py](qcqp_general.py)（B0–B3 各变体）。统一零点初值、屏障起跑，计时含 `common_prep`、`method_prep`、`solve`、`verify` 四段，取各进程最大墙钟；通信按每进程归约调用次数与双精度逻辑字节统计；同一算例循环轮换重复 3–5 次取中位数。

| 脚本 | 内容 | 关键设定 |
|---|---|---|
| [1k_subspace_misalign.py](1k_subspace_misalign.py) | 粗空间错位角与捕获秩 | $M=p_2=16384$，$\lambda/h=0.005$（另 0.015），$\theta\in\{0,5,10,15,25,45,90\}^\circ$，$r_c\in\{0,2,4,6,7,8\}$；`--check-only` 做解析 DFT 与 svds 谱核验 |
| [1k_coupling_regime.py](1k_coupling_regime.py) | 重叠度×正则相图 | $M=p_2\in\{8192,32768\}$，$\gamma\in[0,0.96]$，$\lambda/h\in[0.005,0.5]$，粗基 $\mathbf1_M\otimes I_6$ |
| [1k_public_flights.py](1k_public_flights.py) | 航班公开集与右端激发 | `data/flights.csv`，去均值/未去均值，$\lambda\in\{1,10,100\}$，$P\in\{1,2,4\}$ |
| [2g_stiffness_cache.py](2g_stiffness_cache.py) | 旋转曲率与缓存盈亏 | $N=48000,p=80,m=8$，$\kappa_X\in\{1,4,16,64,256\}\times\rho\in\{0.5,2,10,50\}$，$\sigma=0.5$ |
| [2g_tol_and_multiplicity.py](2g_tol_and_multiplicity.py) | 容差扫描与约束重数 | $\varepsilon\in[10^{-5},5\times10^{-2}]$；$m\in\{4,16,64,128\}$，重数实验内层上限 2000 |
| [2g_public_superconduct.py](2g_public_superconduct.py) | 超导公开集分层风险 | `data/superconduct.csv`，八分位 $m=8$ 层，$\sigma\in\{0.5,0.2\}$，$\rho\in\{2,10\}$，$P\in\{1,2,4\}$ |

稠密实验用强度型正则 $\sigma=\lambda/N=0.5$；常数 $\lambda=10$ 的失败预实验归档于 [results/systematic/weakreg_lam10/](results/systematic/weakreg_lam10/)。公开数据集（nycflights13 航班、Superconduct 超导）的下载、转换与 SHA-256 见 [数据/公开数据集说明](../数据/公开数据集.md)。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mpiexec -bind-to core -n 4 python 1k_subspace_misalign.py --output results/1k_misalign_p4.jsonl
mpiexec -bind-to core -n 4 python 1k_coupling_regime.py --output results/1k_regime_p4.jsonl
for p in 1 2 4; do
  mpiexec -bind-to core -n "$p" python 1k_public_flights.py \
    --output results/1k_flights_p$p.jsonl --trace-output results/1k_flights_trace_p$p.jsonl
done
mpiexec -bind-to core -n 4 python 2g_stiffness_cache.py --output results/2g_stiffness_p4.jsonl
mpiexec -bind-to core -n 4 python 2g_tol_and_multiplicity.py \
  --output-tol results/2g_tolerance_p4.jsonl --output-mult results/2g_multiplicity_p4.jsonl
for p in 1 2 4; do
  mpiexec -bind-to core -n "$p" python 2g_public_superconduct.py \
    --output results/2g_superconduct_p$p.jsonl --trace-output results/2g_superconduct_trace_p$p.jsonl
done
```

## 时间与误差怎么看

- `median_s` 取达标运行的耗时中位数，单位为秒。比对报告中的毫秒数需乘以 1,000。报告的百分比由未四舍五入的时间计算。32M 各配置仅运行一次。
- `score` 取目标误差上界、归一化驻点误差平方及各项约束残差的最大值。预算内首次不超过 0.00001 记为 `solved`。其他状态保留实际停止时的统计。
- `mv` 是稀疏矩阵前向与转置乘法次数，`work` 另含建表等准备操作。每个进程的全局归约次数和逻辑输入字节分别为 `calls` 和 `bytes`。计时含准备、求解、通信和验收，不计公共数据加载和写日志。
- 报告主图由绘图脚本读取 `million-p1/p2/p4.jsonl` 与系统批轨迹日志，取四进程重复中总用时居中的那次画轨迹，ReportLab 纯矢量输出。[补充图](results/plots/) 由 [figures.py](figures.py) 取第一次运行的轨迹。
- [validation](validation/) 中的 `ml-*.jsonl` 记录输入统计，`reference`、`real-reference`、`verify` 记录独立核验，`first`、`fast` 是预试，`eta`、`rho` 是短时参数对照。它们不进入主表。

## 数据来源

电影评分取自明尼苏达大学 GroupLens 的 MovieLens。引用 F. Maxwell Harper 和 Joseph A. Konstan，2015，[The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872)。请先阅读各版本使用条件。100K 与 1M 的再分发需另获许可，32M 的再分发须沿用原许可条件。本目录只提供算法、实验统计与生成方法。原始评分和可还原评分的训练矩阵均由使用者在本地准备。

| 发布页 | 官方压缩包 | 使用条件 | 全部评分 | 训练评分 | 切分与校验 |
|---|---|---|---:|---:|---|
| [100K](https://grouplens.org/datasets/movielens/100k/) | [ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip) | [README](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) | 100,000 | 79,999 | [记录](validation/ml-100k.jsonl) |
| [1M](https://grouplens.org/datasets/movielens/1m/) | [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip) | [README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) | 1,000,209 | 800,164 | [记录](validation/ml-1m.jsonl) |
| [32M](https://grouplens.org/datasets/movielens/32m/) | [ml-32m.zip](https://files.grouplens.org/datasets/movielens/ml-32m.zip) | [README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) | 32,000,204 | 25,600,163 | [记录](validation/ml-32m.jsonl) |

[data.py](data.py) 按全局时间戳的 80% 和 90% 位置切分，同一秒的记录一起归入较晚区间。用最早一段构造稀疏矩阵，减去训练均值。用户活跃度分为 1–49、50–149、150–499、至少 500 次四组。[ablation.py](ablation.py) 另做电影热度分组和不同正则强度的对照。可控算例由 `data.py` 直接生成，无须下载。

## 按需复跑

原环境为 Linux、Python 3.10、AMD EPYC 7543、MPICH 5.0.3，单卡实验使用 RTX 4090。[problem.py](problem.py) 负责按用户分片、通信和误差检查，[ridge.py](ridge.py) 负责交替求解和 PCG，[phr.py](phr.py) 负责约束方法的消元、缓存与回溯。

从本目录用 Bash 创建独立工作目录。以下命令假设已将需要的官方 ZIP 原样放进新目录的 `data/`，不用解压。程序以新建模式写日志，重复实验请使用不同的目录。

```bash
work=$(mktemp -d)
cp *.py requirements.lock.txt "$work/"
mkdir -p "$work"/{data,results,复核}
cp 复核/*.py "$work/复核/"
cd "$work"
pwd
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.lock.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
```

### 复现主表与补充对照

将 100K 和 1M 压缩包放入上一步创建的 `data/`。只需复现 1M 时，可单独执行 `python data.py ml-1m` 和下方第二个循环。

```bash
python data.py ml-100k ml-1m
for p in 1 2 4; do
  mpiexec -bind-to core -n "$p" python run.py results/small-p$p.jsonl \
    --datasets ml-100k --methods A0 A1 A2 A3 B0 B0cache B1 B2 B3 --budget 60 --repeat 3
done
for p in 4 2 1; do
  mpiexec -bind-to core -n "$p" python run.py results/million-p$p.jsonl \
    --datasets ml-1m --methods A0 A1 A2 A3 B0 B0cache B1 B2 B3 --budget 180 --repeat 3
done
python ablation.py
mpiexec -bind-to core -n 4 python 1k.py results/ablation-a.jsonl \
  --datasets ml-1m-reg1 ml-1m-reg100 --repeat 3 --budget 180
mpiexec -bind-to core -n 4 python run.py results/ablation-b.jsonl \
  --datasets ml-1m-pop --methods B0 B0cache B1 B2 --repeat 3 --budget 180
mpiexec -bind-to core -n 4 python 复核/control.py
mpiexec -bind-to core -n 4 python 复核/reuse.py
```

两个复核脚本分别写入工作目录下的 `control.jsonl` 和 `reuse.jsonl`。发布版中两份日志都归入 `复核/`。

### 可控算例与独立核验

```bash
python data.py a-{pos,neg}-{64,1024,65536}-{0.01,0.1,1} b-{64,1024,8192}-{1,2,4}
for n in 1024 65536; do
  b=60
  if [ "$n" = 65536 ]; then b=180; fi
  mpiexec -bind-to core -n 4 python 1k.py results/cyclic-a$n.jsonl \
    --datasets a-{pos,neg}-$n-{0.01,0.1,1} --repeat 3 --budget "$b"
done
for n in 1024 8192; do
  b=60
  if [ "$n" = 8192 ]; then b=180; fi
  mpiexec -bind-to core -n 4 python 2g.py results/cyclic-b$n.jsonl \
    --datasets b-$n-{1,2,4} --repeat 3 --budget "$b"
done
python reference.py a-pos-64-0.1 a-neg-64-0.1 b-64-1 b-64-2 b-64-4
```

如已准备 100K，还可运行以下交叉核验。

```bash
python real_reference.py > data/real-reference.jsonl
for p in 1 4; do mpiexec -bind-to core -n "$p" python verify.py; done
```

### 32M、单卡及汇总

32M 需先放入对应 ZIP。单卡批次需要 1M、32M 以及两个预热算例，可选用 `python gpu_batch.py ml-1m` 只跑 1M。

```bash
python data.py ml-32m a-pos-64-0.1 b-64-4
mpiexec -bind-to core -n 4 python 1k.py results/ml-32m-cpu.jsonl \
  --datasets ml-32m --budget 900 --repeat 1
python gpu_batch.py ml-1m ml-32m
```

在同一工作目录汇总已完成的日志。绘图按已复跑的数据集选择对应命令。

```bash
python summarize.py
python figures.py ml-100k --p 4
python figures.py ml-1m --p 4
python figures.py ml-1m --device gpu
python figures.py ml-32m --device gpu
```