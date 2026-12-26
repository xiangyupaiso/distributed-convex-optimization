# 3g · 分布式鲁棒凸优化分解

单阶段总变差多面体鲁棒优化：环境权重在名义分布 $p_0$ 的 $L_1$ 球 $\mathcal U=\{w\in\Delta_m:\|w-p_0\|_1\le2\delta\}$ 内对抗偏移，比较三种不确定集处理机制（C0 极点枚举、C1 按需切平面、C2 紧凑对偶）与历史凸组合恢复。实验分两层：系统边界批（普适算例 + 加州房价公开集）与 MovieLens 1M 大规模批。

先看 [大规模批三联图](3g.pdf)、[工作簿](3g.xlsx)、[配置汇总](summary.csv) 与 [系统边界批日志](results/systematic/)。[3g.py](3g.py) 为大规模正式版本，[robust_general.py](robust_general.py) 为系统批通用实现，均调用上级 [实验目录](../实验/) 的加权回归。所有方法从零模型和原始份额起步。

| 方法 | 每一轮的区别 |
|---|---|
| C0 | 先列出每个候选情景。每轮把全部情景作为线性规划约束 |
| C1 | 从原占比开始，查找违反量超过 10⁻⁸ 的情景，添加后重新求解。保留已加入的情景 |
| C2 | 将份额作为变量，用绝对值的线性不等式直接描述转移预算 |
| C2cold | 其余同 C2。每次加权回归都从零偏置开始，检验沿用上一轮偏置的作用 |
| C2single | 其余同 C2。只从单个模型中选最好的，关闭凸组合 |

## 1　系统边界批（解耦版报告主体）

三个新脚本各配同名 Excel 工作簿（性能汇总 / 运行末行 / 检查点）。正式运行前通过 $T_1\sim T_{10}$ 十项数学自检（$\delta=0$ 退化、主问题对偶证书 $M_k^+-M_k^-\le10^{-7}$、凸组合改善界、多进程一致性、地理分区非空等）：`3g_vertex_phase.py --mode check` 执行 T1–T7、T9，房价脚本另含 T10 分区校验，每次正式运行前自动重跑。

| 脚本 | 实验内容 | 关键设定 | 工作簿 |
|---|---|---|---|
| [3g_vertex_phase.py](3g_vertex_phase.py) | 极点组合相变与阿姆达尔强扩展（表 3.1） | `--mode phase`：$m=12$ 整数/半整数微扰 + $m\in\{6,8,12,14,16\}$ 配对；`--mode scaling`：固定轮数 $m\in\{4,12,16\}$，$P\in\{1,2,4\}$；C0 超 5 万极点熔断 | [3g_vertex_phase.xlsx](3g_vertex_phase.xlsx) |
| [3g_c1_vs_c2_and_kink.py](3g_c1_vs_c2_and_kink.py) | C1×C2 二维胜负反转与非光滑折点恢复（表 3.2） | $m\in\{16,64,200,500\}\times$ 四类接收×供给结构（$p=36,\delta=0.25$，$N=m\times300$（$m\le64$）或 $m\times120$）；解析折点算例 $\delta_{\mathrm{crit}}=0.12$；12 组异质 $\delta\in\{0.08,0.25\}$ | [3g_c1_vs_c2_and_kink.xlsx](3g_c1_vs_c2_and_kink.xlsx) |
| [3g_public_housing.py](3g_public_housing.py) | 加州房价公开集 16 地理区（表 3.3） | `data/california_housing.csv`，原始经纬度四分位带 16 区，$\delta\in\{0.10,0.25\}$，$P\in\{1,2,4\}$，4 次重复 | [3g_public_housing.xlsx](3g_public_housing.xlsx) |

公开集 `CaliforniaHousing`（美国人口普查加州街区房价，20,640×8，OpenML）下载地址与 SHA-256 见 [数据/公开数据集说明](../数据/公开数据集.md)。系统批 3g 合计 514 次运行记录：达标 228 次，C0 极点熔断 33 次、超时 3 次，C2-single 等外层预算耗尽 144 次，固定轮数强扩展 72 次，解析/枚举记录 34 条（无达标判定）。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=/workspace/convex-course-20261223/.venv/bin/python
MPI=/workspace/convex-course-20261223/.venv/bin/mpiexec
taskset -c 0,2,4,6 $MPI -bind-to core -n 4 $PY 3g_vertex_phase.py --mode phase --output results/3g_phase_p4.jsonl
for p in 1 2 4; do
  taskset -c 0,2,4,6 $MPI -bind-to core -n "$p" $PY 3g_vertex_phase.py --mode scaling --output results/3g_scaling_p$p.jsonl
done
taskset -c 0,2,4,6 $MPI -bind-to core -n 4 $PY 3g_c1_vs_c2_and_kink.py \
  --output-c1c2 results/3g_c1_vs_c2_p4.jsonl --output-kink results/3g_kink_p4.jsonl
for p in 1 2 4; do
  taskset -c 0,2,4,6 $MPI -bind-to core -n "$p" $PY 3g_public_housing.py \
    --output results/3g_housing_p$p.jsonl --trace-output results/3g_housing_trace_p$p.jsonl
done
```

## 2　MovieLens 1M 大规模批

固定 MovieLens 1M 的 800,164 条训练观测，允许组间转移一部分评分权重。[方案](方案.md) 给出目标、收敛判据和参考来源。四组按训练评分次数 50、150、500 分界，12 组按 20、35、50、75、100、150、200、300、400、500、750 分界，恰好在分界点的归入后一组。分组均按完整用户划分，份额按评分条数计算。

### 证据位置

| 材料 | 内容 |
|---|---|
| [单进程](results/main-p1.jsonl) · [双进程](results/main-p2.jsonl) · [四进程](results/main-p4.jsonl) | 四组转移 10%、12 组转移 20%。每个进程数跑 18 次，轮换 C0、C1、C2 的顺序 |
| [其他对照](results/extra.jsonl) | 四进程，四组转移 5% 和 20%，以及两个主场景下的冷启动与单模型实验，合计 30 次 |
| [核验值](results/check-rank0.json) | 135 个最坏值、45 组主问题和已知最优值 4.5 的对称回归算例 |
| [初次试跑](results/pilot.jsonl) · [加入合并](results/pilot-mix.jsonl) | 预试各一次。前者用 [pilot.py](pilot.py)，后者增加模型合并。预试由各进程各自求 LP，正式版统一由 0 号进程求解、广播，表中不混入预试 |
| [阶段日志](results/) | 同名 .log 为终端摘要。check.json 和 check-final.json 是两轮预试核验，check-rank0.json 对应正式版 |

每行 JSONL 是一个检查点。用 dataset、groups、delta、p、method、rep 和 iteration 定位。正式日志有 2,574 个检查点、28 个配置、84 次运行。81 次达标，3 次 C2single 在 12 组下用完 80 轮。中位时间只统计达标运行，未达标保留实际结束时间与误差。

- seconds 为最慢进程的累计秒数，包含建表、线性规划、加权回归、通信及核验。lp_s_rank0 含枚举、分离、协调求解。pcg_s_rank0 含本轮重建权重和 PCG。二者均为 0 号进程累计时间，各自中位数不直接相加。
- calls、bytes 分别为集合通信次数和每进程逻辑字节数。mv 是稀疏乘法数，pcg 是累计 PCG 步数，scenarios 是实际保留的候选份额数，C2 无需建立候选列表。一个 LP 选出下一次回归权重，首轮直接用名义份额。
- upper、lower 包含历次最好的可行上界和强凸下界，score 为差值除以 max(1, |upper|)。share 为原占比，weight 是当前拟合占比。mixed 表示本次用混合模型改进了上界，beta 对应零模型和此前各轮。master 是选点 LP 的值。合并触发用绝对差 10⁻⁵，验收用完整 score。每轮回归容差 10⁻⁹，最多 500 步，外层 80 轮或 60 秒。
- 对称校验算例的四组目标分别为 0.5、2、4.5、8，原占比各 1/4。每名用户和每部电影的残差成对抵消，任意份额下零模型最优。转移 0.1 给损失最高的组，目标从 3.75 增至 4.50。

### 复现

无需原始评分即可执行 `python check_records.py`，只用 Python 标准库。核验内容包括份额可行性、下界、报告的误差、首次达标、混合系数和不同方法的目标区间交集。逐评分复算需下列原始数据步骤。

先依 [数据准备说明](../实验/README.md) 在实验目录生成 `data/ml-1m.npz`。在 Linux 上激活相同 MPI 环境，进入本目录。输出另存，避免覆盖原实验。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p rerun
mpiexec -bind-to core -n 4 python 3g.py check
for p in 4 2 1; do
  mpiexec -bind-to core -n "$p" python 3g.py main "rerun/main-p$p.jsonl"
done
mpiexec -bind-to core -n 4 python 3g.py extra rerun/extra.jsonl
```

在副本内把希望统计的四份正式日志放在 results/。运行 `python make_tables.py` 从原始记录重建 CSV 和矢量 PDF，需要 ReportLab 与中文字体（可设 PLOT_FONT）。图的左、中两栏均选各方法四进程三次中总时间居中的完整轨迹。工作簿随附，具备 Node 24 与 `@oai/artifact-tool` 时可执行 `node make_workbook.mjs` 重建。无需该组件也能按 CSV 和日志复核全部数字。