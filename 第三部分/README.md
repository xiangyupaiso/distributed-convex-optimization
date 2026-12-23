# 3g · 评分份额变化下的鲁棒优化

若评分数量少的用户开始贡献更多评分，算法怎样控制最坏误差？实验固定 MovieLens 1M 的 800,164 条训练观测，允许组间转移一部分评分权重。比较相同优化目标的三种解法，并检验把历轮模型按权重合并能否提早达标。

先看 [三联图](3g.pdf)、[工作簿](3g.xlsx) 和 [配置汇总](summary.csv)。[3g.py](3g.py) 为正式版本，调用上级 [实验目录](../实验/) 的加权回归。所有方法从零模型和原始份额起步。

| 方法 | 每一轮的区别 |
|---|---|
| C0 | 先列出每个候选情景。每轮把全部情景作为线性规划约束 |
| C1 | 从原占比开始，查找违反量超过 10⁻⁸ 的情景，添加后重新求解。保留已加入的情景 |
| C2 | 将份额作为变量，用绝对值的线性不等式直接描述转移预算 |
| C2cold | 其余同 C2。每次加权回归都从零偏置开始，检验沿用上一轮偏置的作用 |
| C2single | 其余同 C2。只从单个模型中选最好的，关闭凸组合 |

[方案](方案.md) 给出目标、收敛判据和参考来源。四组按训练评分次数 50、150、500 分界，12 组按 20、35、50、75、100、150、200、300、400、500、750 分界，恰好在分界点的归入后一组。分组均按完整用户划分，份额按评分条数计算。

## 证据位置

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

## 复现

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
