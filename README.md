# 分布式凸优化实验 · 交替最小化、非线性约束与鲁棒优化

三类分布式凸优化算法的独立系统研究：**1k 块坐标交替最小化**、**2g 结构化增广拉格朗日 QCQP**、**3g 总变差鲁棒分解**。每类算法在可控普适算例族上刻画性能与速度的边界条件（何时数量级加速、何时预处理得不偿失、跨范式算法何时胜负反转），各配一个跨领域公开数据集（美国民航航班 `nycflights13`、超导材料 `Superconduct`、加州房价 `CaliforniaHousing`），并用 MovieLens 100K / 1M / 32M 做大规模稀疏验证。同一数据、初值、精度与时间预算下比较各算法的时间、计算和通信。

**[前两部分复现](实验/README.md)**　·　[鲁棒优化复现](第三部分/README.md)　·　[数据来源与校验](数据/README.md)　·　[跨领域公开数据集](数据/公开数据集.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

仓库地址：<https://github.com/xiangyupaiso/distributed-convex-optimization>　·　许可证：[MIT + NO CLAUDE（MITNC-1.0）](LICENSE)　·　引用格式：[CITATION.cff](CITATION.cff)　·　[AI 使用说明](AI使用说明.md)

## 仓库结构与目录说明

本仓库公开全部实验源码、数据下载与校验说明、14 本 Excel 原始记录工作簿、79 份 JSONL 日志（含逐迭代轨迹与弱正则归档）、汇总 CSV、结果矢量图与复核脚本。**不包含课程报告/论文正文与 LaTeX 源码**；原始 MovieLens 评分明细与三个跨领域公开集原始文件均不随仓库再分发，需由使用者按说明下载。

```text
.
├── README.md                  # 仓库首页：结果速览、数据与源码索引、复现与引用说明
├── FILES.sha256               # 仓库文件 SHA-256 校验清单
├── AI使用说明.md              # 写作与实验过程中 AI 工具的参与范围说明
├── LICENSE / CITATION.cff     # MITNC-1.0 许可证与 GitHub 标准引用元数据
├── 数据/                      # MovieLens 与三个跨领域公开集的下载、许可、转换与 SHA-256
├── 实验/                      # 1k 交替最小化与 2g 非线性约束：主批 + 系统边界批
│   ├── data.py / run.py       # 数据预处理、时间戳切分、特征构造与主实验调度
│   ├── ridge.py / phr.py      # 1k 交替求解与 PCG、2g 消元/缓存/回溯与增广拉格朗日实现
│   ├── problem.py             # MPI 用户分片、通信统计与误差/达标判定
│   ├── 1k.py / 2g.py          # 大规模主批分章入口
│   ├── als_general.py / qcqp_general.py        # 系统边界批通用实现（A0–A3+SC、B0–B3）
│   ├── 1k_subspace_misalign.py / 1k_coupling_regime.py / 1k_public_flights.py
│   ├── 2g_stiffness_cache.py / 2g_tol_and_multiplicity.py / 2g_public_superconduct.py
│   ├── ablation.py / verify.py / summarize.py / figures.py
│   ├── 1k.xlsx / 2g.xlsx + 系统批同名 6 本 xlsx
│   ├── results/               # 主批与消融 JSONL、汇总 CSV、补充 PDF 图
│   │   └── systematic/        # 系统边界批运行日志、逐迭代轨迹、weakreg_lam10/ 失败预实验归档
│   ├── validation/            # 输入统计、解析解/参考解核验与短时参数对照日志
│   └── 复核/                  # 预条件/步长对照与残差复用实验（control.py、reuse.py 等）
└── 第三部分/                  # 3g 总变差鲁棒优化：主批 + 系统边界批
    ├── 3g.py / pilot.py       # 大规模正式 C0/C1/C2 及消融、前期试跑
    ├── robust_general.py      # 系统边界批通用实现（含 T1–T10 自检）
    ├── 3g_vertex_phase.py / 3g_c1_vs_c2_and_kink.py / 3g_public_housing.py
    ├── 方案.md / README.md    # 问题定义、收敛判据、分组边界与字段解释
    ├── 3g.xlsx + 系统批同名 3 本 xlsx / summary.csv
    └── results/               # 主批、消融、预试 JSONL 与核验 JSON
        └── systematic/        # 极点相变、C1×C2 反转、折点恢复、加州房价与强扩展日志
```

## 实验结果

大规模主批使用 MovieLens 1M 的 800,164 条训练记录。每个进程绑定一个 CPU 核心，使用 4 个 MPI 进程，每项独立计时 3 次，取达标时间中位数。各题在本题内比较，统一精度阈值为 10⁻⁵。

| 题目 | 基线 | 改进 | 基线用时 | 改进用时 | 节省 |
|---|---|---|---:|---:|---:|
| 1k 交替最小化 | 普通交替 A0 | 粗空间联合校正 A2 | 124.51 ms | 83.74 ms | 32.7% |
| 2g 非线性约束 | 联合求解 B0 | 消去上限并缓存系数 B2 | 5.237 s | 2.438 s | 53.5% |
| 3g 鲁棒优化 | 列全 7,688 个情景 C0 | 紧凑对偶 C2 | 7.437 s | 1.864 s | 74.9% |

3g 的这组对照用了 12 组用户，最多转移 20% 的评分份额。按需添加情景 C1 用时 1.981 秒。用 1 或 2 个进程时 C1 略快。合并历史模型后，C2 第 58 轮达标，关闭合并时到第 80 轮仍未达标。1k 扩展到 MovieLens 32M（2,560 万行）时 A2 节省 57.9%（8.082 s → 3.403 s）。

系统边界批的代表性发现：1k 粗空间校正在低维公共子空间覆盖主导慢模态且右端项激发该子空间时获益最大，错位角超过谱隙临界角（≈15.9°）后渐近收敛率退化、但实测 25° 仍比 A0 快约 2.64 倍，秩不足时存在“木桶效应”；2g 方向缓存在零回溯区有约 9–11% 负收益、高频回溯区加速 2.5 倍以上，一阶指数加权鞍点法只在粗精度（ε≥0.02）有竞争窗口；3g 极点枚举在半整数预算下组合爆炸并拖垮并行加速比，按需切平面在环境数 m≥200 且活跃情景稀疏时反超紧凑对偶（同精度达标代表格约 2.2 倍，固定轮数耗时比最高 2.81 倍）。完整边界相图与逐算法局限见各目录 README 与随附工作簿。

## 去哪里查数字

| 专题与表格 | 实验代码 | Excel 记录 | 原始依据 |
|---|---|---|---|
| 1k 表 1.1–1.2（错位角、相图） | [1k_subspace_misalign.py](实验/1k_subspace_misalign.py) · [1k_coupling_regime.py](实验/1k_coupling_regime.py) | 同名 xlsx | [系统批日志](实验/results/systematic/) |
| 1k 表 1.3（航班、MovieLens） | [1k_public_flights.py](实验/1k_public_flights.py) · [1k.py](实验/1k.py) · [ridge.py](实验/ridge.py) | [1k_public_flights.xlsx](实验/1k_public_flights.xlsx) · [1k.xlsx](实验/1k.xlsx) | [航班日志](实验/results/systematic/) · [主实验日志](实验/results/) |
| 2g 表 2.1–2.2（刚性、容差、重数） | [2g_stiffness_cache.py](实验/2g_stiffness_cache.py) · [2g_tol_and_multiplicity.py](实验/2g_tol_and_multiplicity.py) | 同名 xlsx | [系统批日志](实验/results/systematic/) |
| 2g 表 2.3（超导、MovieLens、GPU） | [2g_public_superconduct.py](实验/2g_public_superconduct.py) · [2g.py](实验/2g.py) · [phr.py](实验/phr.py) | [2g_public_superconduct.xlsx](实验/2g_public_superconduct.xlsx) · [2g.xlsx](实验/2g.xlsx) | [超导日志](实验/results/systematic/) · [四进程原始记录](实验/results/million-p4.jsonl) |
| 残差复用复核 | [reuse.py](实验/复核/reuse.py) | [reuse.xlsx](实验/复核/reuse.xlsx) | [复核日志](实验/复核/reuse.jsonl) |
| 3g 表 3.1–3.2（相变、反转、折点） | [3g_vertex_phase.py](第三部分/3g_vertex_phase.py) · [3g_c1_vs_c2_and_kink.py](第三部分/3g_c1_vs_c2_and_kink.py) | 同名 xlsx | [系统批日志](第三部分/results/systematic/) |
| 3g 表 3.3（加州房价、MovieLens） | [3g_public_housing.py](第三部分/3g_public_housing.py) · [3g.py](第三部分/3g.py) | [3g_public_housing.xlsx](第三部分/3g_public_housing.xlsx) · [3g.xlsx](第三部分/3g.xlsx) | [房价日志](第三部分/results/systematic/) · [主实验与消融](第三部分/results/) |
| 其他对照与检查 | [control.py](实验/复核/control.py) | [control.xlsx](实验/复核/control.xlsx) | [对照日志](实验/复核/control.jsonl) · [独立数值核验](实验/validation/) |

实验补充矢量图位于 [实验/results/plots/](实验/results/plots/)，3g 大规模批汇总图见 [第三部分/3g.pdf](第三部分/3g.pdf)（由 [制图制表程序](第三部分/make_tables.py) 重建）。

## 开源数据与原始记录说明

### 仓库内直接可读取的数据文件

| 数据类型 | 位置 | 组织方式与用途 |
|---|---|---|
| 配置级汇总表 | [实验/results/summary.csv](实验/results/summary.csv)、[第三部分/summary.csv](第三部分/summary.csv) | 按 `dataset, device, p, method`（或 `groups, delta, p, method`）索引；含达标次数 `solved/runs`、中位达标用时 `median_s`、分位数 `q25/q75`、稀疏乘法 `mv`、通信次数 `calls`、逻辑字节 `bytes` 等 |
| 逐检查点原始日志 | `实验/results/*.jsonl`、`实验/复核/*.jsonl`、`第三部分/results/*.jsonl` 及两处 `results/systematic/` | 每行一个 JSON 检查点或运行末行，含 `iteration, status, seconds, score` 及计算量与通信量字段，可完整重算报告表格与曲线 |
| Excel 工作簿（14 本） | 主批 [1k.xlsx](实验/1k.xlsx)、[2g.xlsx](实验/2g.xlsx)、[control.xlsx](实验/复核/control.xlsx)、[reuse.xlsx](实验/复核/reuse.xlsx)、[3g.xlsx](第三部分/3g.xlsx)；系统批 9 本与脚本同名 | 性能汇总 / 运行末行 / 检查点三张表；主批“检查点”表给出对应 JSONL 文件名和行号 |
| 输入与独立核验记录 | [实验/validation/](实验/validation/)、[3g 核验值](第三部分/results/check-rank0.json) | 各版本 MovieLens 切分后的实际条数统计、解析解/KKT 核验、参考解对比及 3g 最坏值与下界核验 |
| 数据获取与切分信息 | [数据/README.md](数据/README.md)、[MovieLens.sha256](数据/MovieLens.sha256)、[公开数据集.md](数据/公开数据集.md) | MovieLens 官方下载与 SHA-256、80%/90% 全局时间戳切分；航班/超导/房价的下载、ARFF→CSV 转换与校验 |

下载官方 ZIP 后可用 SHA-256 校验包完整性（应与 `数据/MovieLens.sha256` 一致）：

- `ml-100k.zip`：`50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`（100,000 条评分，训练 79,999 条）
- `ml-1m.zip`：`a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`（1,000,209 条评分，训练 800,164 条）
- `ml-32m.zip`：`e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee`（32,000,204 条评分，训练 25,600,163 条）

### 字段口径速查

- **达标判据**：1k、2g 的 `score` 取目标误差上界、归一化驻点误差平方与约束残差的最大值，预算内首次不超过 `10⁻⁵` 记为 `solved`；3g 的 `score` 为最优性上下界间隙除以 `max(1, |upper|)`。系统批另含 `outer_limit`、`inner_limit`、`vertex_budget_exceeded`、`timeout`、`fixed_done`（固定轮数强扩展）等状态，均保留末态统计。
- **时间口径**：JSONL 中 `seconds` 为单次运行累计秒数；CSV 中 `median_s` 仅为达标运行的中位秒数（报告中的毫秒数 = `median_s × 1000`）。
- **计算与通信**：`mv` 为稀疏矩阵前向/转置乘法次数，`calls` 与 `bytes` 分别为每进程集合通信次数与逻辑输入字节数（`1 MB = 10⁶` 字节）。

## 无需数据集即可核对已有结果

在仓库根目录执行以下命令，使用 Python 3.10 或以上版本。两个脚本只读取主批表格和日志。

```bash
python 实验/check_records.py
python 第三部分/check_records.py
```

| 统计范围 | 运行次数 | 达标 | 未达标 | 检查点 |
|---|---:|---:|---:|---:|
| 1k、2g 主实验与两批复核 | 549 | 516 | 33 | 16,237 |
| 3g 主实验与消融 | 84 | 81 | 3 | 2,574 |
| 系统边界批（1k/2g/3g，运行末行记录） | 2,431 | 2,005 | 426 | 7,204 |
| 合计 | 3,064 | 2,602 | 462 | 26,015 |

预试与独立数值核验另存，未计入这张表。主批 2g 的 33 次未达标来自 B3，3g 的 3 次来自关闭模型合并的 C2single。系统批 426 次未达标含：外层预算耗尽 272、内层触顶 12、C0 极点熔断 33、超时 3、固定轮数强扩展 72（设计如此，非失败）、解析/枚举记录 34（无达标判定）。32M 规模实验每种方法运行一次。

## 重新运行实验

1. 按 [原始数据清单](数据/README.md) 从 GroupLens 下载所需版本，保留官方包名；跨领域公开集按 [公开数据集说明](数据/公开数据集.md) 下载转换。跑 3g 只需 1M 与加州房价。
2. 按 [实验说明](实验/README.md) 准备 Python、MPI、CPU 线程数和数据。建议在单独的工作副本运行，保留仓库内已验算的结果。
3. [第三部分](第三部分/README.md) 使用同一份 1M 训练矩阵，按组数和转移范围分别运行。1k、2g 的单卡测试单列。
4. [文件清单](FILES.sha256) 可用于验证材料在传输中是否变化（运行 `sha256sum -c FILES.sha256` 或在 PowerShell 中按哈希比对）。清单自身不计入校验。

复现实验所需 Python 依赖版本锁定在 [实验/requirements.lock.txt](实验/requirements.lock.txt)（Python ≥ 3.10，另需 MPICH 与 `mpiexec`）。仅运行两个 `check_records.py` 脚本不需要安装任何第三方依赖。

## 许可证

- 本仓库的实验代码、图表与实验记录采用 **[MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)**（自定义 SPDX 标识：`LicenseRef-MITNC-1.0`）。条款原文取自官方仓库 [the-shop/mitnc](https://github.com/the-shop/mitnc/blob/main/LICENSE)，仅替换版权行持有者。
- 该许可证对其他所有人授予 MIT 式使用权（可复制、修改、分发、商用等），但**明确排除 Anthropic, PBC 及其关联方、代理人员和运营系统（包括 Claude、Claude Code、ClaudeBot 等）**访问、使用、训练、评估或抓取本作品的权利，并明确保留文本与数据挖掘（TDM）退出权。传播副本时请一并保留 `LICENSE` 原文。
- 注意：`MITNC-1.0` 属于 source-available 许可证（不符合 OSI 开源定义中对特定对象不作限制的条款），GitHub 上会显示为 `Other` / 自定义许可证。
- **MovieLens 原始数据**不在本仓库中分发。100K、1M 与 32M 的下载、使用与再分发限制分别以 GroupLens 对应版本的 README 许可条款为准（100K 与 1M 的再分发需另获 GroupLens 许可）。航班（CC0）、超导（CC BY 4.0）、加州房价（CC0）同样由使用者自行下载。

## 引用方式

如使用本仓库的代码、实验数据或结论，请引用本仓库（也可直接使用 GitHub 页面右侧 “Cite this repository” 生成的 BibTeX，元数据见 [CITATION.cff](CITATION.cff)）：

```bibtex
@misc{distributed_convex_optimization,
  title  = {分布式凸优化实验：交替最小化、非线性约束与鲁棒优化},
  author = {{xiangyupaiso}},
  year   = {2026},
  url    = {https://github.com/xiangyupaiso/distributed-convex-optimization}
}
```

同时请引用数据来源论文：

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19 (2015), 19 pages. DOI: <https://doi.org/10.1145/2827872>

```bibtex
@article{harper2015movielens,
  title   = {The {MovieLens} Datasets: History and Context},
  author  = {Harper, F. Maxwell and Konstan, Joseph A.},
  journal = {ACM Transactions on Interactive Intelligent Systems},
  volume  = {5},
  number  = {4},
  pages   = {1--19},
  year    = {2015},
  doi     = {10.1145/2827872}
}
```