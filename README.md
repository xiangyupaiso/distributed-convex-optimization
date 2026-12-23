# 分布式凸优化实验 · 交替最小化、非线性约束与鲁棒优化

用 MovieLens 的用户与电影评分记录构造三类凸优化问题。每一类都比较在同一数据、初值、精度和时间预算下，各种算法需要多少时间、计算和通信。

**[阅读 7 页报告](课程报告.pdf)**　·　[算法和图表源码](LaTeX/main.tex)　·　[前两部分复现](实验/README.md)　·　[鲁棒优化复现](第三部分/README.md)

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

仓库地址：<https://github.com/xiangyupaiso/distributed-convex-optimization>　·　许可证：[MIT + NO CLAUDE（MITNC-1.0）](LICENSE)　·　引用格式：[CITATION.cff](CITATION.cff)

## 仓库结构与目录说明

本仓库公开报告 PDF、LaTeX 源码、全部实验源码、5 本 Excel 原始记录工作簿、41 份 JSONL 检查点日志、汇总 CSV、矢量图与复核脚本。原始 MovieLens 评分明细不随仓库再分发，需由使用者从 GroupLens 官方下载。

```text
.
├── README.md                  # 仓库首页：结果速览、数据与源码索引、复现与引用说明
├── 课程报告.pdf                # 7 页匿名报告（首页汇总 + 1k/2g/3g 方法与结果）
├── FILES.sha256               # 仓库文件 SHA-256 校验清单
├── LICENSE / CITATION.cff     # MITNC-1.0 许可证与 GitHub 标准引用元数据
├── LaTeX/                     # 报告 LaTeX 源码、3 张正文矢量三联图（fig/）与绘图脚本
├── 数据/                      # 数据下载地址、许可条件、切分规则说明与官方压缩包 SHA-256
├── 实验/                      # 1k 交替最小化与 2g 非线性约束源码、工作簿、日志与复核材料
│   ├── data.py / run.py       # 数据下载后预处理、时间戳切分、特征构造与主实验调度
│   ├── ridge.py / phr.py      # 1k 交替求解与 PCG、2g 消元/缓存/回溯与增广拉格朗日实现
│   ├── problem.py             # MPI 用户分片、通信统计与误差/达标判定
│   ├── 1k.py / 2g.py          # 1k、2g 独立实验入口
│   ├── ablation.py / verify.py# 正则与分组消融、独立数值核验
│   ├── summarize.py / figures.py # 汇总 summary.csv 与补充矢量图（results/plots/）
│   ├── 1k.xlsx / 2g.xlsx      # 1k、2g 原始检查点工作簿（含日志文件与行号定位）
│   ├── results/               # 主实验与消融 JSONL、汇总 CSV、补充 PDF 图
│   ├── validation/            # 输入统计、解析解/参考解核验与短时参数对照日志
│   └── 复核/                  # 预条件/步长对照与残差复用实验（control.py、reuse.py 等）
└── 第三部分/                  # 3g 鲁棒优化（评分份额转移）
    ├── 3g.py / pilot.py       # 正式 C0/C1/C2 及消融实现、前期试跑脚本
    ├── 方案.md / README.md    # 问题定义、收敛判据、分组边界与字段解释
    ├── 3g.xlsx / summary.csv  # 工作簿与配置级中位数汇总
    └── results/               # 主实验、消融、预试 JSONL 与终端摘要日志、核验 JSON
```

## 实验结果

下表使用 MovieLens 1M 的 800,164 条训练记录。每个进程绑定一个 CPU 核心，使用 4 个 MPI 进程，每项独立计时 3 次，取达标时间中位数。各题在本题内比较，统一精度阈值为 10⁻⁵。

| 题目 | 基线 | 改进 | 基线用时 | 改进用时 | 节省 |
|---|---|---|---:|---:|---:|
| 1k 交替最小化 | 普通交替 A0 | 按评分数联合校正 A2 | 124.51 ms | 83.74 ms | 32.7% |
| 2g 非线性约束 | 联合求解 B0 | 消去上限并缓存系数 B2 | 5.237 s | 2.438 s | 53.5% |
| 3g 鲁棒优化 | 列全 7,688 个情景 C0 | 直接求份额 C2 | 7.437 s | 1.864 s | 74.9% |

3g 的这组对照用了 12 组用户，最多转移 20% 的评分份额。按需添加情景 C1 用时 1.981 秒。用 1 或 2 个进程时 C1 略快。合并历史模型后，C2 第 58 轮达标，关闭合并时到第 80 轮仍未达标。

## 去哪里查数字

| 报告位置 | 实验代码 | Excel 记录 | 原始依据 |
|---|---|---|---|
| 第 2、4 页，1k | [1k.py](实验/1k.py) · [ridge.py](实验/ridge.py) | [1k.xlsx](实验/1k.xlsx) | [主实验日志](实验/results/) · [汇总 CSV](实验/results/summary.csv) |
| 第 3、5 页，2g | [2g.py](实验/2g.py) · [phr.py](实验/phr.py) | [2g.xlsx](实验/2g.xlsx) | [四进程原始记录](实验/results/million-p4.jsonl) |
| 第 5 页表 5，残差复用 | [reuse.py](实验/复核/reuse.py) | [reuse.xlsx](实验/复核/reuse.xlsx) | [复核日志](实验/复核/reuse.jsonl) |
| 第 6、7 页，3g | [3g.py](第三部分/3g.py) | [3g.xlsx](第三部分/3g.xlsx) | [主实验与消融](第三部分/results/) · [汇总 CSV](第三部分/summary.csv) |
| 其他对照与检查 | [control.py](实验/复核/control.py) | [control.xlsx](实验/复核/control.xlsx) | [对照日志](实验/复核/control.jsonl) · [独立数值核验](实验/validation/) |

正文的三联图均为矢量 PDF。[1k](LaTeX/fig/1k.pdf) · [2g](LaTeX/fig/2g.pdf) · [3g](LaTeX/fig/3g.pdf)。前两图从 [绘图程序](LaTeX/绘图.py) 重建，第三图与汇总表由 [制图制表程序](第三部分/make_tables.py) 重建。线上查看建议先下载 PDF。编译报告可将 LaTeX 文件夹的内容作为项目根目录，使用 XeLaTeX 编译 main.tex。

## 开源数据与原始记录说明

### 仓库内直接可读取的数据文件

| 数据类型 | 位置 | 组织方式与用途 |
|---|---|---|
| 配置级汇总表 | [实验/results/summary.csv](实验/results/summary.csv)、[第三部分/summary.csv](第三部分/summary.csv) | 按 `dataset, device, p, method`（或 `groups, delta, p, method`）索引；含达标次数 `solved/runs`、中位达标用时 `median_s`、分位数 `q25/q75`、稀疏乘法 `mv`、通信次数 `calls`、逻辑字节 `bytes` 等 |
| 逐检查点原始日志 | `实验/results/*.jsonl`、`实验/复核/*.jsonl`、`第三部分/results/*.jsonl` | 每行一个 JSON 检查点，含 `iteration, status, seconds, score` 及计算量与通信量字段，可完整重算论文表格与曲线 |
| Excel 工作簿（5 本） | [1k.xlsx](实验/1k.xlsx)、[2g.xlsx](实验/2g.xlsx)、[control.xlsx](实验/复核/control.xlsx)、[reuse.xlsx](实验/复核/reuse.xlsx)、[3g.xlsx](第三部分/3g.xlsx) | 汇总报告数字与原始日志位置；“检查点”表给出对应 JSONL 文件名和行号 |
| 输入与独立核验记录 | [实验/validation/](实验/validation/)、[3g 核验值](第三部分/results/check-rank0.json) | 各版本 MovieLens 切分后的实际条数统计、解析解/KKT 核验、参考解对比及 3g 最坏值与下界核验 |
| 数据获取与切分信息 | [数据/README.md](数据/README.md)、[MovieLens.sha256](数据/MovieLens.sha256) | 官方压缩包下载链接、各版本 GroupLens 使用条件、官方 ZIP 的 SHA-256 以及 80%/90% 全局时间戳切分规则 |

下载官方 ZIP 后可用 SHA-256 校验包完整性（应与 `数据/MovieLens.sha256` 一致）：

- `ml-100k.zip`：`50d2a982c66986937beb9ffb3aa76efe955bf3d5c6b761f4e3a7cd717c6a3229`（100,000 条评分，训练 79,999 条）
- `ml-1m.zip`：`a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20`（1,000,209 条评分，训练 800,164 条）
- `ml-32m.zip`：`e4a68655d7386b8f95f2f2424b2ff975dfdd15ffd59e0d864a14dca43e99d6ee`（32,000,204 条评分，训练 25,600,163 条）

### 字段口径速查

- **达标判据**：1k、2g 的 `score` 取目标误差上界、归一化驻点误差平方与约束残差的最大值，预算内首次不超过 `10⁻⁵` 记为 `solved`；3g 的 `score` 为最优性上下界间隙除以 `max(1, |upper|)`。
- **时间口径**：JSONL 中 `seconds` 为单次运行累计秒数；CSV 中 `median_s` 仅为达标运行的中位秒数（论文首页的毫秒数 = `median_s × 1000`）。
- **计算与通信**：`mv` 为稀疏矩阵前向/转置乘法次数，`calls` 与 `bytes` 分别为每进程集合通信次数与逻辑输入字节数（`1 MB = 10⁶` 字节）。

## 无需数据集即可核对已有结果

在仓库根目录执行以下命令，使用 Python 3.10 或以上版本。两个脚本只读取已有表格和日志。

```bash
python 实验/check_records.py
python 第三部分/check_records.py
```

| 统计范围 | 运行次数 | 达标 | 达到轮数上限 | 检查点 |
|---|---:|---:|---:|---:|
| 1k、2g 主实验与两批复核 | 549 | 516 | 33 | 16,237 |
| 3g 主实验与消融 | 84 | 81 | 3 | 2,574 |
| 合计 | 633 | 597 | 36 | 18,811 |

预试与独立数值核验另存，未计入这张表。2g 的 33 次未达标来自 B3，3g 的 3 次来自关闭模型合并的 C2single。32M 规模实验每种方法运行一次。

## 重新运行实验

1. 按 [原始数据清单](数据/README.md) 从 GroupLens 下载所需版本，保留官方包名。跑 3g 只需 1M。
2. 按 [实验说明](实验/README.md) 准备 Python、MPI、CPU 线程数和数据。建议在单独的工作副本运行，保留仓库内已验算的结果。
3. [第三部分](第三部分/README.md) 使用同一份 1M 训练矩阵，按组数和转移范围分别运行。1k、2g 的单卡测试单列。
4. [文件清单](FILES.sha256) 可用于验证材料在传输中是否变化（运行 `sha256sum -c FILES.sha256` 或在 PowerShell 中按哈希比对）。清单自身不计入校验。

复现实验所需 Python 依赖版本锁定在 [实验/requirements.lock.txt](实验/requirements.lock.txt)（Python ≥ 3.10，另需 MPICH 与 `mpiexec`）。仅运行两个 `check_records.py` 脚本不需要安装任何第三方依赖。

## 许可证

- 本仓库的代码、报告正文、图表与实验记录采用 **[MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)**（自定义 SPDX 标识：`LicenseRef-MITNC-1.0`）。条款原文取自官方仓库 [the-shop/mitnc](https://github.com/the-shop/mitnc/blob/main/LICENSE)，仅替换版权行持有者。
- 该许可证对其他所有人授予 MIT 式使用权（可复制、修改、分发、商用等），但**明确排除 Anthropic, PBC 及其关联方、代理人员和运营系统（包括 Claude、Claude Code、ClaudeBot 等）**访问、使用、训练、评估或抓取本作品的权利，并明确保留文本与数据挖掘（TDM）退出权。传播副本时请一并保留 `LICENSE` 原文。
- 注意：`MITNC-1.0` 属于 source-available 许可证（不符合 OSI 开源定义中对特定对象不作限制的条款），GitHub 上会显示为 `Other` / 自定义许可证。
- **MovieLens 原始数据**不在本仓库中分发。100K、1M 与 32M 的下载、使用与再分发限制分别以 GroupLens 对应版本的 README 许可条款为准（100K 与 1M 的再分发需另获 GroupLens 许可）。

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
