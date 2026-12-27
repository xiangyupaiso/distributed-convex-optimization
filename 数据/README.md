# 数据来源与切分

原始评分来自 [GroupLens](https://grouplens.org/datasets/movielens/)。请从发布方下载压缩包，按原文件名保存到 `实验/data/`。只复现第三部分时，下载 1M 即可。跨领域公开基准（航班、超导、加州房价）的下载、转换与校验见 [公开数据集说明](公开数据集.md)。

| 版本 | 压缩包 | 许可和说明 | 全部记录 | 训练记录 | 校验和与切分时间 |
|---|---|---|---:|---:|---|
| 100K | [ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip) | [100K README](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) | 100,000 | 79,999 | [统计记录](../实验/validation/ml-100k.jsonl) |
| 1M | [ml-1m.zip](https://files.grouplens.org/datasets/movielens/ml-1m.zip) | [1M README](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt) | 1,000,209 | 800,164 | [统计记录](../实验/validation/ml-1m.jsonl) |
| 32M | [ml-32m.zip](https://files.grouplens.org/datasets/movielens/ml-32m.zip) | [32M README](https://files.grouplens.org/datasets/movielens/ml-32m-README.html) | 32,000,204 | 25,600,163 | [统计记录](../实验/validation/ml-32m.jsonl) |

100K 与 1M 的再分发需另获许可，32M 若再分发须沿用其许可条件。仓库提供获取方式、实际下载包的 [SHA-256 记录](MovieLens.sha256)、特征构造、汇总和实验原始日志，不包含个人评分明细或训练矩阵。

[数据程序](../实验/data.py) 以全局第 80%、90% 位置的时间戳切分，同一秒的记录归入较晚区间。训练期均值用于评分中心化，片种标签归一化并加常数项。算法计时只使用训练矩阵。各组按训练期用户活跃度或电影热度划分。

各题的合成样本由实验脚本直接生成。1K [改变正则强度](../实验/1k_coupling_regime.py)，2G 分别[改变组数](../实验/2g_tol_and_multiplicity.py)和[改变罚参数](../实验/2g_stiffness_cache.py)，3G 使用 [12 组等权样本](../第三部分/3g_vertex_phase.py)。运行命令见 [1K 和 2G](../实验/README.md) 与 [3G](../第三部分/README.md)。
