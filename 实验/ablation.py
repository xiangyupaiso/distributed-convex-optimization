"""2G 按电影分组。只使用 ml-1m 训练分片。"""
import json
import numpy as np

with np.load("data/ml-1m.npz") as raw:
    data = dict(raw)

# 按训练电影度数分组，同一用户可以向多组贡献评分。
degrees = np.bincount(data["i"])
bins = [50, 150, 500]
pop = np.searchsorted(bins, degrees, side="right").astype(np.int32)
np.savez("data/ml-1m-pop.npz", **data, item_group=pop)
print(json.dumps(dict(dataset="ml-1m-pop", bins=bins, N=len(data["u"]),
                      movies_by_group=np.bincount(pop).tolist(),
                      ratings_by_group=np.bincount(pop[data["i"]]).tolist())))
