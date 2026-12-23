"""从 ml-1m 已锁定的训练分片构造正则和分组敏感性实验，不读取测试段。"""
import json
import numpy as np

with np.load("data/ml-1m.npz") as raw:
    data = dict(raw)

for lam in [1., 100.]:
    name = f"ml-1m-reg{int(lam)}"
    np.savez("data/"+name+".npz", **data, la=lam, lb=lam)
    print(json.dumps(dict(dataset=name, N=len(data["u"]), la=lam, lb=lam)))

# 按训练电影度数分组，同一用户可以向多组贡献评分。
degrees = np.bincount(data["i"])
bins = [50, 150, 500]
pop = np.searchsorted(bins, degrees, side="right").astype(np.int32)
np.savez("data/ml-1m-pop.npz", **data, item_group=pop)
print(json.dumps(dict(dataset="ml-1m-pop", bins=bins, N=len(data["u"]),
                      movies_by_group=np.bincount(pop).tolist(),
                      ratings_by_group=np.bincount(pop[data["i"]]).tolist())))
