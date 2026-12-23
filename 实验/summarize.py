"""核对每个检查点和达标判据，汇总达标成本。只读入 results 根目录的正式日志。"""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import numpy as np

root = Path("results")
groups = defaultdict(lambda: defaultdict(list))
bounds = defaultdict(list)
checked = 0
for file in sorted(root.glob("*.jsonl")):
    for line in file.read_text().splitlines():
        x = json.loads(line)
        name, m = x["dataset"], x["method"]
        key = (name, x["device"], x["p"], m, x["tol"], x["budget"], x["la"], x["lb"], x["rho"], x["eta"])
        rows = groups[key][x["rep"]]
        assert x["seconds"] >= 0 and x["lower"] <= x["objective"]+1e-12
        vals = [x[k] for k in x if isinstance(x[k], (float,int))]
        assert np.isfinite(vals).all()
        assert x["calls"] == x["bytes"] == 0 if x["p"] == 1 else x["bytes"] >= x["calls"]*8
        if rows:
            assert rows[-1]["status"] == "running" and rows[-1]["iteration"] < x["iteration"]
            for k in ("work","calls","bytes","seconds","inner","backtracks"):
                assert rows[-1][k] <= x[k], (file,k)
        else:
            assert x["iteration"] == 0
        gap = (x["objective"]-x["lower"])/max(1.,abs(x["objective"]))
        assert abs(gap-x["gap"]) < 1e-10
        residuals = [x["gap"], x["stationarity"]**2]
        if m.startswith("B"):
            ell, y = np.array(x["ell"]), np.array(x["dual"])
            tests = (max(0.,ell.max()-x["t"]), abs(y.sum()-.5), max(0.,-y.min()),
                     max(abs(y*(ell-x["t"]))))
            for k, v in zip(("primal","mass","negative","comp"),tests):
                assert abs(v-x[k]) < 1e-11
            residuals.extend(tests)
        assert abs(max(residuals)-x["score"]) < 1e-10
        assert (x["status"]=="solved") == (x["score"] <= x["tol"] and x["seconds"] < x["budget"])
        bounds[name,m[0]].append((x["lower"],x["objective"]))
        rows.append(x)
        checked += 1

for (name, chapter), pairs in bounds.items():
    lo, hi = max(p[0] for p in pairs), min(p[1] for p in pairs)
    assert lo <= hi+1e-10, (name,chapter,lo,hi)
    if not name.startswith("ml-"):
        with np.load("data/"+name+".npz") as arrays:
            assert lo-1e-10 <= float(arrays["opt"]) <= hi+1e-10
    path = Path("data/real-reference.jsonl")
    if name == "ml-100k" and path.exists():
        ref = next(json.loads(line) for line in path.read_text().splitlines()
                   if json.loads(line)["task"] == ("1k" if chapter=="A" else "2g"))
        assert lo <= ref["objective"]+1e-9 and ref["lower"] <= hi+1e-9

cols = ("iteration","inner","backtracks","prep","work","mv","solves","calls","bytes","wait",
        "objective","lower","gap","score","primal","comp","mass","stationarity","error","last_gap")
summary = []
for key, runs in sorted(groups.items()):
    name,device,p,m,tol,budget,la,lb,rho,eta = key
    final = [rows[-1] for rows in runs.values()]
    assert all(x["status"] != "running" for x in final)
    times = [x["seconds"] for x in final if x["status"]=="solved"]
    q = np.percentile(times,[25,50,75]) if times else ("","","")
    rec = dict(dataset=name,device=device,p=p,method=m,tol=tol,budget=budget,la=la,lb=lb,rho=rho,eta=eta,
               solved=len(times),runs=len(final),q25=q[0],median_s=q[1],q75=q[2],
               stop="|".join(sorted({x["status"] for x in final})))
    for k in cols:
        rec[k] = median(x[k] for x in final) if k in final[0] else ""
    for eps in (1e-3,1e-4,1e-5):
        hits = [next((x["seconds"] for x in rows if x["score"]<=eps and x["seconds"]<budget),None)
                for rows in runs.values()]
        rec[f"hit_{eps:g}"] = median(hits) if None not in hits else ""
    summary.append(rec)
with (root/"summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=summary[0])
    writer.writeheader()
    writer.writerows(summary)
print(json.dumps(dict(checkpoints=checked, settings=len(summary), runs=sum(x["runs"] for x in summary),
                      solved=sum(x["solved"] for x in summary), bounds=len(bounds))))
