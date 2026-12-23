"""小规模独立验算。用法：python reference.py a-pos-32-0.1 b-32-2"""
import json
import sys

import cvxpy as cp
import numpy as np


def check(name, data):
    u, i, y, G, group = (data[k] for k in ("u", "i", "y", "G", "group"))
    la, lb = float(data.get("la", 10)), float(data.get("lb", 10))
    m, n, d, N = len(group), *G.shape, len(y)
    g = group[u]
    counts = np.bincount(g)
    assert counts.min() > 0 and len(u) == len(i) == N
    a, b, t = cp.Variable((m, d)), cp.Variable(n), cp.Variable()
    e = cp.sum(cp.multiply(a[u, :], G[i]), axis=1) + b[i] - y
    reg = (la * cp.sum_squares(a) + lb * cp.sum_squares(b)) / (2 * N)
    avg = cp.sum_squares(e) / (2 * N)
    losses = [cp.sum_squares(e[g == j]) / (2 * size) for j, size in enumerate(counts)]
    for task, obj, cons in (("1k", reg + avg, []),
                            ("2g", reg + (avg + t) / 2, [loss <= t for loss in losses])):
        problem = cp.Problem(cp.Minimize(obj), cons)
        exact = float(data["opt"]) if "opt" in data else None
        if task == "1k" and name.startswith("b-"):
            # B 算例的行列信号正交，两侧正则恰等于各自度数，岭回归均缩小一半。
            exact = float(y @ y) / (4 * N)
        row = dict(dataset=name, task=task, m=m, n=n, d=d, N=N, J=len(counts),
                   la=la, lb=lb, solver="CLARABEL", exact=exact, objective=None, abs_error=None)
        try:
            val = problem.solve(solver="CLARABEL", tol_gap_abs=1e-10, tol_gap_rel=1e-10,
                                tol_feas=1e-10)
            row["status"] = problem.status
            if val is not None and np.isfinite(val):
                row["objective"] = float(val)
                if exact is not None:
                    row["abs_error"] = abs(float(val) - exact)
                if cons:
                    row["violation"] = max(0., max(float(x.value) for x in losses) - float(t.value))
        except cp.error.SolverError as exc:
            row.update(status="solver_error", error=str(exc))
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        with np.load(f"data/{name}.npz") as data:
            check(name, data)
