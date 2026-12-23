"""python real_reference.py  独立核验 ML-100K 训练目标，单进程，不参与计时排名。"""
import json

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, diags, vstack
from scipy.sparse.linalg import lsmr


def main():
    with np.load("data/ml-100k.npz") as data:
        u, i, y, G, group = (data[k] for k in ("u", "i", "y", "G", "group"))
    m, n, d, N = len(group), *G.shape, len(y)
    g, lam = group[u], 10.
    counts = np.bincount(g)
    p = counts / N
    assert len(p) == 4 and counts.min() > 0 and len(u) == len(i) == N
    r, c = np.nonzero(G[i])
    X = csr_matrix((np.r_[G[i[r], c], np.ones(N)],
                    (np.r_[r, np.arange(N)], np.r_[d*u[r]+c, m*d+i])), shape=(N, m*d+n))
    penalty = diags(np.full(X.shape[1], np.sqrt(lam)))
    stops = []

    def fit(q):
        w = np.ones(N) if q is None else (.5 + q/p)[g]
        root = np.sqrt(w)
        # 只对观测加权。增广后再做列归一化，连正则块一起换元。
        A = vstack((X.multiply(root[:, None]), penalty), format="csr")
        scale = 1 / np.sqrt(A.power(2).sum(axis=0).A1)
        rhs = np.r_[root*y, np.zeros(X.shape[1])]
        x, stop = lsmr(A.multiply(scale).tocsr(), rhs, atol=1e-13, btol=1e-13)[:2]
        stops.append(int(stop))
        z = scale*x
        e = X @ z - y
        ell = np.bincount(g, weights=e*e) / (2*counts)
        reg = lam * (z @ z) / (2*N)
        value = reg + w @ (e*e) / (2*N)
        grad = X.T @ (w*e) + lam*z
        # 未除 N 的梯度。强凸性给出本次加权最小值相对 value 的最大下偏量。
        return value, ell, reg, (grad @ grad) / (2*N*lam)

    def negative_dual(q):
        value, ell, _, _ = fit(q)
        return -value, -ell

    for task in ("1k", "2g"):
        stops.clear()
        q, solver, extra = None, "LSMR", {}
        if task == "2g":
            solver = "SLSQP+LSMR"
            eq = dict(type="eq", fun=lambda q: q.sum()-.5, jac=lambda q: np.ones_like(q))
            res = minimize(negative_dual, .5*p, jac=True, method="SLSQP", bounds=[(0., .5)]*4,
                           constraints=eq, options=dict(ftol=1e-14, maxiter=100))
            q = np.maximum(res.x, 0.)
            q *= .5/q.sum()
            assert abs(q.sum()-.5) < 1e-14 and q.min() >= 0
            extra = dict(slsqp_status=int(res.status), message=res.message, slsqp_steps=int(res.nit))
        value, ell, reg, correction = fit(q)
        upper = reg + (p @ ell if q is None else .5*(p @ ell + ell.max()))
        lower = value - correction
        assert lower <= upper + 1e-12
        gap = correction if q is None else correction + q @ (ell.max()-ell)
        ok = gap <= 1e-7 and all(s in (0, 1, 2, 4, 5) for s in stops)
        if q is not None:
            ok = ok and res.success
        row = dict(dataset="ml-100k", task=task, N=N, m=m, n=n, d=d, la=lam, lb=lam,
                   solver=solver, status="solved" if ok else "check", objective=upper,
                   lower=lower, gap=gap, dual=None if q is None else q.tolist(), ell=ell.tolist(),
                   weighted_objective=value, inner_bound=correction, solves=len(stops),
                   lsmr_stops=stops, **extra)
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
