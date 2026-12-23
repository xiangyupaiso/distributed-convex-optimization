"""在实验目录执行 mpiexec -n 4 python verify.py。仅需已有 data/ml-100k.npz。"""
import json
from types import SimpleNamespace

import numpy as np

from data import synthetic
from phr import project
from problem import MPI, Problem, comm
from ridge import Ridge
from run import Log


def error(x, y, atol=1e-10):
    delta = float(np.max(np.abs(np.asarray(x) - y)))
    if not delta <= atol:
        raise AssertionError(f"max absolute error {delta} exceeds {atol}")
    return delta


def verify(data):
    p = Problem(data, "cpu")
    p.start(np.inf)
    s = Ridge(p)
    s.weights(np.ones_like(p.share))
    a, r = s.point(np.zeros(p.n))
    bt = r / s.E
    rhs = p.lb * (p.G.T @ bt) - p.la * p.reduce(a.sum(axis=0))
    stats = dict(rhs_error=error(rhs, p.G.T @ (-s.deg * bt), 1e-8))

    z0 = np.r_[a.ravel(), bt]
    values = [p.check(z0)["objective"]]
    for method, scale in (("A1", np.ones(p.n)), ("A2", s.deg / s.E)):
        M = p.m * p.la * np.eye(p.d) + p.lb * p.G.T @ (scale[:, None] * p.G)
        c = np.linalg.solve(M, rhs)
        b = bt - scale * (p.G @ c)
        z = np.r_[(a + c).ravel(), b]
        values.append(p.check(z)["objective"])
        if method == "A1":
            change = p.reduce(abs(p.apply(z) - p.apply(z0)).max(), MPI.MAX)
            stats["prediction_error"] = error(change, 0.)
            error(values[0] - values[1], c @ M @ c / (2 * p.N))

        # 实际实现只保存 b，在下一轮重算 a。核对下一配对点的目标及证书。
        rows = []

        def record(info, k, *_):
            rows.append(info)
            return k == 2

        s.alternate(method, SimpleNamespace(tol=-1., record=record))
        anew, _ = s.point(b)
        direct = p.check(np.r_[anew.ravel(), b])
        stats[method + "_next_error"] = max(error(rows[-1][key], direct[key])
                                            for key in ("objective", "gap", "lower"))
    if max(np.diff(values)) > 1e-11:
        raise AssertionError(f"Expected F(A2) <= F(A1) <= F(A0), got {values}")
    if p.star is not None:
        error(values[-1], data["opt"])
    stats["one_step"] = dict(zip(("A0", "A1", "A2"), values))

    # 用非零电影偏置检查符号和交叉项。负阈值强制走快速公式。
    a, r = s.point(bt)
    z = np.r_[a.ravel(), bt]
    direct = p.check(z)
    fast = s.paired(a, bt, r, 2, SimpleNamespace(tol=-1., record=lambda info, *_: info))
    stats["paired_error"] = max(error(fast[k], direct[k]) for k in ("objective", "gap", "lower"))
    stats["gradient_error"] = error(p.grad(z, p.share)[p.l:], -r / p.N)

    p.diagonal()
    loss, reg = p.loss(z), p.reg(z)
    v = -p.grad(z, .5 * p.share + project(.5 * p.share + loss)) / p.diag
    d1, d2, r1, r2 = p.poly(z, v)
    stats["poly_error"] = 0.
    for step in (1., .5, .125):
        trial = z + step * v
        stats["poly_error"] = max(stats["poly_error"],
                                  error(loss + step * (d1 + step * d2), p.loss(trial)),
                                  error(reg + step * (r1 + step * r2), p.reg(trial)))
    return stats


def infeasible():
    # 两组残差分别为 ±1，零点的电影梯度为零。第二个反例仅原始违反量超标。
    users = np.arange(4, dtype=np.int32)
    p = Problem(dict(u=users, i=users * 0, y=np.array([1., 1., -1., -1.]),
                     G=np.zeros((1, 1)), group=users // 2), "cpu")
    p.start(np.inf)
    log = Log(p, "B2", {}, 1e-5, None)
    for violation in (.1, 1.5e-5, 0.):
        info = p.check(p.zero, .5 - violation, np.array([.25, .25]))
        error(info["gap"], 0.)
        error(info["primal"], violation)
        if log.record(info, 1, 0, 0) != (violation == 0.):
            raise AssertionError("Incorrect feasibility decision")
    return [dict(gap=r["gap"], primal=r["primal"], status=r["status"]) for r in log.rows]


if __name__ == "__main__":
    report = dict(p=comm.size, projection_error=error(project(np.array([1., -1., 1.])), [.25, 0., .25]))
    with np.load("data/ml-100k.npz") as data:
        report["ml-100k"] = verify(data)
    report["a-pos-64-0.1"] = verify(synthetic("a-pos-64-0.1"))
    report["feasibility"] = infeasible()
    if comm.rank == 0:
        print(json.dumps(report, allow_nan=False))
