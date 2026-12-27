"""3g 补充实验。12 个等权组，比较极点枚举与紧凑求解在 80 轮内的表现。"""
import argparse
import json
from pathlib import Path
import numpy as np

from robust_general import (
    DistributedRobustProblem,
    comm,
    enumerate_tv_vertices,
    run_robust_decomposition,
    solve_master_csc,
    theoretical_uniform_vertex_count,
    worst_tv_oracle,
)


def make_multienv_dataset(N=48000, p=48, m=12, seed=20261225):
    assert N % m == 0
    rng = np.random.default_rng(seed + m)
    group = np.repeat(np.arange(m, dtype=np.int32), N // m)
    X = rng.standard_normal((N, p))
    X /= np.sqrt(np.mean(X ** 2, axis=0, keepdims=True))

    w_center = rng.standard_normal(p) * 0.4
    y = np.empty(N, dtype=np.float64)
    for j in range(m):
        shift = np.zeros(p)
        shift[(2 * j) % p] = 1.1 * ((-1) ** j)
        shift[(2 * j + 1) % p] = 0.75 * (j / max(1, m - 1))
        noise_scale = 0.15 + 0.35 * (j < max(2, m // 4))
        mask = group == j
        y[mask] = X[mask] @ (w_center + shift) + noise_scale * rng.standard_normal(np.sum(mask))
    return X, y, group


def run_all_self_checks():
    """核对极点计数、主问题对偶、加权回归和组合模型的误差界。"""
    rng = np.random.default_rng(42)

    # T7: 均匀 TV 极点计数精确组合定理 + 整数跳变验证
    if comm.rank == 0:
        for m in (4, 6, 8, 10):
            p0 = np.ones(m) / m
            for q in (1, 2):
                for d_val in (q / m, (q + 0.5) / m, (q - 0.01) / m, (q + 0.01) / m):
                    W, cnt, _ = enumerate_tv_vertices(p0, d_val, max_vertices=50000)
                    theo = theoretical_uniform_vertex_count(m, d_val)
                    assert cnt == theo and len(W) == theo, f"T7 failed at m={m}, delta={d_val}: {cnt} != {theo}"

        # T2 & T3 & T4: 异质损失下贪心分离 vs 全枚举，以及 C0/C2 固定历史主问题目标与证书一致性
        for p0 in (np.array([0.5, 0.25, 0.15, 0.10]), np.ones(6) / 6.0):
            for d_val in (0.0, 0.12, 0.25, 0.45):
                W, _, _ = enumerate_tv_vertices(p0, d_val)
                L = rng.uniform(0.1, 2.0, size=(len(p0), 5))
                r = rng.uniform(0.0, 0.5, size=5)
                for col in range(5):
                    w_g, _, _ = worst_tv_oracle(p0, d_val, L[:, col])
                    assert abs(float(w_g @ L[:, col]) - float(np.max(W @ L[:, col]))) <= 1e-11, "T2 failed"
                res0 = solve_master_csc("C0", p0, d_val, L, r, W.copy())
                res2 = solve_master_csc("C2", p0, d_val, L, r, None)
                assert abs(res0["M_val"] - res2["M_val"]) <= 1e-8, "T3 failed"
                for rx in (res0, res2):
                    assert rx["M_plus"] - rx["M_minus"] <= 1e-7, f"T4 failed: {rx['M_plus'] - rx['M_minus']}"

    # T1, T5, T6, T9: 异质 Hessian 小规模回归实例（不同组协方差严格不同）
    Xs, ys, gs = (make_multienv_dataset(N=1200, p=12, m=4, seed=99) if comm.rank == 0 else (None, None, None))
    Xs, ys, gs = comm.bcast((Xs, ys, gs), root=0)
    # 令第 0 组特征放大 2.5 倍以构造不同组不同 Hessian
    Xs = Xs.copy()
    Xs[gs == 0] *= 2.5
    prob = DistributedRobustProblem(Xs, ys, gs, lam=5.0)

    # T1: delta = 0 严格退化为名义总体岭回归 (1/(2N))||Xz - y||^2 + (lam/(2N))||z||^2
    _, row0, _ = run_robust_decomposition(prob, "C2", delta=0.0, tol=1e-7, max_outer=10)
    z_direct = np.linalg.solve(Xs.T @ Xs + 5.0 * np.eye(12), Xs.T @ ys)
    f_direct = (np.sum((Xs @ z_direct - ys) ** 2) + 5.0 * float(z_direct @ z_direct)) / (2.0 * len(ys))
    assert abs(row0["upper_recover"] - f_direct) <= 1e-7, f"T1 failed: {row0['upper_recover']} vs {f_direct}"

    # T5, T6 & C0/C2 一致性
    ends = {}
    for m_name in ("C0", "C2"):
        tr, end_r, _ = run_robust_decomposition(prob, m_name, delta=0.20, tol=1e-5, max_outer=40)
        ends[m_name] = end_r
        for step_r in tr:
            assert step_r["inner_cert"] <= 1e-8, f"T5 failed: {step_r['inner_cert']}"
            assert step_r["F_combo"] <= step_r["master_M_plus"] + 1e-8, f"T6 failed: {step_r['F_combo']} > {step_r['master_M_plus']}"
    assert abs(ends["C0"]["upper_recover"] - ends["C2"]["upper_recover"]) <= 1e-5
    if comm.rank == 0:
        print(json.dumps(dict(self_check_3g="T1_to_T7_T9_ok", p=comm.size, opt_val=ends["C2"]["upper_recover"])), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "phase"], default="phase")
    parser.add_argument("--output", type=Path, default=Path("rerun/systematic/3g_phase_p4.jsonl"))
    args = parser.parse_args()
    if args.mode == "check":
        run_all_self_checks()
        return
    if comm.size != 4:
        parser.error("合成实验使用 4 个进程")
    if comm.bcast(args.output.exists() if comm.rank == 0 else None, root=0):
        parser.error(f"输出已存在，请指定新文件：{args.output}")

    run_all_self_checks()
    pack = make_multienv_dataset() if comm.rank == 0 else None
    X, y, group = comm.bcast(pack, root=0)
    prob = DistributedRobustProblem(X, y, group, lam=10.0)
    run_robust_decomposition(prob, "C2", delta=0.1, tol=1e-3, max_outer=5)  # warmup

    out_fp = None
    if comm.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out_fp = args.output.open("x", encoding="utf-8")
    # 保留原批次中两种方法的相对顺序。
    for rep in range(1, 4):
        methods = ("C0", "C2") if rep == 1 else ("C2", "C0")
        for method in methods:
            _, end_r, _ = run_robust_decomposition(
                prob, method, delta=0.25, tol=1e-5, max_outer=80, budget=60.0, max_vertices=50000
            )
            if out_fp:
                rec = dict(
                    experiment="3g_vertex_phase", budget_type="integer_budget", q_base=3,
                    theoretical_vertices=theoretical_uniform_vertex_count(12, 0.25),
                    N=len(y), dim_p=X.shape[1], rep=rep, **end_r,
                )
                print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
