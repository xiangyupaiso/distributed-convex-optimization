"""3g 边界实验一：TV 不确定集极点数量组合爆炸相变定理核验与主从阿姆达尔并行扩展边界。

包含三部分严谨验证：
  1. 10 项正确性门槛自检 (T1-T9)：delta=0 退化、贪心分离 vs 全枚举、C0/C1/C2 固定历史 LP 一致性、
     M_k^+ - M_k^- <= 1e-7 主问题对偶证书、PCG 真实强凸证书、F(bar_z) <= M_k^+ 凸组合强凸改善界、
     均匀 TV 球整数/非整数精确组合极点计数定理及分布式多进程数值一致性；
  2. 纯极点相变曲线与分布式端到端相变实验：扫描环境维度 m in {4, 6, 8, 10, 12, 14, 16}，
     配对相同整数阶 q 的整数预算 delta = q/m 与半整数预算 delta = (q+0.5)/m（加非均匀 Dirichlet p_0 对照，
     以及 m*delta = q - eps, q, q + eps 的阶跃微观验证）；
  3. 强扩展与阿姆达尔定律实验：在 C0 可枚举的 m in {4, 12}（以及 C1/C2 在 m = 16）上运行 P in {1, 2, 4}，
     同时报告固定精度达标加速比与固定迭代工作量加速比，对比理想阿姆达尔上界 1 / (s + (1-s)/P)。
"""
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
    """执行审稿要求的 T1-T7、T9 严格自检（T8 在折点脚本核验，T10 在加州房价脚本核验）。"""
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

        # T2 & T3 & T4: 异质损失下贪心分离 vs 全枚举，以及 C0/C1/C2 固定历史主问题目标与证书一致性
        for p0 in (np.array([0.5, 0.25, 0.15, 0.10]), np.ones(6) / 6.0):
            for d_val in (0.0, 0.12, 0.25, 0.45):
                W, _, _ = enumerate_tv_vertices(p0, d_val)
                L = rng.uniform(0.1, 2.0, size=(len(p0), 5))
                r = rng.uniform(0.0, 0.5, size=5)
                for col in range(5):
                    w_g, _, _ = worst_tv_oracle(p0, d_val, L[:, col])
                    assert abs(float(w_g @ L[:, col]) - float(np.max(W @ L[:, col]))) <= 1e-11, "T2 failed"
                res0 = solve_master_csc("C0", p0, d_val, L, r, W.copy())
                res1 = solve_master_csc("C1", p0, d_val, L, r, p0[None, :].copy())
                res2 = solve_master_csc("C2", p0, d_val, L, r, None)
                assert abs(res0["M_val"] - res1["M_val"]) <= 1e-8 and abs(res0["M_val"] - res2["M_val"]) <= 1e-8, "T3 failed"
                for rx in (res0, res1, res2):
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

    # T5, T6 & C0/C1/C2 一致性
    ends = {}
    for m_name in ("C0", "C1", "C2"):
        tr, end_r, _ = run_robust_decomposition(prob, m_name, delta=0.20, tol=1e-5, max_outer=40)
        ends[m_name] = end_r
        for step_r in tr:
            assert step_r["inner_cert"] <= 1e-8, f"T5 failed: {step_r['inner_cert']}"
            assert step_r["F_combo"] <= step_r["master_M_plus"] + 1e-8, f"T6 failed: {step_r['F_combo']} > {step_r['master_M_plus']}"
    assert abs(ends["C0"]["upper_recover"] - ends["C2"]["upper_recover"]) <= 1e-5
    assert abs(ends["C1"]["upper_recover"] - ends["C2"]["upper_recover"]) <= 1e-5
    if comm.rank == 0:
        print(json.dumps(dict(self_check_3g="T1_to_T7_T9_ok", p=comm.size, opt_val=ends["C2"]["upper_recover"])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["check", "phase", "scaling"], default="phase")
    parser.add_argument("--output", default="results/3g_phase_p4.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    run_all_self_checks()
    if args.mode == "check":
        return

    out_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "w", encoding="utf-8")

    if args.mode == "phase":
        # 1. 微观纯枚举阶跃实验（m=12, q=2 附近 m*delta = 1.99, 2.00, 2.01）
        if comm.rank == 0:
            p0_12 = np.ones(12) / 12.0
            for md in (1.99, 2.00, 2.01, 2.50, 2.99, 3.00, 3.01):
                W, cnt, dt = enumerate_tv_vertices(p0_12, md / 12.0, max_vertices=60000)
                print(
                    json.dumps(
                        dict(
                            experiment="3g_pure_vertex_jump",
                            m=12,
                            m_delta=md,
                            delta=md / 12.0,
                            exact_vertices=cnt,
                            formula_vertices=theoretical_uniform_vertex_count(12, md / 12.0),
                            enum_seconds=dt,
                        )
                    ),
                    file=out_fp,
                    flush=True,
                )

        # 2. 分布式回归端到端维度相变：固定 q = floor(m/4) >= 1，配对整数预算 q/m 与半整数预算 (q+0.5)/m
        for m in (4, 6, 8, 10, 12, 14, 16):
            N_m = 48000 if m != 14 else 47992  # 保证被 m 整除（均匀 p0）
            N_m = (48000 // m) * m
            pack = make_multienv_dataset(N=N_m, p=48, m=m) if comm.rank == 0 else None
            X, y, group = comm.bcast(pack, root=0)
            prob = DistributedRobustProblem(X, y, group, lam=10.0)
            run_robust_decomposition(prob, "C2", delta=0.1, tol=1e-3, max_outer=5)  # warmup

            q_pair = max(1, m // 3) if m <= 10 else 3  # m=12: q=3 -> 整数 2640 vs 半整数 21120；m=14: q=3 -> 4004 vs 40040；m=16: q=4 -> 29120 vs 320320 (>50k 触发保护！)
            for kind, d_val in (("integer_budget", q_pair / m), ("half_integer_budget", (q_pair + 0.5) / m)):
                theo_v = theoretical_uniform_vertex_count(m, d_val)
                methods = ["C0", "C1", "C2"]
                for rep in range(1, args.repeats + 1):
                    rot = methods[(rep - 1) % 3 :] + methods[: (rep - 1) % 3]
                    for m_name in rot:
                        _, end_r, _ = run_robust_decomposition(
                            prob, m_name, delta=d_val, tol=1e-5, max_outer=80, budget=60.0, max_vertices=50000
                        )
                        rec = dict(
                            experiment="3g_vertex_phase",
                            budget_type=kind,
                            q_base=q_pair,
                            theoretical_vertices=theo_v,
                            N=N_m,
                            dim_p=48,
                            rep=rep,
                            **end_r,
                        )
                        if comm.rank == 0:
                            print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
                if comm.rank == 0:
                    print(f"[3g-phase] m={m} {kind} delta={d_val:.4f} theo_V={theo_v} done", flush=True)

    elif args.mode == "scaling":
        # 阿姆达尔强扩展实验（分别在 m=4 低协调开销、m=12 半整数 21,120 极点高协调开销、m=16 超保护阈值上测 P=1,2,4）
        for m, d_val, fixed_k in [(4, 1.5 / 4.0, 12), (12, 3.5 / 12.0, 25), (16, 4.5 / 16.0, 25)]:
            N_m = (72000 // m) * m
            pack = make_multienv_dataset(N=N_m, p=60, m=m, seed=20261230) if comm.rank == 0 else None
            X, y, group = comm.bcast(pack, root=0)
            prob = DistributedRobustProblem(X, y, group, lam=10.0)
            run_robust_decomposition(prob, "C2", delta=d_val, tol=1e-3, max_outer=4)

            for run_mode in ("to_tol", "fixed_iters"):
                methods = ["C0", "C1", "C2"]
                for rep in range(1, args.repeats + 1):
                    rot = methods[(rep - 1) % 3 :] + methods[: (rep - 1) % 3]
                    for m_name in rot:
                        _, end_r, _ = run_robust_decomposition(
                            prob,
                            m_name,
                            delta=d_val,
                            tol=1e-5,
                            max_outer=80,
                            budget=60.0,
                            max_vertices=50000,
                            fixed_outer_iters=(fixed_k if run_mode == "fixed_iters" else None),
                        )
                        rec = dict(
                            experiment="3g_amdahl_scaling",
                            scaling_mode=run_mode,
                            theoretical_vertices=theoretical_uniform_vertex_count(m, d_val),
                            N=N_m,
                            dim_p=60,
                            rep=rep,
                            **end_r,
                        )
                        if comm.rank == 0:
                            print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
            if comm.rank == 0:
                print(f"[3g-scaling] p={comm.size} m={m} done", flush=True)

    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
