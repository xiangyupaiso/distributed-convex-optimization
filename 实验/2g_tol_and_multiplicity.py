"""2g 边界实验二：(A) 目标精度容差交叉边界（PHR-ALM vs 指数加权鞍点法 B3）；(B) 约束条数扩展退化边界。

严格执行两项反混杂控制：
  - 子实验 A（精度容差扫描 tol in {5e-2, 2e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5}）：
    构造名义岭回归解具有显著最坏组违背（k=1 时 score > 0.12）的 8 组 QCQP，杜绝 k=1 未更新乘子即撞线的假象；
    同时对比 B3-tight、B3-adaptive、B3-recover 与三档固定步长系数 c_eta in {2, 8, 20}（eta = c_eta / sqrt(T)），
    记录首次达标前真实完成的乘子更新轮数 mw_updates 与最后一项卡住的 KKT 指标 bottleneck。
  - 子实验 B（约束条数 m in {4, 16, 64, 128} 扩展）：
    固定整个 (X, y) 与第一组活跃约束样本及其占比 p_1 = 1/4 不变，仅将剩余 3/4 非活跃样本细分为 m - 1 个非活跃组，
    保证真实最优解与活跃集权重完全不变；同时引入 B0-local (d_t = -g_t / max(1, rho * |A_t|)) 隔离步长缩放与联合耦合。
"""
import argparse
import json
from pathlib import Path
import numpy as np

from qcqp_general import DistributedQCQP, comm, solve_qcqp


def make_tolerance_dataset(N=48000, p=64, m=8, seed=20261227):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(m, dtype=np.int32), N // m)
    G_rand = rng.standard_normal((p, p))
    V, _ = np.linalg.qr(G_rand)
    eigs = np.geomspace(12.0, 1.0, p)
    eigs *= p / np.sum(eigs)
    X = (rng.standard_normal((N, p)) * np.sqrt(eigs)[None, :]) @ V.T

    w_major = np.zeros(p)
    w_major[:16] = 0.75 / np.sqrt(16.0)
    w_worst_a = np.zeros(p)
    w_worst_a[:16] = -0.85 / np.sqrt(16.0)
    w_worst_a[16:32] = 1.55 / np.sqrt(16.0)
    w_worst_b = np.zeros(p)
    w_worst_b[:16] = -0.75 / np.sqrt(16.0)
    w_worst_b[32:48] = -1.45 / np.sqrt(16.0)

    y = X @ w_major + 0.12 * rng.standard_normal(N)
    g0 = group == 0
    g1 = group == 1
    y[g0] = X[g0] @ w_worst_a + 0.35 * rng.standard_normal(np.sum(g0))
    y[g1] = X[g1] @ w_worst_b + 0.32 * rng.standard_normal(np.sum(g1))
    return X, y, group


def make_multiplicity_base(N=64000, p=64, seed=20261228):
    """固定整个 X, y：前 1/4 样本恒为唯一高风险活跃约束组 0，后 3/4 样本为同分布低损失非活跃池。"""
    assert N % 256 == 0
    rng = np.random.default_rng(seed)
    G_rand = rng.standard_normal((p, p))
    V, _ = np.linalg.qr(G_rand)
    eigs = np.geomspace(10.0, 1.0, p)
    eigs *= p / np.sum(eigs)
    X = (rng.standard_normal((N, p)) * np.sqrt(eigs)[None, :]) @ V.T

    n_active = N // 4
    w_inactive = np.zeros(p)
    w_inactive[:12] = 0.60 / np.sqrt(12.0)
    w_active = np.zeros(p)
    w_active[:12] = -0.45 / np.sqrt(12.0)
    w_active[12:28] = 1.35 / np.sqrt(16.0)

    y = np.empty(N, dtype=np.float64)
    y[:n_active] = X[:n_active] @ w_active + 0.38 * rng.standard_normal(n_active)
    # 后 3/4 样本按固定小块生成完全平稳的低噪声响应，确保细分为任意 m-1 组后所有非活跃组损失均远低于活跃组
    y[n_active:] = X[n_active:] @ w_inactive + 0.05 * rng.standard_normal(N - n_active)
    return X, y, n_active


def partition_inactive_groups(N, n_active, m):
    """保持组 0 恒为 [0, n_active) (占比 p_1 = 1/4)，仅将 [n_active, N) 等分为 m - 1 个非活跃组。"""
    group = np.zeros(N, dtype=np.int32)
    rem = N - n_active
    idx = np.arange(rem)
    group[n_active:] = 1 + (idx * (m - 1)) // rem
    return group


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-tol", default="results/2g_tolerance_p4.jsonl")
    parser.add_argument("--output-mult", default="results/2g_multiplicity_p4.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    fp_tol = fp_mult = None
    if comm.rank == 0:
        Path(args.output_tol).parent.mkdir(parents=True, exist_ok=True)
        fp_tol = open(args.output_tol, "w", encoding="utf-8")
        fp_mult = open(args.output_mult, "w", encoding="utf-8")

    # ================= 子实验 A：目标精度容差交叉扫描 =================
    sigma_reg = 0.5
    pack_a = make_tolerance_dataset() if comm.rank == 0 else None
    Xa, ya, ga = comm.bcast(pack_a, root=0)
    prob_a = DistributedQCQP(Xa, ya, ga, lam=sigma_reg * len(ya), alpha=0.5)
    tr_wa, _ = solve_qcqp(prob_a, "B2", tol=1e-2, rho=5.0, outer_limit=3, inner_limit=2000)  # warmup
    init_ell_max_a = float(tr_wa[0]["ell_max"])

    # 先验证 k=1 名义解 score 确实显著大于最宽容差 5e-2
    tr_check, _ = solve_qcqp(prob_a, "B3-tight", tol=1e-5, outer_limit=2, inner_limit=500)
    k1_score = tr_check[1]["score"]
    assert k1_score > 0.08, f"Nominal k=1 score too small ({k1_score}), fails multi-step MW requirement!"

    tols = [5e-2, 2e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5]
    T_outer = 200
    alm_specs = [("B0", None), ("B1", None), ("B2", None), ("B2reuse", None)]
    mw_specs = [
        (m_b3, c_eta / np.sqrt(T_outer), c_eta)
        for m_b3 in ("B3-tight", "B3-adaptive", "B3-recover")
        for c_eta in (2.0, 8.0, 20.0)
    ]

    for eps in tols:
        all_specs = [(m, None, 0.0) for m, _ in alm_specs] + mw_specs
        for rep in range(1, args.repeats + 1):
            rot = all_specs[(rep - 1) % len(all_specs) :] + all_specs[: (rep - 1) % len(all_specs)]
            for m_name, eta_val, c_eta in rot:
                inn_cap = 500 if m_name.startswith("B3") else 2000
                _, end_row = solve_qcqp(
                    prob_a, m_name, tol=eps, rho=5.0, eta=eta_val, outer_limit=T_outer, inner_limit=inn_cap, budget=60.0
                )
                label = f"{m_name}_c{int(c_eta)}" if eta_val is not None else m_name
                end_row["method_variant"] = label
                rec = dict(
                    experiment="2g_tolerance_crossover",
                    N=int(prob_a.N),
                    dim_p=int(prob_a.p),
                    m_groups=8,
                    sigma_reg=sigma_reg,
                    init_ell_max=init_ell_max_a,
                    nominal_k1_score=k1_score,
                    c_eta=c_eta,
                    rep=rep,
                    **end_row,
                )
                if comm.rank == 0:
                    print(json.dumps(rec, allow_nan=False), file=fp_tol, flush=True)
        if comm.rank == 0:
            print(f"[2g-tol] eps={eps} (k1_score={k1_score:.4f}) done", flush=True)

    # ================= 子实验 B：约束条数 m 扩展与单活跃组不变对照 =================
    pack_b = make_multiplicity_base() if comm.rank == 0 else None
    Xb, yb, n_act = comm.bcast(pack_b, root=0)

    for m_cnt in (4, 16, 64, 128):
        gb = partition_inactive_groups(len(yb), n_act, m_cnt)
        prob_b = DistributedQCQP(Xb, yb, gb, lam=sigma_reg * len(yb), alpha=0.5)
        methods_b = ["B0", "B0-local", "B0cache", "B1", "B2", "B2reuse"]
        for rep in range(1, args.repeats + 1):
            rot_b = methods_b[(rep - 1) % len(methods_b) :] + methods_b[: (rep - 1) % len(methods_b)]
            for m_name in rot_b:
                _, end_row = solve_qcqp(prob_b, m_name, tol=1e-5, rho=5.0, outer_limit=200, inner_limit=2000, budget=90.0)
                rec = dict(
                    experiment="2g_constraint_multiplicity",
                    N=int(prob_b.N),
                    dim_p=int(prob_b.p),
                    m_groups=m_cnt,
                    sigma_reg=sigma_reg,
                    active_group_share=float(prob_b.share[0]),
                    rep=rep,
                    **end_row,
                )
                if comm.rank == 0:
                    print(json.dumps(rec, allow_nan=False), file=fp_mult, flush=True)
        if comm.rank == 0:
            print(f"[2g-mult] m={m_cnt} p1={prob_b.share[0]:.4f} done", flush=True)

    if fp_tol:
        fp_tol.close()
        fp_mult.close()


if __name__ == "__main__":
    main()
