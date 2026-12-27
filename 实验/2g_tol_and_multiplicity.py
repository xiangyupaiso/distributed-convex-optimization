"""表 2.3：固定前四分之一的样本为第一组，比较组数变化对联合更新和消元的影响。"""
import argparse
import json
from pathlib import Path
import numpy as np

from qcqp_general import DistributedQCQP, comm, solve_qcqp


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
    parser.add_argument("--output", "--output-mult", default=f"rerun/systematic/2g_multiplicity_p{comm.size}.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    out_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "x", encoding="utf-8")

    sigma_reg = 0.5
    methods = ["B0", "B1"]
    pack = make_multiplicity_base() if comm.rank == 0 else None
    X, y, n_act = comm.bcast(pack, root=0)

    for m_cnt in (4, 16, 64, 128):
        group = partition_inactive_groups(len(y), n_act, m_cnt)
        prob = DistributedQCQP(X, y, group, lam=sigma_reg * len(y), alpha=0.5)
        for rep in range(1, args.repeats + 1):
            rot = methods[(rep - 1) % len(methods) :] + methods[: (rep - 1) % len(methods)]
            for m_name in rot:
                _, end_row = solve_qcqp(prob, m_name, tol=1e-5, rho=5.0, outer_limit=200, inner_limit=2000, budget=90.0)
                rec = dict(
                    experiment="2g_constraint_multiplicity",
                    N=int(prob.N),
                    dim_p=int(prob.p),
                    m_groups=m_cnt,
                    sigma_reg=sigma_reg,
                    active_group_share=float(prob.share[0]),
                    rep=rep,
                    **end_row,
                )
                if comm.rank == 0:
                    print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
        if comm.rank == 0:
            print(f"[2g-mult] m={m_cnt} p1={prob.share[0]:.4f} done", flush=True)

    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
