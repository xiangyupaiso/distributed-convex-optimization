"""1k 边界实验二：矩阵重叠度 gamma 与相对正则强度 lambda/h 二维算法适用相图。

真正改变两块交叉算子 C = A^T B 的奇异谱（而非仅改变右端项 y）：
  - 保持 M = p2（主实验 8192，规模复核 32768），每块 h = 16 条观测，列平均度数恒为 16；
  - 局部观测特征 g_{bi} = sqrt(gamma) g_i^{coarse} + sqrt(1 - gamma) xi_{bi}（i 为全局列编号）；
  - 可部署结构化粗基 U_c = 1_M \otimes I_d（d = 6），完整计入分布式粗空间构造与 Cholesky 分解开销；
  - 每个相图格实测 K = D^{-1/2} C E^{-1/2} 的前 r_c+2 个奇异值 tau_1^2、tau_{r_c+1}^2 与分离比 tau_1 / tau_{r_c+1}。
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, svds

from als_general import TwoBlockProblem, comm, run_solver

STRIDES = np.array([0, 1, 4, 11, 29, 73, 179, 419, 937, 1597, 2311, 3187, 4219, 5303, 6421, 7517], dtype=np.int32)


def generate_regime_grid_base(M=8192, d=6, seed=20261226):
    """固定二部稀疏图、全局列粗特征与局部独立抖动特征，各 gamma 间仅改变混合比例。"""
    h = len(STRIDES)
    p2 = M  # 严格同步扩展 p2 = M，保证平均列度恒为 h = 16
    rng = np.random.default_rng(seed + M)

    blocks = np.arange(M, dtype=np.int32)
    block_id = np.repeat(blocks, h)
    shifts = STRIDES % M
    col_id = ((blocks[:, None] + shifts[None, :]) % M).ravel().astype(np.int32)

    # 全局列粗特征 g_i^{coarse} (p2 x d)：第0维常数1，后 d-1 维零均值正交归一随机方向，行二范数归一
    G_coarse = rng.standard_normal((p2, d))
    G_coarse[:, 0] = 1.0
    G_coarse /= np.linalg.norm(G_coarse, axis=1, keepdims=True) / np.sqrt(2.0)

    # 局部块特异观测特征 xi_{bi} (N x d)，每行二范数同样为 sqrt(2)
    Xi = rng.standard_normal((M * h, d))
    Xi /= np.linalg.norm(Xi, axis=1, keepdims=True) / np.sqrt(2.0)

    # 构造固定基础信号：同时包含全局粗方向信号、列偏置信号与局部块信号
    u_true_shared = np.array([0.8, -0.7, 0.6, -0.5, 0.4, -0.3])[:d]
    v_true = 0.9 * (G_coarse @ u_true_shared) + 0.6 * rng.standard_normal(p2)
    noise = 0.15 * rng.standard_normal(M * h)

    return dict(
        M=M,
        p2=p2,
        d=d,
        h=h,
        block_id=block_id,
        col_id=col_id,
        G_coarse=G_coarse,
        Xi=Xi,
        u_true_shared=u_true_shared,
        v_true=v_true,
        noise=noise,
    )


def measure_spectrum_rank0(block_id, col_id, feat, p2, la, lb, d):
    """在协调进程用无矩阵 LinearOperator 实测 K = D^{-1/2} C E^{-1/2} 的前 d+4 个奇异值。"""
    N = len(block_id)
    M = int(block_id[-1]) + 1
    p1 = M * d
    rows = np.repeat(np.arange(N, dtype=np.int32), d)
    cols = (block_id[:, None] * d + np.arange(d, dtype=np.int32)).ravel()
    c_cols = np.repeat(col_id, d)
    C = csr_matrix((feat.ravel(), (cols, c_cols)), shape=(p1, p2))
    Ct = C.T.tocsr()

    outer = (feat[:, :, None] * feat[:, None, :]).reshape(N, d * d)
    gram = np.zeros((M, d * d), dtype=np.float64)
    np.add.at(gram, block_id, outer)
    D_blocks = gram.reshape(M, d, d) + la * np.eye(d)
    # D^{-1/2} 逐块对称特征分解
    evals, evecs = np.linalg.eigh(D_blocks)
    inv_sqrt_D = np.einsum("bij,bj,bkj->bik", evecs, 1.0 / np.sqrt(evals), evecs)

    E = np.bincount(col_id, minlength=p2).astype(np.float64) + lb
    inv_sqrt_E = 1.0 / np.sqrt(E)

    def matvec(x):
        cx = (C @ (inv_sqrt_E * np.asarray(x).ravel())).reshape(M, d)
        return np.einsum("bij,bj->bi", inv_sqrt_D, cx).ravel()

    def rmatvec(y):
        dy = np.einsum("bij,bj->bi", inv_sqrt_D, np.asarray(y).ravel().reshape(M, d)).ravel()
        return inv_sqrt_E * (Ct @ dy)

    op = LinearOperator((p1, p2), matvec=matvec, rmatvec=rmatvec, dtype=np.float64)
    k_sv = min(d + 6, p2 - 2)
    s = np.sort(svds(op, k=k_sv, tol=1e-5, return_singular_vectors=False))[::-1]
    return dict(
        tau1_sq=float(s[0] ** 2),
        tau_rc_sq=float(s[d - 1] ** 2),
        tau_next_sq=float(s[d] ** 2),
        sep_ratio=float(s[0] / max(s[d], 1e-12)),
        top_taus=[float(v) for v in s[: d + 3]],
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/1k_regime.jsonl")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    out_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "w", encoding="utf-8")

    d = 6
    # 主实验 M = p2 = 8192 全网格 + 扩展规模 M = p2 = 32768 代表性切片
    schedules = [
        (8192, (0.0, 0.3, 0.6, 0.85, 0.96), (0.005, 0.02, 0.1, 0.5)),
        (32768, (0.0, 0.6, 0.96), (0.005, 0.1)),
    ]

    for M, gammas, lam_ratios in schedules:
        base = generate_regime_grid_base(M=M, d=d)
        Uc = np.tile(np.eye(d, dtype=np.float64), (M, 1))  # U_c = 1_M \otimes I_d

        # 预热一次
        feat_w = base["G_coarse"][base["col_id"]]
        y_w = feat_w @ base["u_true_shared"] + base["v_true"][base["col_id"]]
        pw = TwoBlockProblem(base["block_id"], base["col_id"], feat_w, y_w, M, 1.6, 1.6, Uc)
        run_solver(pw, "A2", max_iter=15)

        for gamma in gammas:
            feat = np.sqrt(gamma) * base["G_coarse"][base["col_id"]] + np.sqrt(1.0 - gamma) * base["Xi"]
            y = feat @ base["u_true_shared"] + base["v_true"][base["col_id"]] + base["noise"]

            for lam_ratio in lam_ratios:
                la = lb = base["h"] * float(lam_ratio)
                spec = None
                if comm.rank == 0:
                    spec = measure_spectrum_rank0(base["block_id"], base["col_id"], feat, M, la, lb, d)
                spec = comm.bcast(spec, root=0)

                prob = TwoBlockProblem(base["block_id"], base["col_id"], feat, y, M, la, lb, Uc)
                methods = ["A0", "A2", "A3", "A3+SC"]
                for rep in range(1, args.repeats + 1):
                    rot_methods = methods[(rep - 1) % len(methods) :] + methods[: (rep - 1) % len(methods)]
                    for m_name in rot_methods:
                        _, end_row = run_solver(prob, m_name, tol=1e-5, max_iter=1000, budget=90.0)
                        rec = dict(
                            experiment="1k_coupling_regime",
                            M=M,
                            p1=M * d,
                            p2=M,
                            N=int(prob.N),
                            d=d,
                            rc=d,
                            gamma=gamma,
                            lam_ratio=lam_ratio,
                            la=la,
                            lb=lb,
                            oracle_coarse=False,
                            rep=rep,
                            **spec,
                            **end_row,
                        )
                        if comm.rank == 0:
                            print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
                if comm.rank == 0:
                    print(
                        f"[regime] M={M} gamma={gamma} lam/h={lam_ratio} tau1^2={spec['tau1_sq']:.4f} "
                        f"tau7^2={spec['tau_next_sq']:.4f} done",
                        flush=True,
                    )

    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
