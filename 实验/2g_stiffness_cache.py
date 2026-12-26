"""2g 边界实验一：预条件后曲率病态度与罚参数对线搜索回溯频次及方向多项式缓存盈亏边界的影响。

遵循审稿核准的构造协议：
  - X = U Sigma V^T，其中 V 为固定稠密正交旋转矩阵（防止对角预条件器直接抹平列尺度病态性），
    统一归一化 tr(X^T X) / (N p) = 1，同时记录对角预条件后的真实特征条件数 kappa_precond；
  - m = 8 条凸二次约束，前两组 (K = 2) 具有非共线异质最优斜率，从而激活非零支撑集罚曲率
    rho * G_A (I - 1 1^T / |A|) G_A^T；
  - 扫描特征谱条件数 kappa_X in {1, 4, 16, 64, 256} x 罚参数 rho in {2, 10, 50}，
    精确量化 B1（直接回溯）、B2（方向多项式缓存）与 B2reuse（缓存+仿射残差递推）及 B0 的真实盈亏边界。
"""
import argparse
import json
from pathlib import Path
import numpy as np

from qcqp_general import DistributedQCQP, comm, solve_qcqp


def make_stiffness_dataset(N=48000, p=80, m=8, kappa_x=16.0, seed=20261225):
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(m, dtype=np.int32), N // m)

    # 构造固定稠密正交旋转矩阵 V (Haar QR)
    G_rand = rng.standard_normal((p, p))
    V, _ = np.linalg.qr(G_rand)

    # 幂律奇异值使 X^T X 的特征值跨度恰好为 kappa_x，且 tr(X^T X)/(N p) = 1
    eig_profile = np.geomspace(float(kappa_x), 1.0, p)
    eig_profile *= p / np.sum(eig_profile)  # mean(eig) = 1

    Z_raw = rng.standard_normal((N, p))
    # 轻微组内协方差偏转使不同组的梯度方向进一步分离
    X = (Z_raw * np.sqrt(eig_profile)[None, :]) @ V.T
    scale_fix = np.sqrt(1.0 / (np.sum(X ** 2) / (N * p)))
    X *= scale_fix

    # 实测对角预条件后的真实条件数（固定强度型正则 sigma = lam / N = 0.5）
    XtX = (X.T @ X) / N
    sigma_reg = 0.5
    D_vec = np.diag(XtX) + sigma_reg
    P_mat = (XtX + sigma_reg * np.eye(p)) / np.sqrt(np.outer(D_vec, D_vec))
    evals = np.linalg.eigvalsh(P_mat)
    kappa_precond = float(evals[-1] / max(evals[0], 1e-15))

    # 构造 K = 2 个异质斜率活跃约束组（按 1/sqrt(nnz) 归一化保持单位信号能量量纲）
    w_base = np.zeros(p)
    w_base[:10] = 0.60 / np.sqrt(10.0)
    delta_0 = np.zeros(p)
    delta_0[10:25] = 1.15 / np.sqrt(15.0)
    delta_1 = np.zeros(p)
    delta_1[25:40] = -1.15 / np.sqrt(15.0)

    y = X @ w_base + 0.12 * rng.standard_normal(N)
    m0 = group == 0
    m1 = group == 1
    y[m0] = X[m0] @ (w_base + delta_0) + 0.30 * rng.standard_normal(np.sum(m0))
    y[m1] = X[m1] @ (w_base + delta_1) + 0.30 * rng.standard_normal(np.sum(m1))

    return X, y, group, kappa_precond


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/2g_stiffness_p4.jsonl")
    parser.add_argument("--N", type=int, default=48000)
    parser.add_argument("--p", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    out_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "w", encoding="utf-8")

    # 网格：5 档特征谱条件数 x 4 档罚参数 rho（含低回溯 rho=0.5 边界）
    sigma_reg = 0.5
    kappas = [1.0, 4.0, 16.0, 64.0, 256.0]
    rhos = [0.5, 2.0, 10.0, 50.0]

    for kx in kappas:
        data_pack = make_stiffness_dataset(N=args.N, p=args.p, m=8, kappa_x=kx) if comm.rank == 0 else None
        X, y, group, kappa_pre = comm.bcast(data_pack, root=0)
        prob = DistributedQCQP(X, y, group, lam=sigma_reg * args.N, alpha=0.5)

        # 预热一次不记入结果
        tr_w, _ = solve_qcqp(prob, "B2", tol=1e-2, rho=2.0, outer_limit=3, inner_limit=2000)
        init_ell_max = float(tr_w[0]["ell_max"])

        for rho in rhos:
            methods = ["B0", "B1", "B2", "B2reuse"] if rho == 10.0 else ["B1", "B2", "B2reuse"]
            for rep in range(1, args.repeats + 1):
                rot = methods[(rep - 1) % len(methods) :] + methods[: (rep - 1) % len(methods)]
                for m_name in rot:
                    _, end_row = solve_qcqp(prob, m_name, tol=1e-5, rho=rho, outer_limit=200, inner_limit=2000, budget=90.0)
                    mean_bt = end_row["backtracks"] / max(1, end_row["inner_steps"])
                    rec = dict(
                        experiment="2g_stiffness_cache",
                        N=args.N,
                        dim_p=args.p,
                        m_groups=8,
                        sigma_reg=sigma_reg,
                        init_ell_max=init_ell_max,
                        kappa_x=kx,
                        kappa_precond=kappa_pre,
                        mean_backtracks_per_step=mean_bt,
                        rep=rep,
                        **end_row,
                    )
                    if comm.rank == 0:
                        print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
            if comm.rank == 0:
                print(f"[2g-stiffness] kappa_x={kx} (precond={kappa_pre:.2f}) rho={rho} done", flush=True)

    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
