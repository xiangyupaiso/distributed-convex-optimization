"""3g 边界实验二：(A) 高维不确定集 C1 (Delayed-CP) vs C2 (Dual-Compact) 二维接收端x供给端边界与固定历史回放；
              (B) 具有解析临界半径 delta_crit = 0.12 的光滑/非光滑折点原始解恢复边界。

严格落实审稿核准的两项核心机制实验：
  - 子实验 A（m in {16, 64, 200, 500}, 均匀 p_0, 整数预算 delta = 0.25）：
    同时控制接收端竞争度（少量高损失主导 vs 多组近似并列）与供给端排序稳定性（稳定低损失排序 vs 随迭代旋转变化的低损失供给组），
    组成 A1, A2, A3, A4 四种结构，双报 (1) 端到端分布式运行时间 与 (2) 同一条历史轨迹 (L, r) 上的固定历史主问题回放耗时！
  - 子实验 B（解析临界半径 delta_crit = 0.12 折点算例 + 随机异质算例）：
    通过精确正交特征块匹配 Gram 矩阵，使得在标准平方损失模型下严格实现：
      ell_1(z) = 0.5 ||z||^2 - z_1 + 2,  ell_2(z) = 0.5 ||z||^2 + z_1 + 2,  ell_j(z) = 0.5 ||z||^2 + j/100 (j=3..12)
      p_0 = (0.21, 0.09, 0.07, ..., 0.07)
    理论精确最优解 z_1^*(delta) = (0.12 - delta)_+ / (1 + sigma)，其余坐标为 0；
    在同一条 80 轮 C2 外层轨迹上对比单解 U_k^{single} 与历史凸组合 U_k^{recover} 的真实参数误差、真实目标次优性与上下界证书。
"""
import argparse
import json
from pathlib import Path
import numpy as np

from robust_general import (
    DistributedRobustProblem,
    comm,
    run_robust_decomposition,
    solve_master_csc,
    worst_tv_oracle,
)


def make_2d_c1_c2_dataset(m, regime, p=40, n_per_group=160, seed=20261231):
    """构造四类接收端x供给端算例 (A1, A2, A3, A4)，总样本 N = m * n_per_group，均匀 p_0 = 1/m。"""
    rng = np.random.default_rng(seed + m * 10 + ["A1", "A2", "A3", "A4"].index(regime))
    N = m * n_per_group
    group = np.repeat(np.arange(m, dtype=np.int32), n_per_group)
    X = rng.standard_normal((N, p))
    X /= np.sqrt(np.mean(X ** 2, axis=0, keepdims=True))

    many_receivers = regime in ("A3", "A4")
    volatile_donors = regime in ("A2", "A4")

    n_high = max(8, m // 3) if many_receivers else 2
    y = np.empty(N, dtype=np.float64)
    w_base = np.zeros(p)
    w_base[0] = 0.8

    for j in range(m):
        mask = group == j
        wj = w_base.copy()
        if j < n_high:
            # 接收端竞争组：高基础噪声 + 正交循环方向异质斜率
            ang = 2.0 * np.pi * j / n_high
            wj[1 + (j % (p - 4))] += 1.35 * np.cos(ang)
            wj[2 + ((j * 3) % (p - 4))] += 1.35 * np.sin(ang)
            noise_std = 0.95 if many_receivers else (1.15 - 0.05 * j)
        else:
            # 供给端低损失组：稳定分层噪声 vs 近似等底噪+与高损失组反相耦合斜率（导致每次 z 更新都翻转供给组排序！）
            if volatile_donors:
                wj[1 + (j % (p - 4))] -= 0.85 * ((-1) ** j)
                wj[3 + ((j * 5) % (p - 4))] += 0.85 * np.cos(j)
                noise_std = 0.25
            else:
                noise_std = 0.10 + 0.45 * ((j - n_high) / max(1, m - n_high))
        y[mask] = X[mask] @ wj + noise_std * rng.standard_normal(n_per_group)
    return X, y, group


def make_analytic_kink_dataset(p=16, seed=20261232):
    """用标准连续特征矩阵平方损失精确实现解析折点算例 (T8)：
    名义占比 p_0 = (0.21, 0.09, 0.07 x 10)，取总样本 N = 12,000（各组样本数严格等于 12000 * p_0）！
    在每组内构造满足 (1/n_j) X_{(j)}^T X_{(j)} = I_p 且与残差正交的响应向量 y_{(j)}，使得对任意 z in R^p：
      ell_1(z) = 0.5 ||z||^2 - z_1 + 2.0
      ell_2(z) = 0.5 ||z||^2 + z_1 + 2.0
      ell_j(z) = 0.5 ||z||^2 + (j + 1) / 100.0   (0-based j = 2..11，对应文中第 3..12 组 c_j = (j+1)/100)
    """
    p0 = np.array([0.21, 0.09] + [0.07] * 10, dtype=np.float64)
    N = 12000
    counts = np.round(N * p0).astype(int)
    assert np.sum(counts) == N
    rng = np.random.default_rng(seed)

    X_blocks, y_blocks, g_blocks = [], [], []
    for j, nj in enumerate(counts):
        # 在 R^{nj} (nj >= 840 >> p+1) 中取 p+1 个标准正交列 [Q_feat (nj x p), q_orth (nj x 1)]
        raw = rng.standard_normal((nj, p + 1))
        Q, _ = np.linalg.qr(raw, mode="reduced")
        Xj = np.sqrt(nj) * Q[:, :p]       # 严格满足 Xj^T Xj / nj = I_p
        u_perp = np.sqrt(nj) * Q[:, p]    # 严格满足 Xj^T u_perp = 0 且 ||u_perp||^2 / nj = 1

        if j == 0:
            # 0.5 ||Xj z - yj||^2 / nj = 0.5 ||z||^2 - (1/nj)(Xj^T yj)^T z + 0.5 ||yj||^2 / nj
            # 令 (1/nj) Xj^T yj = e_1，0.5 ||yj||^2 / nj = 2.0 => yj = Xj e_1 + sqrt(3.0) u_perp
            yj = Xj[:, 0] + np.sqrt(3.0) * u_perp
        elif j == 1:
            # (1/nj) Xj^T yj = -e_1，0.5 ||yj||^2 / nj = 2.0 => yj = -Xj e_1 + sqrt(3.0) u_perp
            yj = -Xj[:, 0] + np.sqrt(3.0) * u_perp
        else:
            cj = (j + 1) / 100.0
            yj = np.sqrt(2.0 * cj) * u_perp

        X_blocks.append(Xj)
        y_blocks.append(yj)
        g_blocks.append(np.full(nj, j, dtype=np.int32))

    X = np.vstack(X_blocks)
    y = np.concatenate(y_blocks)
    group = np.concatenate(g_blocks)
    return X, y, group, p0


def analytic_kink_truth(prob, p0, delta):
    """返回解析折点算例在给定 delta 下的精确理论最优解 z^*(delta) 与精确最优目标值 F^*(delta)。"""
    x_star = max(0.0, 0.12 - delta) / (1.0 + prob.sigma)
    z_star = np.zeros(prob.p, dtype=np.float64)
    z_star[0] = x_star
    ell_star = np.array(
        [0.5 * x_star ** 2 - x_star + 2.0, 0.5 * x_star ** 2 + x_star + 2.0]
        + [0.5 * x_star ** 2 + (j + 1) / 100.0 for j in range(2, 12)],
        dtype=np.float64,
    )
    w_worst, _, _ = worst_tv_oracle(p0, delta, ell_star)
    f_star = 0.5 * prob.sigma * (x_star ** 2) + float(w_worst @ ell_star)
    return z_star, f_star


def replay_fixed_history(p0, delta, L_full, r_full):
    """在同一条历史序列 (L_{:, :i}, r_{:i}) (i = 2..K) 上回放 C1 与 C2，隔离外层轨迹差异。"""
    K = len(r_full)
    out = {}
    for m_name in ("C1", "C2"):
        W_set = p0[None, :].copy() if m_name == "C1" else None
        b_s = s_s = sp_s = 0.0
        lps = 0
        t0 = np.float64(0.0)
        from time import perf_counter
        tw0 = perf_counter()
        for idx in range(2, K + 1):
            res = solve_master_csc(m_name, p0, delta, L_full[:, :idx], r_full[:idx], W_set)
            W_set = res["W_set"]
            b_s += res["build_s"]
            s_s += res["solve_s"]
            sp_s += res["sep_s"]
            lps += res["lp_calls"]
        out[m_name] = dict(
            replay_total_s=perf_counter() - tw0,
            replay_build_s=b_s,
            replay_solve_s=s_s,
            replay_sep_s=sp_s,
            replay_lp_calls=lps,
            replay_final_scenarios=0 if W_set is None else len(W_set),
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-c1c2", default="results/3g_c1_vs_c2_p4.jsonl")
    parser.add_argument("--output-kink", default="results/3g_kink_p4.jsonl")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    fp_c = fp_k = None
    if comm.rank == 0:
        Path(args.output_c1c2).parent.mkdir(parents=True, exist_ok=True)
        fp_c = open(args.output_c1c2, "w", encoding="utf-8")
        fp_k = open(args.output_kink, "w", encoding="utf-8")

    # ================= 子实验 B（先跑含 T8 解析折点自检与完整轨迹对比） =================
    pack_k = make_analytic_kink_dataset(p=16) if comm.rank == 0 else None
    Xk, yk, gk, p0_k = comm.bcast(pack_k, root=0)
    prob_k = DistributedRobustProblem(Xk, yk, gk, lam=12.0)  # sigma = 12 / 12000 = 0.001

    # T8 自检：核对平方损失公式与解析最优值精确吻合
    z_test = np.linspace(-0.3, 0.3, 16)
    ell_num, _ = prob_k.losses_and_grad(z_test, None)
    nz2 = 0.5 * float(z_test @ z_test)
    assert abs(ell_num[0] - (nz2 - z_test[0] + 2.0)) < 1e-12
    assert abs(ell_num[1] - (nz2 + z_test[0] + 2.0)) < 1e-12

    for d_val in (0.02, 0.08, 0.12, 0.15, 0.25, 0.40):
        z_star, f_star = analytic_kink_truth(prob_k, p0_k, d_val)
        # 在同一条固定 60 轮轨迹上同时提取单解与凸组合恢复首次达到各指标的轮数！
        tr_full, _, _ = run_robust_decomposition(
            prob_k, "C2", delta=d_val, tol=1e-12, max_outer=60, fixed_outer_iters=60, z_star=z_star, f_star=f_star
        )
        # T8 核验：凸组合恢复后的最优值与理论解析值误差 <= 1e-6
        assert abs(tr_full[-1]["upper_recover"] - f_star) <= 1e-6, f"T8 failed at delta={d_val}: {tr_full[-1]['upper_recover']} vs {f_star}"

        def first_hit(key, thresh=1e-5):
            hits = [r["iteration"] for r in tr_full if r[key] <= thresh]
            return hits[0] if hits else None

        summary_kink = dict(
            experiment="3g_analytic_kink",
            instance="analytic_delta_crit_0.12",
            delta=d_val,
            regime="smooth" if d_val < 0.12 else ("critical" if abs(d_val - 0.12) < 1e-9 else "nonsmooth_kink"),
            x1_star=float(z_star[0]),
            f_star=float(f_star),
            hit_true_subopt_single=first_hit("true_subopt_single", 1e-5),
            hit_true_subopt_recover=first_hit("true_subopt_recover", 1e-5),
            hit_cert_gap_single=first_hit("gap_single", 1e-5),
            hit_cert_gap_recover=first_hit("gap_recover", 1e-5),
            iter2_z_err_single=tr_full[1]["z_err_single"],
            iter2_z_err_combo=tr_full[1]["z_err_combo"],
            final60_gap_single=tr_full[-1]["gap_single"],
            final60_gap_recover=tr_full[-1]["gap_recover"],
            final60_true_subopt_single=tr_full[-1]["true_subopt_single"],
            final60_true_subopt_recover=tr_full[-1]["true_subopt_recover"],
        )
        if comm.rank == 0:
            print(json.dumps(summary_kink, allow_nan=False), file=fp_k, flush=True)
            print(
                f"[3g-kink] delta={d_val} ({summary_kink['regime']}) "
                f"cert_hit(rec={summary_kink['hit_cert_gap_recover']}, single={summary_kink['hit_cert_gap_single']}) "
                f"true_hit(rec={summary_kink['hit_true_subopt_recover']}, single={summary_kink['hit_true_subopt_single']})",
                flush=True,
            )

    # 另加一组普通随机异质 12 组算例检验折点恢复的普适性
    from importlib import import_module
    vp = import_module("3g_vertex_phase")
    Xr, yr, gr = (vp.make_multienv_dataset(N=36000, p=40, m=12, seed=777) if comm.rank == 0 else (None, None, None))
    Xr, yr, gr = comm.bcast((Xr, yr, gr), root=0)
    prob_r = DistributedRobustProblem(Xr, yr, gr, lam=10.0)
    for d_val in (0.02, 0.08, 0.15, 0.25, 0.40):
        tr_r, _, _ = run_robust_decomposition(prob_r, "C2", delta=d_val, tol=1e-12, max_outer=60, fixed_outer_iters=60)
        hits_rec = [r["iteration"] for r in tr_r if r["gap_recover"] <= 1e-5]
        hits_sng = [r["iteration"] for r in tr_r if r["gap_single"] <= 1e-5]
        if comm.rank == 0:
            print(
                json.dumps(
                    dict(
                        experiment="3g_random_hetero_kink",
                        instance="random_hetero_m12",
                        delta=d_val,
                        hit_cert_gap_recover=hits_rec[0] if hits_rec else None,
                        hit_cert_gap_single=hits_sng[0] if hits_sng else None,
                        final60_gap_single=tr_r[-1]["gap_single"],
                        final60_gap_recover=tr_r[-1]["gap_recover"],
                    )
                ),
                file=fp_k,
                flush=True,
            )

    # ================= 子实验 A：高维 m in {16, 64, 200, 500} x {A1, A2, A3, A4} 比较 C1 vs C2 =================
    for m_dim in (16, 64, 200, 500):
        n_pg = 300 if m_dim <= 64 else 120
        for reg_code in ("A1", "A2", "A3", "A4"):
            pack_c = make_2d_c1_c2_dataset(m=m_dim, regime=reg_code, p=36, n_per_group=n_pg) if comm.rank == 0 else None
            Xc, yc, gc = comm.bcast(pack_c, root=0)
            prob_c = DistributedRobustProblem(Xc, yc, gc, lam=10.0)
            run_robust_decomposition(prob_c, "C1", delta=0.25, tol=1e-2, max_outer=3)  # warmup

            saved_hist = None
            for rep in range(1, args.repeats + 1):
                methods = ["C1", "C2"] if rep % 2 == 1 else ["C2", "C1"]
                for m_name in methods:
                    _, end_r, hist_pack = run_robust_decomposition(
                        prob_c, m_name, delta=0.25, tol=1e-5, max_outer=70, budget=60.0
                    )
                    if m_name == "C2" and rep == 1:
                        saved_hist = hist_pack
                    rec = dict(
                        experiment="3g_c1_vs_c2_2d",
                        regime=reg_code,
                        N=int(prob_c.N),
                        dim_p=36,
                        rep=rep,
                        **end_r,
                    )
                    if comm.rank == 0:
                        print(json.dumps(rec, allow_nan=False), file=fp_c, flush=True)

            # 固定历史矩阵回放（排除外层轨迹差异，纯比协调器主问题求解机制）
            if comm.rank == 0 and saved_hist is not None and saved_hist[0].shape[1] >= 3:
                rep_out = replay_fixed_history(prob_c.p0, 0.25, saved_hist[0], saved_hist[1])
                print(
                    json.dumps(
                        dict(
                            experiment="3g_fixed_history_replay",
                            m=m_dim,
                            regime=reg_code,
                            delta=0.25,
                            history_len=int(saved_hist[0].shape[1]),
                            C1=rep_out["C1"],
                            C2=rep_out["C2"],
                        )
                    ),
                    file=fp_c,
                    flush=True,
                )
                print(
                    f"[3g-c1c2] m={m_dim} {reg_code} replay_C1={rep_out['C1']['replay_total_s']:.4f}s "
                    f"(scen={rep_out['C1']['replay_final_scenarios']}, lp={rep_out['C1']['replay_lp_calls']}) "
                    f"replay_C2={rep_out['C2']['replay_total_s']:.4f}s",
                    flush=True,
                )

    if fp_c:
        fp_c.close()
        fp_k.close()


if __name__ == "__main__":
    main()
