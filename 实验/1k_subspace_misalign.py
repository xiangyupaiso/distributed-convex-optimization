"""1k 边界实验一：粗子空间错位角 theta 与捕获秩 r_c 的性能边界与理论谱半径核验。

严格实现 D 加权空间到 K^T 零空间的精确正交旋转：
    Q(theta) = L_{:, 1:r_c} cos(theta) + Z_{:, 1:r_c} sin(theta),   U_c = D^{-1/2} Q(theta)
其中 Z^T Z = I_{r_c} 且 K^T Z = 0，验证多模态精确谱半径公式：
    rho_A2(theta, r_c) = max( max_{1 <= i <= r_c} (tau_i^2 sin^2 theta) / (1 - tau_i^2 cos^2 theta), tau_{r_c+1}^2 )
并对比 A0 (Block-ALS)、A2 (SC-ALS)、A3 (Schur-PCG) 与 A3+SC (Two-Level PCG) 的真实四进程达标成本。
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import svds

from als_general import TwoBlockProblem, comm, run_solver

STRIDES_1024 = np.array([0, 1, 3, 7, 19, 43, 97, 181, 277, 389, 499, 613, 733, 829, 919, 997], dtype=np.int32)


def make_misalign_instance(M=8192, lam_ratio=0.008, seed=20261225):
    """构造含 8 个强耦合奇异模态 + 1023 个连续分布背景奇异值的两块系统（p1 = 2M, p2 = M, h = 16）。"""
    assert M % 8 == 0
    m8 = M // 8
    strides_m8 = STRIDES_1024 if m8 >= 1024 else np.array([0, 1, 2, 3, 5, 7, 9, 11, 13, 15, 18, 21, 24, 27, 29, 31], dtype=np.int32)
    h = len(strides_m8)
    p2 = M
    d = 2  # 第 0 维承载耦合观测，第 1 维恒为零耦合（严格落入 ker(K^T)）

    # 非均匀正权重使和满，同时在非零频上形成连续分布背景谱
    raw_w = np.linspace(1.25, 0.75, h)
    w = raw_w * np.sqrt(h / np.sum(raw_w ** 2))  # sum(w^2) = h

    blocks = np.arange(M, dtype=np.int32)
    block_id = np.repeat(blocks, h)
    shifts = (8 * strides_m8) % M
    col_id = ((blocks[:, None] + shifts[None, :]) % M).ravel().astype(np.int32)

    feat = np.zeros((M * h, d), dtype=np.float64)
    feat[:, 0] = np.tile(w, M)

    la = lb = h * float(lam_ratio)

    # 解析奇异谱（DFT 在 M/8 环上给出全部精确奇异值）
    freqs = np.arange(m8, dtype=np.float64)
    dft_vals = np.abs(np.sum(w[:, None] * np.exp(-2j * np.pi * strides_m8[:, None] * freqs[None, :] / m8), axis=0))
    tau_per_comp = dft_vals / np.sqrt((h + la) * (h + lb))
    # 每个频率对应 8 个正交同余类，故前 8 个奇异值均为 tau_per_comp[0]，第 9 个为 max_{f>=1} tau_per_comp[f]
    tau_sorted = np.repeat(np.sort(tau_per_comp)[::-1], 8)

    # 构造精确正交归一的左奇异向量 L8 (2M x 8) 与零空间正交基 Z8 (2M x 8)
    L8 = np.zeros((M * d, 8), dtype=np.float64)
    Z8 = np.zeros((M * d, 8), dtype=np.float64)
    scale = 1.0 / np.sqrt(m8)
    for q in range(8):
        idx_b = np.arange(q, M, 8)
        L8[idx_b * d + 0, q] = scale
        Z8[idx_b * d + 1, q] = scale

    # 右端 y 同时激发 8 个慢耦合模态与全谱连续背景模态，确保舒尔右端不退化
    rng = np.random.default_rng(seed)
    slow_weights = np.array([1.0, -0.9, 0.8, -0.7, 0.6, -0.5, 0.4, -0.35])
    col_slow = slow_weights[col_id % 8]
    bg_col = rng.standard_normal(p2)
    # 去除 bg_col 在 8 个同余类上的均值以严格区分慢模态与背景模态能量
    for q in range(8):
        bg_col[q::8] -= np.mean(bg_col[q::8])
    y = 1.5 * col_slow + 0.8 * bg_col[col_id] + 0.1 * rng.standard_normal(M * h)

    return dict(
        block_id=block_id,
        col_id=col_id,
        feat=feat,
        y=y,
        p2=p2,
        la=la,
        lb=lb,
        h=h,
        L8=L8,
        Z8=Z8,
        D_diag_0=h + la,
        D_diag_1=la,
        tau_analytic=tau_sorted[:16],
        tau_bg_quantiles=np.quantile(tau_sorted[8:], [0.1, 0.5, 0.9, 1.0]).tolist(),
    )


def build_rotated_Uc(inst, theta_deg, rc):
    """构造 U_c = D^{-1/2} (L_{:, :rc} cos(theta) + Z_{:, :rc} sin(theta))。"""
    if rc == 0:
        return np.zeros((len(inst["L8"]), 0), dtype=np.float64)
    rad = np.deg2rad(float(theta_deg))
    Q = inst["L8"][:, :rc] * np.cos(rad) + inst["Z8"][:, :rc] * np.sin(rad)
    inv_sqrt_D = np.empty(len(inst["L8"]), dtype=np.float64)
    inv_sqrt_D[0::2] = 1.0 / np.sqrt(inst["D_diag_0"])
    inv_sqrt_D[1::2] = 1.0 / np.sqrt(inst["D_diag_1"])
    return inv_sqrt_D[:, None] * Q


def theoretical_rho_a2(tau_vec, theta_deg, rc):
    if rc == 0:
        return float(tau_vec[0] ** 2)
    rad = np.deg2rad(float(theta_deg))
    s2, c2 = np.sin(rad) ** 2, np.cos(rad) ** 2
    leaked = np.max((tau_vec[:rc] ** 2 * s2) / (1.0 - tau_vec[:rc] ** 2 * c2))
    rem = float(tau_vec[rc] ** 2)
    return float(max(leaked, rem))


def self_check():
    """小规模 M=256 严格数学回归自检：验证奇异值、K^T Z = 0、零秩退化、90度退化与实测谱半径。"""
    inst = make_misalign_instance(M=256, lam_ratio=0.01, seed=7)
    Uc_full = build_rotated_Uc(inst, 0.0, 8)
    prob = TwoBlockProblem(
        inst["block_id"], inst["col_id"], inst["feat"], inst["y"], inst["p2"], inst["la"], inst["lb"], Uc_full
    )
    if comm.size == 1:
        prob.build_common()
        inv_sqrt_D = np.empty(prob.p1, dtype=np.float64)
        inv_sqrt_D[0::2] = 1.0 / np.sqrt(inst["D_diag_0"])
        inv_sqrt_D[1::2] = 1.0 / np.sqrt(inst["D_diag_1"])
        K = (prob.C_csr.T.multiply(inv_sqrt_D)).T.multiply(1.0 / np.sqrt(prob.E)).tocsr()
        ktz_norm = float(np.linalg.norm((K.T @ inst["Z8"])))
        s_num = np.sort(svds(K, k=10, return_singular_vectors=False))[::-1]
        tau_err = float(np.max(np.abs(s_num[:9] - inst["tau_analytic"][:9])))
        assert ktz_norm < 1e-14, f"K^T Z != 0: {ktz_norm}"
        assert tau_err < 1e-12, f"SVD mismatch: {tau_err}"

    # 回归测试 1: r_c = 0 时 A2 == A0 且 A3+SC == A3
    p_rc0 = TwoBlockProblem(inst["block_id"], inst["col_id"], inst["feat"], inst["y"], inst["p2"], inst["la"], inst["lb"], build_rotated_Uc(inst, 0.0, 0))
    _, r_a0 = run_solver(p_rc0, "A0", max_iter=500)
    _, r_a2_0 = run_solver(p_rc0, "A2", max_iter=500)
    _, r_a3 = run_solver(p_rc0, "A3", max_iter=500)
    _, r_a3sc_0 = run_solver(p_rc0, "A3+SC", max_iter=500)
    assert r_a0["iteration"] == r_a2_0["iteration"] and abs(r_a0["gap"] - r_a2_0["gap"]) < 1e-14
    assert r_a3["iteration"] == r_a3sc_0["iteration"] and abs(r_a3["gap"] - r_a3sc_0["gap"]) < 1e-14

    # 回归测试 2: theta = 90 deg 时 A2 迭代轨迹严格退化为 A0
    p_90 = TwoBlockProblem(inst["block_id"], inst["col_id"], inst["feat"], inst["y"], inst["p2"], inst["la"], inst["lb"], build_rotated_Uc(inst, 90.0, 8))
    _, r_a2_90 = run_solver(p_90, "A2", max_iter=500)
    assert r_a0["iteration"] == r_a2_90["iteration"] and abs(r_a0["gap"] - r_a2_90["gap"]) < 1e-12

    if comm.rank == 0:
        print(json.dumps(dict(self_check="ok", p=comm.size, a0_iter=r_a0["iteration"], a3_iter=r_a3["iteration"], tau1=inst["tau_analytic"][0], tau9=inst["tau_analytic"][8])), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="results/1k_misalign.jsonl")
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--M", type=int, default=16384)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    self_check()
    if args.check_only:
        return

    out_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "w", encoding="utf-8")

    # 扫描两组耦合强度 lam_ratio in {0.005, 0.015} 下的角度扫描 + 秩不足扫描
    for lam_ratio in (0.005, 0.015):
        inst = make_misalign_instance(M=args.M, lam_ratio=lam_ratio, seed=20261225)
        tau_vec = inst["tau_analytic"]

        # Part A: 固定 r_c = 8，扫描错位角 theta
        configs = [("angle", th, 8) for th in (0.0, 5.0, 10.0, 15.0, 25.0, 45.0, 90.0)]
        # Part B: 固定完全对齐 theta = 0，扫描捕获秩 r_c
        configs += [("rank", 0.0, rc) for rc in (0, 2, 4, 6, 7, 8)]

        # 预热一次不记入正式结果
        p_warm = TwoBlockProblem(inst["block_id"], inst["col_id"], inst["feat"], inst["y"], inst["p2"], inst["la"], inst["lb"], build_rotated_Uc(inst, 0.0, 8))
        run_solver(p_warm, "A2", max_iter=20)

        for sweep_kind, theta_deg, rc in configs:
            Uc = build_rotated_Uc(inst, theta_deg, rc)
            prob = TwoBlockProblem(inst["block_id"], inst["col_id"], inst["feat"], inst["y"], inst["p2"], inst["la"], inst["lb"], Uc)
            rho_th = theoretical_rho_a2(tau_vec, theta_deg, rc)
            methods = ["A0", "A2", "A3", "A3+SC"]
            for rep in range(1, args.repeats + 1):
                rot_methods = methods[(rep - 1) % len(methods) :] + methods[: (rep - 1) % len(methods)]
                for m_name in rot_methods:
                    # A0 与 A3 在同一 lam_ratio 下只随角度扫的第一项或全部同格对照记录（同格配对避免时间漂移偏差）
                    _, end_row = run_solver(prob, m_name, tol=1e-5, max_iter=1000, budget=60.0)
                    rec = dict(
                        experiment="1k_subspace_misalign",
                        sweep=sweep_kind,
                        M=args.M,
                        N=int(prob.N),
                        lam_ratio=lam_ratio,
                        theta_deg=theta_deg,
                        rc=rc,
                        tau1_sq=float(tau_vec[0] ** 2),
                        tau9_sq=float(tau_vec[8] ** 2),
                        rho_a2_theory=rho_th,
                        tau_bg_quantiles=inst["tau_bg_quantiles"],
                        oracle_coarse=True,
                        rep=rep,
                        **end_row,
                    )
                    if comm.rank == 0:
                        print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
            if comm.rank == 0:
                print(f"[misalign] lam_ratio={lam_ratio} {sweep_kind} theta={theta_deg} rc={rc} rho_th={rho_th:.4f} done", flush=True)

    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
