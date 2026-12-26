"""3g 专题通用行分片连续特征矩阵单阶段分布鲁棒凸优化（TV 多面体不确定集）分布式求解器。

求解多面体总变差球不确定集上的极小极大凸优化问题：
    min_{z in R^p} max_{w in U} H(z, w) = R(z) + sum_{j=1}^m w_j ell_j(z)
    U = { w in Delta_m : ||w - p_0||_1 <= 2 delta }

其中：
  - R(z) = (lambda / (2 N)) ||z||_2^2，sigma = lambda / N；
  - ell_j(z) = ||X_{(j)} z - y_{(j)}||_2^2 / (2 n_j)；
  - 共同历史主问题：
      M_k = min_{beta in Delta_k} [ r^T beta + max_{w in U} w^T (L beta) ]
          = max_{w in U} min_{1 <= i <= k} [ r_i + w^T L_{:, i} ]
    严格满足 D_k <= F^* <= M_k <= U_k^{single}，且强凸性保证 F(bar_z_k) <= M_k - (sigma/2) sum_i beta_i ||z_i - bar_z_k||^2。

协调进程三种不确定集主问题实现（全部采用 scipy.sparse.csc_matrix 稀疏装配与单线程 HiGHS 求解）：
  - C0 (Full-Enum)    : 显式枚举 ext(U) 全部极点构造外逼近 LP
  - C1 (Delayed-CP)   : 按需情景切平面生成（对 s = L beta 调用精确贪心分离算子，对偶乘子加权恢复 w_{k+1}）
  - C2 (Dual-Compact) : TV 支撑函数线性规划强对偶紧凑重构（k + m + 2 列，3m + 1 行稀疏 LP）
  - C2-single         : 与 C2 共享轨迹但关闭历史凸组合恢复，仅以单步历史最佳解 U_k^{single} 评估原始间隙
"""
from math import comb
from time import perf_counter
import numpy as np
from mpi4py import MPI
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csc_matrix

comm = MPI.COMM_WORLD


def worst_tv_oracle(p0, delta, loss_vec):
    """O(m log m) 精确贪心最坏总变差分布转移算子：从损失最低组依次向最高组转移质量至多 delta。"""
    w = np.array(p0, dtype=np.float64, copy=True)
    if delta <= 0.0:
        return w, int(np.argmax(loss_vec)), ()
    order = np.argsort(loss_vec, kind="stable")
    target = int(order[-1])
    left = min(float(delta), 1.0 - w[target])
    donors = []
    for idx in order[:-1]:
        j = int(idx)
        move = min(left, w[j])
        if move > 1e-15:
            w[j] -= move
            w[target] += move
            left -= move
            donors.append(j)
        if left <= 1e-15:
            break
    return w, target, tuple(sorted(donors))


def theoretical_uniform_vertex_count(m, delta):
    """均匀名义分布 p0 = 1/m 下 TV 球极点计数精确公式。"""
    if delta <= 0.0:
        return 1
    if delta >= 1.0 - 1.0 / m - 1e-14:
        return m
    md = m * delta
    q = int(np.floor(md + 1e-12))
    if abs(md - round(md)) <= 1e-11:
        q_int = int(round(md))
        return int(m * comb(m - 1, q_int))
    return int(m * comb(m - 1, q) * (m - 1 - q))


def enumerate_tv_vertices(p0, delta, max_vertices=50000):
    """枚举一般 p0 下 TV 不确定集极点；超过 max_vertices 保护上限时返回 (None, est_count, elapsed_s)。"""
    t0 = perf_counter()
    p0 = np.asarray(p0, dtype=np.float64)
    m = len(p0)
    if delta <= 0.0:
        return p0[None, :].copy(), 1, perf_counter() - t0
    if np.all(1.0 - p0 <= delta + 1e-14):
        return np.eye(m, dtype=np.float64), m, perf_counter() - t0

    # 先在均匀或大维情形下快速预估，防止 2^m 位运算爆内存
    if np.allclose(p0, 1.0 / m, atol=1e-12):
        theo = theoretical_uniform_vertex_count(m, delta)
        if theo > max_vertices:
            return None, theo, perf_counter() - t0
    if m > 20:
        return None, max_vertices + 1, perf_counter() - t0

    bits = ((np.arange(1 << m, dtype=np.int32)[:, None] >> np.arange(m, dtype=np.int32)) & 1).astype(np.int8)
    moved = bits @ p0
    candidates = []
    raw_count = 0
    for j in range(m):
        if 1.0 - p0[j] <= delta + 1e-14:
            candidates.append(np.eye(1, m, k=j, dtype=np.float64))
            raw_count += 1
            continue
        # 完全搬空若干非 j 组且恰好凑够 delta（整数/精确匹配分支）
        exact_mask = (bits[:, j] == 0) & (np.abs(moved - delta) <= 1e-13)
        if np.any(exact_mask):
            w_ex = (1 - bits[exact_mask]) * p0
            w_ex[:, j] += delta
            candidates.append(w_ex)
            raw_count += len(w_ex)
        # 严格小于 delta，再加唯一一个部分供给组 col
        part_mask = (bits[:, j] == 0) & (moved < delta - 1e-13)
        rem = delta - moved[part_mask]
        valid = (bits[part_mask] == 0) & (rem[:, None] < p0[None, :] + 1e-13)
        valid[:, j] = False
        rows, cols = np.where(valid)
        raw_count += len(rows)
        if raw_count > max_vertices * 4:
            return None, raw_count, perf_counter() - t0
        if len(rows) > 0:
            w_pt = (1 - bits[part_mask][rows]) * p0
            w_pt[:, j] += delta
            w_pt[np.arange(len(rows)), cols] -= rem[rows]
            candidates.append(w_pt)

    W = np.maximum(np.vstack(candidates), 0.0)
    _, uniq_idx = np.unique(np.round(W, 12), axis=0, return_index=True)
    W_uniq = W[np.sort(uniq_idx)]
    W_uniq /= W_uniq.sum(axis=1, keepdims=True)
    dt = perf_counter() - t0
    if len(W_uniq) > max_vertices:
        return None, len(W_uniq), dt
    return W_uniq, len(W_uniq), dt


HIGHS_OPTS = {"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9}


def project_feasible_tv(w, p0, delta):
    w = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    s = float(np.sum(w))
    w = p0.copy() if s <= 0.0 else (w / s)
    tv = 0.5 * float(np.sum(np.abs(w - p0)))
    if tv > delta + 1e-12 and tv > 0.0:
        w = p0 + (w - p0) * (delta / tv)
    return w


def solve_master_csc(method, p0, delta, L_mat, r_vec, W_set=None):
    """用 CSC 稀疏矩阵求解历史主问题 M_k = min_{beta in Delta_k} [r^T beta + max_{w in U} w^T L beta]。
    L_mat 形状为 (m, k)，r_vec 长度为 k。
    返回 dict(w_next, beta, M_val, M_minus, M_plus, W_set, lp_calls, build_s, solve_s, sep_s, n_rows, n_cols, nnz, active_cuts)。
    """
    m, k = L_mat.shape
    build_s = solve_s = sep_s = 0.0
    lp_calls = 0

    if method == "C2":
        # 变量 x = [beta_1..beta_k (>=0), eta (free), h_1..h_m (free), gamma (>=0)]，共 k + m + 2 列
        tb = perf_counter()
        n_cols = k + m + 2
        c = np.zeros(n_cols, dtype=np.float64)
        c[:k] = r_vec
        c[k] = 1.0
        c[k + 1 : k + 1 + m] = p0
        c[-1] = 2.0 * delta

        # 不等式约束共 3m 行：
        # (1) 0..m-1     : L beta - eta 1 - h <= 0
        # (2) m..2m-1    : h - gamma 1 <= 0
        # (3) 2m..3m-1   : -h - gamma 1 <= 0
        L_coo = coo_matrix(L_mat)
        l_rows, l_cols, l_vals = L_coo.row, L_coo.col, L_coo.data

        ar = np.arange(m, dtype=np.int32)
        rows = np.concatenate([
            l_rows,
            ar,                        # -eta
            ar,                        # -h in block 1
            m + ar,                    # +h in block 2
            m + ar,                    # -gamma in block 2
            2 * m + ar,                # -h in block 3
            2 * m + ar,                # -gamma in block 3
        ])
        cols = np.concatenate([
            l_cols,
            np.full(m, k, dtype=np.int32),
            k + 1 + ar,
            k + 1 + ar,
            np.full(m, k + 1 + m, dtype=np.int32),
            k + 1 + ar,
            np.full(m, k + 1 + m, dtype=np.int32),
        ])
        vals = np.concatenate([
            l_vals,
            -np.ones(m),
            -np.ones(m),
            np.ones(m),
            -np.ones(m),
            -np.ones(m),
            -np.ones(m),
        ])
        A_ub = csc_matrix((vals, (rows, cols)), shape=(3 * m, n_cols))
        b_ub = np.zeros(3 * m, dtype=np.float64)
        A_eq = csc_matrix((np.ones(k), (np.zeros(k, dtype=np.int32), np.arange(k, dtype=np.int32))), shape=(1, n_cols))
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, None)] * k + [(None, None)] * (1 + m) + [(0.0, None)]
        build_s += perf_counter() - tb

        ts = perf_counter()
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=HIGHS_OPTS)
        solve_s += perf_counter() - ts
        lp_calls = 1
        if not res.success:
            raise RuntimeError(f"C2 HiGHS failed: {res.message}")

        beta = np.maximum(res.x[:k], 0.0)
        beta /= np.sum(beta)
        # 前 m 条不等式 L beta - eta 1 - h <= 0 的对偶乘子（HiGHS ineqlin.marginals <= 0）取反即为最优 w_hat in U
        w_raw = -res.ineqlin.marginals[:m]
        w_hat = project_feasible_tv(w_raw, p0, delta)

        t_sep = perf_counter()
        s_vec = L_mat @ beta
        v_worst, _, _ = worst_tv_oracle(p0, delta, s_vec)
        M_plus = float(r_vec @ beta + v_worst @ s_vec)
        M_minus = float(np.min(r_vec + w_hat @ L_mat))
        sep_s += perf_counter() - t_sep

        return dict(
            w_next=w_hat,
            beta=beta,
            M_val=float(res.fun),
            M_minus=M_minus,
            M_plus=M_plus,
            W_set=None,
            lp_calls=lp_calls,
            build_s=build_s,
            solve_s=solve_s,
            sep_s=sep_s,
            n_rows=3 * m + 1,
            n_cols=n_cols,
            nnz=int(A_ub.nnz + k),
            active_cuts=int(np.sum(w_hat > 1e-7)),
        )

    # C0 或 C1：变量 [beta_1..beta_k (>=0), t (free)]，不等式 (W_set @ L_mat) beta - t 1 <= 0
    if W_set is None:
        raise ValueError("C0/C1 requires W_set")

    for _ in range(2000):
        tb = perf_counter()
        n_scen = len(W_set)
        WL = W_set @ L_mat  # (n_scen, k)
        A_ub = csc_matrix(np.column_stack([WL, -np.ones(n_scen, dtype=np.float64)]))
        b_ub = np.zeros(n_scen, dtype=np.float64)
        c = np.r_[r_vec, 1.0]
        A_eq = csc_matrix((np.ones(k), (np.zeros(k, dtype=np.int32), np.arange(k, dtype=np.int32))), shape=(1, k + 1))
        b_eq = np.array([1.0], dtype=np.float64)
        bounds = [(0.0, None)] * k + [(None, None)]
        build_s += perf_counter() - tb

        ts = perf_counter()
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs", options=HIGHS_OPTS)
        solve_s += perf_counter() - ts
        lp_calls += 1
        if not res.success:
            raise RuntimeError(f"{method} HiGHS failed: {res.message}")

        beta = np.maximum(res.x[:k], 0.0)
        beta /= np.sum(beta)

        # 精确分离必须作用于 s = L beta（绝不能用 ell(bar_z)！）
        t_sep = perf_counter()
        s_vec = L_mat @ beta
        v_worst, _, _ = worst_tv_oracle(p0, delta, s_vec)
        M_plus = float(r_vec @ beta + v_worst @ s_vec)
        sep_s += perf_counter() - t_sep

        if method == "C0" or (M_plus - float(res.fun) <= 1e-8):
            if method == "C0" and (M_plus - float(res.fun) > 1e-7):
                raise ArithmeticError(f"C0 vertex list incomplete: M_plus={M_plus}, fun={res.fun}")
            alpha_dual = np.maximum(-res.ineqlin.marginals, 0.0)
            asum = float(np.sum(alpha_dual))
            w_raw = (alpha_dual @ W_set) / asum if asum > 1e-14 else v_worst
            w_hat = project_feasible_tv(w_raw, p0, delta)
            M_minus = float(np.min(r_vec + w_hat @ L_mat))
            return dict(
                w_next=w_hat,
                beta=beta,
                M_val=float(res.fun),
                M_minus=M_minus,
                M_plus=M_plus,
                W_set=W_set,
                lp_calls=lp_calls,
                build_s=build_s,
                solve_s=solve_s,
                sep_s=sep_s,
                n_rows=n_scen + 1,
                n_cols=k + 1,
                nnz=int(A_ub.nnz + k),
                active_cuts=int(np.sum(alpha_dual > 1e-7)),
            )

        if np.min(np.max(np.abs(W_set - v_worst[None, :]), axis=1)) <= 1e-11:
            # 已存在极点但浮点微差触发，直接按当前对偶乘子退出
            alpha_dual = np.maximum(-res.ineqlin.marginals, 0.0)
            w_hat = project_feasible_tv((alpha_dual @ W_set) / max(1e-14, float(np.sum(alpha_dual))), p0, delta)
            M_minus = float(np.min(r_vec + w_hat @ L_mat))
            return dict(
                w_next=w_hat,
                beta=beta,
                M_val=float(res.fun),
                M_minus=M_minus,
                M_plus=M_plus,
                W_set=W_set,
                lp_calls=lp_calls,
                build_s=build_s,
                solve_s=solve_s,
                sep_s=sep_s,
                n_rows=n_scen + 1,
                n_cols=k + 1,
                nnz=int(A_ub.nnz + k),
                active_cuts=int(np.sum(alpha_dual > 1e-7)),
            )
        W_set = np.vstack([W_set, v_worst[None, :]])

    raise RuntimeError("C1 scenario separation exceeded 2000 inner cuts")


class DistributedRobustProblem:
    """按样本行均衡切分 X in R^{N x p}（P = MPI 总进程数，rank 0 同时持有样本分片并承担主问题协调）。"""

    def __init__(self, X, y, group, p0=None, lam=10.0):
        self.N, self.p = map(int, X.shape)
        self.lam = float(lam)
        self.sigma = self.lam / self.N

        counts = np.bincount(group)
        if np.any(counts == 0):
            raise ValueError("Empty environment group in DistributedRobustProblem")
        self.m = int(len(counts))
        self.counts = counts.astype(np.float64)
        self.p0 = (self.counts / self.N) if p0 is None else np.asarray(p0, dtype=np.float64)
        assert abs(float(np.sum(self.p0)) - 1.0) < 1e-12 and np.all(self.p0 > 0)

        cuts = (np.arange(comm.size + 1) * self.N) // comm.size
        lo, hi = int(cuts[comm.rank]), int(cuts[comm.rank + 1])
        self.X_local = np.ascontiguousarray(X[lo:hi], dtype=np.float64)
        self.y_local = np.ascontiguousarray(y[lo:hi], dtype=np.float64)
        self.g_local = np.ascontiguousarray(group[lo:hi], dtype=np.int32)
        self.reset_counters()

    def reset_counters(self):
        self.calls = 0
        self.bytes = 0
        self.mv = 0
        self.pcg_iters = 0
        self.comm_s = 0.0
        self.pcg_s = 0.0
        self.recovery_scan_s = 0.0

    def reduce_sum(self, arr):
        if comm.size == 1:
            return arr.copy() if isinstance(arr, np.ndarray) else float(arr)
        scalar = np.ndim(arr) == 0
        x = np.ascontiguousarray(arr, dtype=np.float64)
        out = np.empty_like(x)
        tc = perf_counter()
        comm.Allreduce(x, out, op=MPI.SUM)
        self.comm_s += perf_counter() - tc
        self.calls += 1
        self.bytes += int(x.nbytes)
        return float(out) if scalar else out

    def bcast_array(self, arr):
        if comm.size == 1:
            return arr
        tc = perf_counter()
        comm.Bcast(arr, root=0)
        self.comm_s += perf_counter() - tc
        self.calls += 1
        self.bytes += int(arr.nbytes)
        return arr

    def elapsed(self):
        dt = perf_counter() - self.t0
        if comm.size == 1:
            return dt
        x = np.array(dt, dtype=np.float64)
        out = np.empty_like(x)
        tc = perf_counter()
        comm.Allreduce(x, out, op=MPI.MAX)
        self.comm_s += perf_counter() - tc
        self.calls += 1
        self.bytes += int(x.nbytes)
        return float(out)

    def reg(self, z):
        return 0.5 * self.lam * float(z @ z) / self.N

    def losses_and_grad(self, z, w=None):
        """一次遍历本地样本计算各环境损失向量 ell(z)（及可选权重 w 下的真实全局梯度 nabla_z H(z, w)）。"""
        self.mv += 1
        r = self.X_local @ z - self.y_local
        part_loss = np.bincount(self.g_local, weights=r * r, minlength=self.m)
        if w is None:
            ell = self.reduce_sum(part_loss) / (2.0 * self.counts)
            return ell, None
        scale = (w / self.counts)[self.g_local]
        self.mv += 1
        g_local = self.X_local.T @ (r * scale)
        packed = self.reduce_sum(np.r_[part_loss, g_local])
        ell = packed[: self.m] / (2.0 * self.counts)
        grad = packed[self.m :] + (self.lam / self.N) * z
        return ell, grad

    def solve_weighted_ridge_pcg(self, w, z_init, gap_tol=1e-9, max_cg=500):
        """全局协同对角预条件 PCG 求解 min_z [ R(z) + sum_j w_j ell_j(z) ]，并回扫真实梯度验证强凸证书。"""
        tp = perf_counter()
        # H(z, w) = (1 / (2N)) [ sum_i omega_i (x_i^T z - y_i)^2 + lam ||z||^2 ]，omega_i = N * w_j / n_j
        omega = (self.N * w / self.counts)[self.g_local]
        wx = self.X_local * omega[:, None]
        diag_local = np.sum(wx * self.X_local, axis=0)
        rhs_local = wx.T @ self.y_local
        self.mv += 2
        packed = self.reduce_sum(np.r_[diag_local, rhs_local])
        M_diag = packed[: self.p] + self.lam
        rhs = packed[self.p :]

        z = z_init.copy()
        if np.any(z != 0.0):
            self.mv += 2
            Az = self.reduce_sum(self.X_local.T @ (omega * (self.X_local @ z))) + self.lam * z
        else:
            Az = np.zeros_like(z)
        r = rhs - Az
        v = r / M_diag
        rv = float(r @ v)
        p_dir = v.copy()

        iters = 0
        for it in range(1, max_cg + 1):
            # 强凸间隙 ||nabla_z H||^2 / (2 sigma) = ||r / N||^2 / (2 lam / N) = ||r||^2 / (2 lam N)
            if float(r @ r) / (2.0 * self.lam * self.N) <= 0.5 * gap_tol:
                break
            self.mv += 2
            Ap = self.reduce_sum(self.X_local.T @ (omega * (self.X_local @ p_dir))) + self.lam * p_dir
            curv = float(p_dir @ Ap)
            if not (0.0 < curv < np.inf and 0.0 < rv < np.inf):
                break
            alpha = rv / curv
            z = z + alpha * p_dir
            r = r - alpha * Ap
            v = r / M_diag
            rv_new = float(r @ v)
            p_dir = v + (rv_new / rv) * p_dir
            rv = rv_new
            iters = it

        self.pcg_iters += iters
        self.pcg_s += perf_counter() - tp
        return z, iters


def run_robust_decomposition(
    prob,
    method,
    delta,
    tol=1e-5,
    max_outer=80,
    budget=60.0,
    max_vertices=50000,
    fixed_outer_iters=None,
    z_star=None,
    f_star=None,
):
    """运行单阶段鲁棒外层分解（C0 / C1 / C2 / C2-single）。
    C0, C1, C2 统一开启历史对偶权重凸组合恢复，同时在每轮记录 U_single 与 U_recover 双证书；
    若 fixed_outer_iters 给定，则运行固定外轮数不提前退出（用于固定工作量阿姆达尔对比或单解/恢复同轨迹对比）。
    """
    base_method = "C2" if method == "C2-single" else method
    use_recovery = method != "C2-single"

    comm.Barrier()
    prob.reset_counters()
    prob.t0 = perf_counter()

    # 协调进程初始化不确定集表示（计时分离记录 vertex_enum_s）
    W_set = None
    vertex_count = 0
    vertex_enum_s = 0.0
    exceeded = 0
    if comm.rank == 0:
        if base_method == "C0":
            W_set, vertex_count, vertex_enum_s = enumerate_tv_vertices(prob.p0, delta, max_vertices=max_vertices)
            if W_set is None:
                exceeded = 1
        elif base_method == "C1":
            W_set = prob.p0[None, :].copy()
            vertex_count = 1
    flag_arr = np.array([exceeded, vertex_count, vertex_enum_s], dtype=np.float64)
    prob.bcast_array(flag_arr)
    if int(flag_arr[0]) == 1:
        sec = prob.elapsed()
        row = dict(
            method=method,
            p=comm.size,
            m=prob.m,
            delta=delta,
            iteration=0,
            status="vertex_budget_exceeded",
            seconds=sec,
            vertex_enum_s=float(flag_arr[2]),
            scenarios=int(flag_arr[1]),
            lp_calls=0,
            lp_build_s=0.0,
            lp_solve_s=0.0,
            sep_s=0.0,
            pcg_s=0.0,
            comm_s=prob.comm_s,
            recovery_scan_s=0.0,
            pcg_iters=0,
            mv=0,
            calls=prob.calls,
            bytes=prob.bytes,
            gap_single=None,
            gap_recover=None,
            score=None,
        )
        return [row], row, None

    # 纳入零初值模型 z_0 = 0
    z0 = np.zeros(prob.p, dtype=np.float64)
    ell0, _ = prob.losses_and_grad(z0, None)
    w_worst0, _, _ = worst_tv_oracle(prob.p0, delta, ell0)
    U_single = float(w_worst0 @ ell0)
    U_recover = U_single
    D_lower = 0.0  # R(z) >= 0, ell_j(z) >= 0

    history_z = [z0]
    L_cols = [ell0]
    r_list = [0.0]

    w_curr = prob.p0.copy()
    z_curr = z0.copy()
    beta_prev = None
    M_prev = U_single

    lp_calls_tot = 0
    lp_build_s = lp_solve_s = sep_s = 0.0
    max_master_cert_gap = 0.0
    target_changes = 0
    donor_jaccard_changes = []
    prev_target = None
    prev_donors = None
    last_lp_shape = (0, 0, 0, 0)

    trace = []
    for k in range(1, max_outer + 1):
        z_curr, _ = prob.solve_weighted_ridge_pcg(w_curr, z_curr, gap_tol=1e-9, max_cg=500)
        ell_k, grad_k = prob.losses_and_grad(z_curr, w_curr)
        reg_k = prob.reg(z_curr)
        inner_cert = float(grad_k @ grad_k) / (2.0 * prob.sigma)

        ts_sep = perf_counter()
        w_wk, tgt_k, don_k = worst_tv_oracle(prob.p0, delta, ell_k)
        sep_s += perf_counter() - ts_sep
        if prev_target is not None and tgt_k != prev_target:
            target_changes += 1
        if prev_donors is not None:
            s1, s2 = set(prev_donors), set(don_k)
            union = len(s1 | s2)
            donor_jaccard_changes.append(0.0 if union == 0 else 1.0 - len(s1 & s2) / union)
        prev_target, prev_donors = tgt_k, don_k

        F_zk = reg_k + float(w_wk @ ell_k)
        if F_zk < U_single:
            U_single = F_zk
        if F_zk < U_recover:
            U_recover = F_zk
        D_lower = max(D_lower, reg_k + float(w_curr @ ell_k) - inner_cert)

        history_z.append(z_curr)
        L_cols.append(ell_k)
        r_list.append(reg_k)

        # 解当前包含 z_0..z_k 的历史主问题，获取 M_k、最优凸组合系数 beta 与下一轮权重 w_{k+1}
        L_mat = np.column_stack(L_cols)  # (m, k+1)
        r_vec = np.asarray(r_list, dtype=np.float64)
        state = np.empty(prob.m + len(r_vec) + 3, dtype=np.float64)
        if comm.rank == 0:
            m_out = solve_master_csc(base_method, prob.p0, delta, L_mat, r_vec, W_set)
            W_set = m_out["W_set"]
            lp_calls_tot += m_out["lp_calls"]
            lp_build_s += m_out["build_s"]
            lp_solve_s += m_out["solve_s"]
            sep_s += m_out["sep_s"]
            cert_err = max(0.0, m_out["M_plus"] - m_out["M_minus"])
            max_master_cert_gap = max(max_master_cert_gap, cert_err)
            last_lp_shape = (m_out["n_rows"], m_out["n_cols"], m_out["nnz"], m_out["active_cuts"])
            state[:] = np.r_[m_out["w_next"], m_out["beta"], m_out["M_val"], m_out["M_plus"], 0 if W_set is None else len(W_set)]

        prob.bcast_array(state)
        w_next = state[: prob.m]
        beta_k = state[prob.m : prob.m + len(r_vec)]
        M_val, M_plus, scen_cnt = float(state[-3]), float(state[-2]), int(state[-1])

        # 凸组合恢复仅用于原始上界评估与输出，绝不篡改下一轮轨迹 w_next
        t_rec0 = perf_counter()
        z_combo = sum(beta_k[idx] * history_z[idx] for idx in np.flatnonzero(beta_k > 1e-12))
        if use_recovery or fixed_outer_iters is not None:
            ell_c, _ = prob.losses_and_grad(z_combo, None)
            w_wc, _, _ = worst_tv_oracle(prob.p0, delta, ell_c)
            F_combo = prob.reg(z_combo) + float(w_wc @ ell_c)
            if F_combo < U_recover:
                U_recover = F_combo
        else:
            F_combo = U_single
        prob.recovery_scan_s += perf_counter() - t_rec0

        gap_single = max(0.0, U_single - D_lower) / max(1.0, abs(U_single))
        gap_recover = max(0.0, U_recover - D_lower) / max(1.0, abs(U_recover))
        active_gap = gap_recover if use_recovery else gap_single

        extra_metrics = {}
        if z_star is not None:
            extra_metrics["z_err_single"] = float(np.linalg.norm(z_curr - z_star))
            extra_metrics["z_err_combo"] = float(np.linalg.norm(z_combo - z_star))
        if f_star is not None:
            extra_metrics["true_subopt_single"] = max(0.0, U_single - f_star) / max(1.0, abs(f_star))
            extra_metrics["true_subopt_recover"] = max(0.0, U_recover - f_star) / max(1.0, abs(f_star))

        sec = prob.elapsed()
        if fixed_outer_iters is not None:
            status = "fixed_done" if k >= fixed_outer_iters else "running"
        else:
            status = (
                "solved"
                if active_gap <= tol
                else ("timeout" if sec >= budget else ("outer_limit" if k >= max_outer else "running"))
            )

        row = dict(
            method=method,
            p=comm.size,
            m=prob.m,
            delta=delta,
            iteration=k,
            status=status,
            seconds=sec,
            score=active_gap,
            gap_single=gap_single,
            gap_recover=gap_recover,
            upper_single=U_single,
            upper_recover=U_recover,
            master_M=M_val,
            master_M_plus=M_plus,
            lower_D=D_lower,
            F_combo=F_combo,
            inner_cert=inner_cert,
            master_cert_gap=max_master_cert_gap,
            scenarios=scen_cnt,
            lp_calls=lp_calls_tot,
            vertex_enum_s=float(flag_arr[2]),
            lp_build_s=lp_build_s,
            lp_solve_s=lp_solve_s,
            sep_s=sep_s,
            pcg_s=prob.pcg_s,
            recovery_scan_s=prob.recovery_scan_s,
            comm_s=prob.comm_s,
            pcg_iters=prob.pcg_iters,
            mv=prob.mv,
            calls=prob.calls,
            bytes=prob.bytes,
            lp_rows=last_lp_shape[0],
            lp_cols=last_lp_shape[1],
            lp_nnz=last_lp_shape[2],
            active_cuts=last_lp_shape[3],
            target_changes=target_changes,
            mean_donor_turnover=float(np.mean(donor_jaccard_changes)) if donor_jaccard_changes else 0.0,
            **extra_metrics,
        )
        trace.append(row)
        if status != "running":
            break
        w_curr = w_next

    history_pack = (np.column_stack(L_cols), np.asarray(r_list, dtype=np.float64))
    return trace, trace[-1], history_pack
