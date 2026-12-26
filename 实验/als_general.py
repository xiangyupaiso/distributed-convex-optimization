"""1k 专题通用分布式两块强凸最小二乘求解器与精确计时/证书模块。

求解标准分块耦合强凸二次优化问题：
    min_{u, v} F(u, v) = ||A u + B v - y||_2^2 / (2 N) + (la ||u||_2^2 + lb ||v||_2^2) / (2 N)

其中局部块变量 u 按完整局部块切分在 P 个 MPI 工作进程上（D = A^T A + la I 分块对角），
全局耦合变量 v 长度为 p2（E = B^T B + lb I 为正对角阵），各进程复制 v 并通过 AllReduceSum 同步。
支持算法：
  - A0     : 标准分布式块交替最小化（Block ALS / Backfitting）
  - A1     : 保持预测不变的等权平移交替法（仅当结构不变性 A U_0 = B G 成立时调用）
  - A2     : 粗子空间 Galerkin 联合校正交替法（SC-ALS，含完整的分布式粗空间准备计时）
  - A3     : 对角预条件舒尔补共轭梯度法（Schur-PCG，预条件算子 E）
  - A3+SC  : 两层粗子空间预条件舒尔补共轭梯度法（预条件算子 P_2）
"""
from time import perf_counter
import numpy as np
from mpi4py import MPI
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix

comm = MPI.COMM_WORLD


class TwoBlockProblem:
    """按完整局部块切分观测与粗子空间基，统一统计计算量、同步次数与逻辑字节。"""

    def __init__(self, block_id, col_id, feat, y, p2, la, lb, U_coarse=None, G_shift=None):
        self.N = int(len(block_id))
        self.M = int(block_id[-1]) + 1
        self.p2 = int(p2)
        self.d = int(feat.shape[1])
        self.p1 = self.M * self.d
        self.la = float(la)
        self.lb = float(lb)
        self.sigma = min(self.la, self.lb) / self.N

        # 按观测条数近似均衡地切分完整局部块
        cuts = np.r_[0, block_id[np.arange(1, comm.size) * self.N // comm.size], self.M]
        for r in range(1, comm.size):
            if cuts[r] <= cuts[r - 1]:
                cuts[r] = min(self.M - (comm.size - r), cuts[r - 1] + 1)
        lo, hi = int(cuts[comm.rank]), int(cuts[comm.rank + 1])
        if hi <= lo:
            raise ValueError(f"Rank {comm.rank} received empty block partition [{lo}, {hi})")
        self.lo, self.hi = lo, hi
        self.M_local = hi - lo
        self.p1_local = self.M_local * self.d

        j, k = np.searchsorted(block_id, [lo, hi])
        self.b_local = (block_id[j:k] - lo).astype(np.int32)
        self.c_local = col_id[j:k].astype(np.int32)
        self.feat_local = np.ascontiguousarray(feat[j:k], dtype=np.float64)
        self.y_local = np.ascontiguousarray(y[j:k], dtype=np.float64)
        self.N_local = int(k - j)

        # 可选的粗子空间基 U_c (形状 M*d x r_c) 按本地块行切片
        if U_coarse is not None and U_coarse.shape[1] > 0:
            self.Uc_local = np.ascontiguousarray(
                U_coarse[lo * self.d : hi * self.d], dtype=np.float64
            )
            self.rc = int(self.Uc_local.shape[1])
        else:
            self.Uc_local = np.zeros((self.p1_local, 0), dtype=np.float64)
            self.rc = 0

        self.G_shift = None if G_shift is None else np.ascontiguousarray(G_shift, dtype=np.float64)
        self.reset_counters()

    def reset_counters(self):
        self.calls = 0
        self.bytes = 0
        self.mv = 0
        self.solves = 0
        self.wait_s = 0.0
        self.t_common_prep = 0.0
        self.t_method_prep = 0.0
        self.t_verify = 0.0

    def reduce_sum(self, arr):
        if comm.size == 1:
            return arr.copy() if isinstance(arr, np.ndarray) else float(arr)
        scalar = np.ndim(arr) == 0
        x = np.ascontiguousarray(arr, dtype=np.float64)
        out = np.empty_like(x)
        t = perf_counter()
        comm.Allreduce(x, out, op=MPI.SUM)
        self.wait_s += perf_counter() - t
        self.calls += 1
        self.bytes += int(x.nbytes)
        return float(out) if scalar else out

    def elapsed(self):
        dt = perf_counter() - self.t0
        if comm.size == 1:
            return dt
        x = np.array(dt, dtype=np.float64)
        out = np.empty_like(x)
        t = perf_counter()
        comm.Allreduce(x, out, op=MPI.MAX)
        self.wait_s += perf_counter() - t
        self.calls += 1
        self.bytes += int(x.nbytes)
        return float(out)

    def build_common(self):
        """构造局部稀疏算子 A_p、交叉算子 C_p = A_p^T B_p、块对角逆 D_p^{-1} 及全局对角 E。"""
        comm.Barrier()
        self.reset_counters()
        self.t0 = perf_counter()

        n_obs, d = self.N_local, self.d
        rows = np.repeat(np.arange(n_obs, dtype=np.int32), d)
        cols = (self.b_local[:, None] * d + np.arange(d, dtype=np.int32)).ravel()
        self.A_csr = csr_matrix((self.feat_local.ravel(), (rows, cols)), shape=(n_obs, self.p1_local))
        self.At_csr = self.A_csr.T.tocsr()

        # C_p = A_p^T B_p (形状 p1_local x p2)
        c_cols = np.repeat(self.c_local, d)
        self.C_csr = csr_matrix((self.feat_local.ravel(), (cols, c_cols)), shape=(self.p1_local, self.p2))
        self.Ct_csr = self.C_csr.T.tocsr()
        self.mv += 1

        # 每个局部块 D_b = sum_{i in b} g g^T + la I_d
        outer = (self.feat_local[:, :, None] * self.feat_local[:, None, :]).reshape(n_obs, d * d)
        gram = np.zeros((self.M_local, d * d), dtype=np.float64)
        np.add.at(gram, self.b_local, outer)
        self.D_blocks = gram.reshape(self.M_local, d, d) + self.la * np.eye(d)
        self.D_inv = np.linalg.inv(self.D_blocks)

        self.hu_local = (self.At_csr @ self.y_local).reshape(self.M_local, d)
        deg_local = np.bincount(self.c_local, minlength=self.p2).astype(np.float64)
        hv_local = np.bincount(self.c_local, weights=self.y_local, minlength=self.p2).astype(np.float64)
        yy_local = float(self.y_local @ self.y_local)

        packed = self.reduce_sum(np.r_[deg_local, hv_local, yy_local])
        self.deg = packed[: self.p2]
        self.hv = packed[self.p2 : 2 * self.p2]
        self.yy = float(packed[-1])
        self.E = self.deg + self.lb
        self.t_common_prep = perf_counter() - self.t0

    def apply_D_local(self, u_mat):
        """计算 D_p u_p，u_mat 形状为 (M_local, d) 或 (p1_local, k)。"""
        if u_mat.ndim == 2 and u_mat.shape[0] == self.p1_local:
            k = u_mat.shape[1]
            u3 = u_mat.reshape(self.M_local, self.d, k)
            return np.einsum("bij,bjk->bik", self.D_blocks, u3).reshape(self.p1_local, k)
        return np.einsum("bij,bj->bi", self.D_blocks, u_mat)

    def solve_D_local(self, rhs_mat):
        self.solves += self.M_local
        return np.einsum("bij,bj->bi", self.D_inv, rhs_mat)

    def cross_Cv(self, v):
        self.mv += 1
        return (self.C_csr @ v).reshape(self.M_local, self.d)

    def trans_Ctu(self, u_mat):
        self.mv += 1
        return self.reduce_sum(self.Ct_csr @ u_mat.ravel())

    def paired_point(self, v):
        u = self.solve_D_local(self.hu_local - self.cross_Cv(v))
        r = self.hv - self.trans_Ctu(u) - self.E * v
        return u, r

    def raw_verify(self, u_mat, v):
        """回扫原始局部观测，独立验算真实目标值与完整两块梯度范数上界。"""
        tv0 = perf_counter()
        self.mv += 2
        res_local = self.A_csr @ u_mat.ravel() + v[self.c_local] - self.y_local
        gu_local = self.At_csr @ res_local + self.la * u_mat.ravel()
        gv_part = np.bincount(self.c_local, weights=res_local, minlength=self.p2).astype(np.float64)

        s_res2 = float(res_local @ res_local)
        s_u2 = float(u_mat.ravel() @ u_mat.ravel())
        s_gu2 = float(gu_local @ gu_local)

        red = self.reduce_sum(np.r_[gv_part, s_res2, s_u2, s_gu2])
        gv = red[: self.p2] + self.lb * v
        tot_res2, tot_u2, tot_gu2 = float(red[-3]), float(red[-2]), float(red[-1])

        F_true = (tot_res2 + self.la * tot_u2 + self.lb * float(v @ v)) / (2.0 * self.N)
        grad_norm2 = (tot_gu2 + float(gv @ gv)) / (self.N ** 2)
        true_bound = grad_norm2 / (2.0 * self.sigma)
        true_gap = true_bound / max(1.0, abs(F_true))
        self.t_verify += perf_counter() - tv0
        return F_true, true_gap


def build_coarse_operator(prob, mode="general"):
    """构造粗子空间算子并计入 method_prep。
    mode='intercept_sm': 满足 A U_c = B 1 = 1_N 的秩一全局截距 Sherman-Morrison 快速路径（0 额外归约）
    mode='general'     : 一般粗子空间 U_c，归约 W = C^T U_c 与 H = U_c^T D U_c 并对 T 做 Cholesky 分解
    """
    tm0 = perf_counter()
    if mode == "intercept_sm":
        invE_d = prob.deg / prob.E
        denom = prob.la * prob.M + prob.lb * float(np.sum(invE_d))
        prob.t_method_prep += perf_counter() - tm0

        def apply_P2_inv(r):
            er = r / prob.E
            coeff = float(prob.deg @ er) / denom
            return er + invE_d * coeff

        return apply_P2_inv

    if prob.rc == 0:
        prob.t_method_prep += perf_counter() - tm0
        return lambda r: r / prob.E

    Uc = prob.Uc_local
    W_local = prob.Ct_csr @ Uc  # (p2, rc)
    prob.mv += 1
    DUc_local = prob.apply_D_local(Uc)  # (p1_local, rc)
    H_local = Uc.T @ DUc_local  # (rc, rc)

    packed = prob.reduce_sum(np.r_[W_local.ravel(), H_local.ravel()])
    W = packed[: prob.p2 * prob.rc].reshape(prob.p2, prob.rc)
    H = packed[prob.p2 * prob.rc :].reshape(prob.rc, prob.rc)
    H = 0.5 * (H + H.T)

    invE_W = W / prob.E[:, None]
    T = H - W.T @ invE_W
    T = 0.5 * (T + T.T)
    c_fac = cho_factor(T, lower=True, check_finite=True)
    prob.t_method_prep += perf_counter() - tm0

    def apply_P2_inv(r):
        er = r / prob.E
        rhs = W.T @ er
        z = cho_solve(c_fac, rhs, check_finite=False)
        return er + invE_W @ z

    return apply_P2_inv


def run_solver(prob, method, tol=1e-5, max_iter=1000, budget=120.0, coarse_mode="general"):
    """在已初始化分片的 TwoBlockProblem 上完整计时运行单一方法，返回轨迹与汇总字典。"""
    prob.build_common()
    v = np.zeros(prob.p2, dtype=np.float64)
    trace = []

    if method == "A0":
        apply_P2_inv = None
    elif method == "A1":
        tm0 = perf_counter()
        if prob.G_shift is None:
            raise ValueError("A1 requires G_shift satisfying A U_0 = B G_shift")
        G = prob.G_shift
        M1 = prob.M * prob.la * np.eye(G.shape[1]) + prob.lb * (G.T @ G)
        c1_fac = cho_factor(0.5 * (M1 + M1.T), lower=True)
        prob.t_method_prep += perf_counter() - tm0
        apply_P2_inv = None
    elif method in ("A2", "A3+SC"):
        apply_P2_inv = build_coarse_operator(prob, mode=coarse_mode)
    elif method == "A3":
        apply_P2_inv = lambda r: r / prob.E
    else:
        raise ValueError(f"Unknown method: {method}")

    def check_paired(u, v_curr, r, k):
        uh = prob.reduce_sum(float(u.ravel() @ prob.hu_local.ravel()))
        U_val = (prob.yy - uh - float(v_curr @ (prob.hv + r))) / (2.0 * prob.N)
        bound = float(r @ r) / (2.0 * (prob.N ** 2) * prob.sigma)
        gap = max(0.0, bound) / max(1.0, abs(U_val))
        verified = False
        if gap <= tol or k >= max_iter:
            U_true, gap_true = prob.raw_verify(u, v_curr)
            U_val, gap = U_true, gap_true
            verified = True
        sec = prob.elapsed()
        status = (
            "solved"
            if (verified and gap <= tol)
            else ("timeout" if sec >= budget else ("outer_limit" if k >= max_iter else "running"))
        )
        row = dict(
            method=method,
            p=comm.size,
            iteration=k,
            seconds=sec,
            common_prep_s=prob.t_common_prep,
            method_prep_s=prob.t_method_prep,
            verify_s=prob.t_verify,
            solve_s=max(0.0, sec - prob.t_common_prep - prob.t_method_prep - prob.t_verify),
            wait_s=prob.wait_s,
            mv=prob.mv,
            solves=prob.solves,
            calls=prob.calls,
            bytes=prob.bytes,
            objective=U_val,
            gap=gap,
            status=status,
        )
        trace.append(row)
        return status != "running", verified and (gap > tol)

    if method in ("A0", "A1", "A2"):
        for k in range(1, max_iter + 1):
            u, r = prob.paired_point(v)
            done, _ = check_paired(u, v, r, k)
            if done:
                break
            if method == "A0":
                v = v + r / prob.E
            elif method == "A1":
                delta = r / prob.E
                v_tilde = v + delta
                q = prob.G_shift.T @ (-prob.deg * delta)
                c_vec = cho_solve(c1_fac, q, check_finite=False)
                v = v_tilde - prob.G_shift @ c_vec
            else:  # A2
                v = v + apply_P2_inv(r)
    else:  # A3 or A3+SC
        u, r = prob.paired_point(v)
        z = apply_P2_inv(r)
        rz = float(r @ z)
        p_dir = z.copy()
        for k in range(1, max_iter + 1):
            done, need_restart = check_paired(u, v, r, k)
            if done:
                break
            if need_restart:
                u, r = prob.paired_point(v)
                z = apply_P2_inv(r)
                rz = float(r @ z)
                p_dir = z.copy()
            du = -prob.solve_D_local(prob.cross_Cv(p_dir))
            Sp = prob.E * p_dir + prob.trans_Ctu(du)
            curv = float(p_dir @ Sp)
            if not (0.0 < curv < np.inf and 0.0 < rz < np.inf):
                raise ArithmeticError(f"{method} lost positive curvature at step {k}: curv={curv}, rz={rz}")
            alpha = rz / curv
            u = u + alpha * du
            v = v + alpha * p_dir
            r = r - alpha * Sp
            z = apply_P2_inv(r)
            rz_new = float(r @ z)
            p_dir = z + (rz_new / rz) * p_dir
            rz = rz_new

    return trace, trace[-1]
