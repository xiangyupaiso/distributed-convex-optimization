"""2g 专题通用行分片连续特征矩阵凸二次约束规划（Epigraph Convex QCQP）分布式求解器。

求解标准多约束上镜图凸二次规划：
    min_{z in R^p, t in R}  B(z) + alpha * t
    s.t.                    ell_j(z) - t <= 0,   j = 1, ..., m

其中：
  - X in R^{N x p} 按样本行均衡切分在 P 个 MPI 工作进程上，未知参数向量 z in R^p 全局复制；
  - ell_j(z) = ||X_{(j)} z - y_{(j)}||_2^2 / (2 n_j)，p_j = n_j / N；
  - B(z) = (lambda / (2 N)) ||z||_2^2 + (1 - alpha) sum_{j=1}^m p_j ell_j(z)，sigma = lambda / N。

实现算法：
  - B0          : 联合 PHR 增广拉格朗日法（d_t = -g_t / max(1, rho * m)）
  - B0-local    : 激活集局部曲率步长联合 PHR-ALM（d_t = -g_t / max(1, rho * |A_t|)，机制消融对照）
  - B0cache     : 联合 PHR-ALM + 方向二次多项式系数一次归约缓存
  - B1          : 单纯形阈值投影精确消去 t 的约化 PHR-ALM
  - B2          : 精确消去 t + 方向二次多项式缓存
  - B2reuse     : 精确消去 t + 方向二次多项式缓存 + 接受步仿射残差递推（每外轮末回扫原始数据核验）
  - B3-tight    : 乘子指数加权一阶鞍点法（内层分布式 PCG 强凸间隙 <= min(1e-9, 1e-2 * tol^2)）
  - B3-adaptive : 乘子指数加权一阶鞍点法（内层分布式 PCG 强凸间隙 <= min(1e-2 / k^4, 0.1 * tol)）
  - B3-recover  : 在 B3-adaptive 基础上，用平均乘子 bar_q 重解一次原始最优响应以诊断遍历平均驻点残差
"""
from time import perf_counter
import numpy as np
from mpi4py import MPI

comm = MPI.COMM_WORLD


def project_simplex_mass(v, mass=0.5):
    """投影向量 v 到非负单纯形 {q >= 0 : 1^T q = mass}，返回 (投影点 q_hat, 阈值 tau)。"""
    s = np.sort(v)[::-1]
    tau = float(np.max((np.cumsum(s) - mass) / np.arange(1, s.size + 1)))
    return np.maximum(v - tau, 0.0), tau


class DistributedQCQP:
    """按样本行均衡切分 X in R^{N x p}，精确统计矩阵向量乘、集合通信次数与逻辑字节。"""

    def __init__(self, X, y, group, lam=10.0, alpha=0.5):
        self.N, self.p = map(int, X.shape)
        self.lam = float(lam)
        self.alpha = float(alpha)
        self.sigma = self.lam / self.N

        counts = np.bincount(group)
        if np.any(counts == 0):
            raise ValueError("Empty constraint group encountered")
        self.m = int(len(counts))
        self.counts = counts.astype(np.float64)
        self.share = self.counts / self.N

        cuts = (np.arange(comm.size + 1) * self.N) // comm.size
        lo, hi = int(cuts[comm.rank]), int(cuts[comm.rank + 1])
        self.X_local = np.ascontiguousarray(X[lo:hi], dtype=np.float64)
        self.y_local = np.ascontiguousarray(y[lo:hi], dtype=np.float64)
        self.g_local = np.ascontiguousarray(group[lo:hi], dtype=np.int32)
        self.N_local = int(hi - lo)
        self.reset_stats()

    def reset_stats(self):
        self.calls = 0
        self.bytes = 0
        self.mv_x = 0
        self.mv_xt = 0
        self.cg_iters = 0
        self.wait_s = 0.0
        self.prep_s = 0.0
        self.poly_s = 0.0
        self.trial_s = 0.0
        self.verify_s = 0.0
        self._cached_z = None
        self._cached_r = None

    def reduce_sum(self, arr):
        if comm.size == 1:
            return arr.copy() if isinstance(arr, np.ndarray) else float(arr)
        scalar = np.ndim(arr) == 0
        x = np.ascontiguousarray(arr, dtype=np.float64)
        out = np.empty_like(x)
        t0 = perf_counter()
        comm.Allreduce(x, out, op=MPI.SUM)
        self.wait_s += perf_counter() - t0
        self.calls += 1
        self.bytes += int(x.nbytes)
        return float(out) if scalar else out

    def elapsed(self):
        dt = perf_counter() - self.t0
        if comm.size == 1:
            return dt
        x = np.array(dt, dtype=np.float64)
        out = np.empty_like(x)
        t0 = perf_counter()
        comm.Allreduce(x, out, op=MPI.MAX)
        self.wait_s += perf_counter() - t0
        self.calls += 1
        self.bytes += int(x.nbytes)
        return float(out)

    def start(self, need_diag=True):
        comm.Barrier()
        self.reset_stats()
        self.t0 = perf_counter()
        if need_diag:
            sq_local = np.sum(self.X_local ** 2, axis=0)
            sq_all = self.reduce_sum(sq_local)
            self.diag = (sq_all + self.lam) / self.N
            self.mv_x += 1
        self.prep_s = perf_counter() - self.t0

    def residual_local(self, z, force_raw=False):
        if force_raw or self._cached_z is not z:
            self.mv_x += 1
            self._cached_r = self.X_local @ z - self.y_local
            self._cached_z = z
        return self._cached_r

    def set_cached_residual(self, z_new, r_new):
        self._cached_z = z_new
        self._cached_r = r_new

    def reg(self, z):
        # z 在所有进程一致复制，正则项本地一次计算，绝不重复 MPI 累加
        return 0.5 * self.lam * float(z @ z) / self.N

    def losses(self, z, force_raw=False):
        r = self.residual_local(z, force_raw=force_raw)
        part = np.bincount(self.g_local, weights=r * r, minlength=self.m)
        return self.reduce_sum(part) / (2.0 * self.counts)

    def grad_Fq(self, z, q_weights, force_raw=False):
        """计算 nabla F_q(z) = nabla [ B(z) + sum_j q_j ell_j(z) ]，总权重 w = (1-alpha)*p + q_weights。"""
        r = self.residual_local(z, force_raw=force_raw)
        total_group_w = (1.0 - self.alpha) * self.share + q_weights
        sample_scale = (total_group_w / self.counts)[self.g_local]
        self.mv_xt += 1
        g_local = self.X_local.T @ (r * sample_scale)
        return self.reduce_sum(g_local) + (self.lam / self.N) * z

    def poly_along(self, z, dz):
        """一次归约长度 2m 的向量，获得各组二次多项式系数；正则项系数本地直接计算。"""
        tp = perf_counter()
        r = self.residual_local(z)
        self.mv_x += 1
        w = self.X_local @ dz
        a_local = np.bincount(self.g_local, weights=r * w, minlength=self.m)
        b_local = np.bincount(self.g_local, weights=w * w, minlength=self.m)
        ab = self.reduce_sum(np.r_[a_local, b_local])
        a_coeff = ab[: self.m] / self.counts
        b_coeff = ab[self.m :] / (2.0 * self.counts)
        r1 = self.lam * float(z @ dz) / self.N
        r2 = 0.5 * self.lam * float(dz @ dz) / self.N
        self.poly_s += perf_counter() - tp
        return a_coeff, b_coeff, r1, r2, w

    def check_kkt(self, z, t, nu):
        """回扫原始样本复算 6 项 KKT 指标，同时输出原生状态与 t_rec = max_j ell_j(z) 恢复状态及瓶颈项。"""
        tv = perf_counter()
        loss = self.losses(z, force_raw=True)
        reg_val = self.reg(z)
        ell_max = float(np.max(loss))
        U = reg_val + (1.0 - self.alpha) * float(self.share @ loss) + self.alpha * ell_max
        H = max(1.0, abs(U))

        g_nu = self.grad_Fq(z, nu)
        stat_nu = float(g_nu @ g_nu) / (2.0 * self.sigma * H)

        q_proj, _ = project_simplex_mass(nu, self.alpha)
        if np.allclose(q_proj, nu, rtol=0.0, atol=1e-15):
            g_q = g_nu
        else:
            g_q = self.grad_Fq(z, q_proj)
        # U(z) - D(z, q_proj) 恒等于 sum_j q_proj_j (ell_max - ell_j) + ||nabla F_{q_proj}||^2 / (2 sigma)
        dual_gap = (float(q_proj @ (ell_max - loss)) + float(g_q @ g_q) / (2.0 * self.sigma)) / H
        dual_gap = max(0.0, dual_gap)

        primal_viol = float(np.max(np.maximum(0.0, loss - t)))
        neg_viol = float(np.max(np.maximum(0.0, -nu)))
        mass_viol = float(abs(np.sum(nu) - self.alpha))
        comp_viol = float(np.max(np.abs(nu * (loss - t))))

        terms = dict(
            gap=dual_gap,
            stationarity_sq=stat_nu,
            primal=primal_viol,
            negative=neg_viol,
            mass=mass_viol,
            comp=comp_viol,
        )
        bottleneck = max(terms, key=terms.get)
        score = float(terms[bottleneck])

        # 统一恢复状态 t_rec = ell_max
        comp_rec = float(np.max(np.abs(nu * (loss - ell_max))))
        recovered_score = float(max(dual_gap, stat_nu, 0.0, neg_viol, mass_viol, comp_rec))
        active_support = int(np.sum(loss >= ell_max - 1e-4))
        self.verify_s += perf_counter() - tv
        return dict(
            objective=U,
            lower=U - dual_gap * H,
            score=score,
            recovered_score=recovered_score,
            bottleneck=bottleneck,
            active_support=active_support,
            t_val=float(t),
            ell_max=ell_max,
            **terms,
        )

    def weighted_ridge_pcg(self, q_weights, z_init, gap_tol, max_cg=500):
        """分布式对角预条件共轭梯度法解 (X^T W_q X + lam I) z = X^T W_q y，以真实强凸间隙 ||r||^2/(2 lam N) 判停。"""
        total_group_w = (1.0 - self.alpha) * self.share + q_weights
        # (W_q)_{ii} = N * total_group_w[j] / n_j = 1 - alpha + q_j / p_j
        w_sample = (self.N * total_group_w / self.counts)[self.g_local]

        # 动态对角预条件器与右端项一次合并归约（长度 2p）
        wx_local = self.X_local * w_sample[:, None]
        diag_local = np.sum(wx_local * self.X_local, axis=0)
        rhs_local = wx_local.T @ self.y_local
        self.mv_x += 1
        self.mv_xt += 1
        packed = self.reduce_sum(np.r_[diag_local, rhs_local])
        M_diag = packed[: self.p] + self.lam
        rhs = packed[self.p :]

        z = z_init.copy()
        if np.any(z != 0.0):
            self.mv_x += 1
            self.mv_xt += 1
            Az = self.reduce_sum(self.X_local.T @ (w_sample * (self.X_local @ z))) + self.lam * z
        else:
            Az = np.zeros_like(z)
        r = rhs - Az
        v = r / M_diag
        rv = float(r @ v)
        p_dir = v.copy()

        iters = 0
        for it in range(1, max_cg + 1):
            # nabla F_q(z) = -r / N，强凸间隙 ||nabla F_q||^2 / (2 sigma) = ||r||^2 / (2 lam N)
            cg_gap = float(r @ r) / (2.0 * self.lam * self.N)
            if cg_gap <= gap_tol:
                break
            self.mv_x += 1
            self.mv_xt += 1
            Ap = self.reduce_sum(self.X_local.T @ (w_sample * (self.X_local @ p_dir))) + self.lam * p_dir
            curv = float(p_dir @ Ap)
            if not (0.0 < curv < np.inf and 0.0 < rv < np.inf):
                break
            alpha_step = rv / curv
            z = z + alpha_step * p_dir
            r = r - alpha_step * Ap
            v = r / M_diag
            rv_new = float(r @ v)
            p_dir = v + (rv_new / rv) * p_dir
            rv = rv_new
            iters = it

        self.cg_iters += iters
        final_cg_gap = float(r @ r) / (2.0 * self.lam * self.N)
        return z, iters, final_cg_gap


def solve_qcqp(prob, method, tol=1e-5, rho=10.0, eta=None, outer_limit=200, inner_limit=500, budget=120.0):
    """统一入口运行 PHR-ALM 变体或 MW-PD 变体，返回完整检查点轨迹与末行汇总。"""
    is_mw = method.startswith("B3")
    prob.start(need_diag=not is_mw)
    trace = []

    z = np.zeros(prob.p, dtype=np.float64)
    nu0 = prob.alpha * prob.share
    loss0 = prob.losses(z, force_raw=True)
    t = float(np.max(loss0))

    def record_point(info, k, inner_steps, backs, mw_updates=0, extra=None, force_status=""):
        sec = prob.elapsed()
        status = force_status or (
            "solved"
            if info["score"] <= tol
            else ("timeout" if sec >= budget else ("outer_limit" if k >= outer_limit else "running"))
        )
        row = dict(
            method=method,
            p=comm.size,
            tol=tol,
            rho=rho,
            iteration=k,
            inner_steps=inner_steps,
            backtracks=backs,
            mw_updates=mw_updates,
            cg_iters=prob.cg_iters,
            seconds=sec,
            prep_s=prob.prep_s,
            poly_s=prob.poly_s,
            trial_s=prob.trial_s,
            verify_s=prob.verify_s,
            wait_s=prob.wait_s,
            mv_x=prob.mv_x,
            mv_xt=prob.mv_xt,
            mv_total=prob.mv_x + prob.mv_xt,
            calls=prob.calls,
            bytes=prob.bytes,
            status=status,
            **info,
        )
        if extra:
            row.update(extra)
        trace.append(row)
        return status != "running"

    # 统一记录零初值点 k = 0
    init_info = prob.check_kkt(z, t, nu0)
    if record_point(init_info, 0, 0, 0, mw_updates=0):
        return trace, trace[-1]

    if not is_mw:
        if method not in ("B0", "B0-local", "B0cache", "B1", "B2", "B2reuse"):
            raise ValueError(f"Unsupported PHR method: {method}")
        reduced = method in ("B1", "B2", "B2reuse")
        cache = method in ("B0cache", "B2", "B2reuse")
        reuse_res = method == "B2reuse"
        local_dt = method == "B0-local"

        nu = nu0.copy()
        loss = loss0.copy()
        reg_val = 0.0
        steps = backs = 0

        for k in range(1, outer_limit + 1):
            inner_tol = 1e-2 / (k ** 4)
            for j in range(inner_limit + 1):
                if j and j % 25 == 0 and prob.elapsed() >= budget:
                    info = prob.check_kkt(z, t, nu)
                    record_point(info, k, steps, backs, force_status="timeout")
                    return trace, trace[-1]

                v = nu + rho * loss
                q_hat, tau = project_simplex_mass(v, prob.alpha)
                if reduced:
                    t = tau / rho
                    q = q_hat
                    t_gap = 0.0
                else:
                    raw = v - rho * t
                    q = np.maximum(raw, 0.0)
                    diff = q - q_hat
                    t_gap = float(diff @ diff + 2.0 * (q_hat @ (q - raw))) / (2.0 * rho)

                # 两项数学等价内层证书：t_gap + ||nabla F_{q_hat}(z)||^2 / (2 sigma) <= 1e-2 / k^4
                g_qhat = None
                if t_gap <= inner_tol:
                    g_qhat = prob.grad_Fq(z, q_hat)
                    if t_gap + float(g_qhat @ g_qhat) / (2.0 * prob.sigma) <= inner_tol:
                        break

                if j == inner_limit:
                    info = prob.check_kkt(z, t, nu)
                    record_point(info, k, steps, backs, force_status="inner_limit")
                    return trace, trace[-1]

                g_z = g_qhat if reduced else prob.grad_Fq(z, q)
                dz = -g_z / prob.diag
                if reduced:
                    gt = 0.0
                    dt = 0.0
                else:
                    gt = prob.alpha - float(np.sum(q))
                    denom_t = max(1.0, rho * max(1, int(np.sum(q > 0.0)))) if local_dt else max(1.0, rho * prob.m)
                    dt = -gt / denom_t

                if cache:
                    d1, d2, r1, r2, w_local = prob.poly_along(z, dz)
                    slope = r1 + float(((1.0 - prob.alpha) * prob.share + q) @ d1) + gt * dt
                else:
                    w_local = None
                    slope = float(g_z @ dz) + gt * dt

                step = 1.0
                tt0 = perf_counter()
                for _ in range(30):
                    if cache:
                        new_loss = loss + step * (d1 + step * d2)
                        new_reg = reg_val + step * (r1 + step * r2)
                    else:
                        trial_z = z + step * dz
                        new_loss = prob.losses(trial_z)
                        new_reg = prob.reg(trial_z)

                    new_v = nu + rho * new_loss
                    if reduced:
                        new_q, new_tau = project_simplex_mass(new_v, prob.alpha)
                        new_t = new_tau / rho
                    else:
                        new_t = t + step * dt
                        new_q = np.maximum(new_v - rho * new_t, 0.0)

                    change = (
                        (new_reg - reg_val)
                        + float(((1.0 - prob.alpha) * prob.share) @ (new_loss - loss))
                        + prob.alpha * (new_t - t)
                        + float((new_q - q) @ (new_q + q)) / (2.0 * rho)
                    )
                    if np.isfinite(change) and change <= 1e-4 * step * slope:
                        r_old = prob.residual_local(z) if reuse_res else None
                        z = z + step * dz if cache else trial_z
                        if reuse_res:
                            prob.set_cached_residual(z, r_old + step * w_local)
                        loss, reg_val, t = new_loss, new_reg, new_t
                        steps += 1
                        break
                    step *= 0.5
                    backs += 1
                else:
                    prob.trial_s += perf_counter() - tt0
                    info = prob.check_kkt(z, t, nu)
                    record_point(info, k, steps, backs, force_status="line_search")
                    return trace, trace[-1]
                prob.trial_s += perf_counter() - tt0

            # 外层乘子原生更新，并强制从原始样本回扫复核（消除任何缓存累积漂移）
            nu = q
            info = prob.check_kkt(z, t, nu)
            loss = prob.losses(z)  # 已由 check_kkt 刷新原始残差缓存
            reg_val = prob.reg(z)
            if record_point(info, k, steps, backs):
                break
        return trace, trace[-1]

    # MW-PD (B3-tight / B3-adaptive / B3-recover)
    if eta is None:
        eta = 8.0 / np.sqrt(outer_limit)
    q = nu0.copy()
    z_curr = z.copy()
    z_avg = np.zeros_like(z)
    q_avg = np.zeros_like(q)

    for k in range(1, outer_limit + 1):
        if method == "B3-tight":
            cg_tol = min(1e-9, 1e-2 * (tol ** 2))
        else:
            cg_tol = min(1e-2 / (k ** 4), 0.1 * tol)

        z_curr, _, cg_gap = prob.weighted_ridge_pcg(q, z_curr, gap_tol=cg_tol, max_cg=inner_limit)
        loss_curr = prob.losses(z_curr, force_raw=True)

        # 严格配对平均 (z_k, q_k)，真实已完成的乘子指数更新次数为 k - 1
        z_avg = z_avg + (z_curr - z_avg) / k
        q_avg = q_avg + (q - q_avg) / k

        if method == "B3-recover":
            # 在平均乘子 q_avg 上求解最优原始响应，消除遍历平均导致的 nabla F_{q_avg}(z_avg) != 0
            z_eval, _, _ = prob.weighted_ridge_pcg(q_avg, z_avg, gap_tol=min(1e-9, 0.05 * tol), max_cg=inner_limit)
        else:
            z_eval = z_avg

        loss_eval = prob.losses(z_eval, force_raw=True)
        t_eval = float(np.max(loss_eval))
        info = prob.check_kkt(z_eval, t_eval, q_avg)
        if record_point(info, k, prob.cg_iters, 0, mw_updates=k - 1, extra=dict(eta=eta, cg_gap=cg_gap)):
            break

        # 数值稳定的 log-sum-exp 指数乘子更新 -> q_{k+1}
        logits = np.log(np.maximum(q, 1e-300)) + eta * loss_curr
        w = np.exp(logits - np.max(logits))
        q = prob.alpha * w / np.sum(w)

    return trace, trace[-1]
