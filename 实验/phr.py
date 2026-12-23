"""2g：固定 α=1/2 的分布式不等式增广拉格朗日法。"""

import numpy as np


def _projection(v, mass):
    # 所有前缀阈值的最大值即为活动前缀的阈值。
    s = np.sort(v)[::-1]
    tau = np.max((np.cumsum(s) - mass) / np.arange(1, s.size + 1))
    return np.maximum(v - tau, 0.), tau


def project(v, mass=0.5):
    """投影到非负且总和为 mass 的单纯形。

    >>> np.allclose(project(np.array([1., -1., 1.])), [.25, 0., .25])
    True
    """
    return _projection(v, mass)[0]


def solve(p, method, log, rho=1., outer=200, inner=500):
    """B0 联合更新，B1 消元，B2 消元加缓存，B0cache 只加缓存。"""
    if method not in ("B0", "B0cache", "B1", "B2") or rho <= 0:
        raise ValueError("请检查方法名称和正罚参数")
    reduced = method in ("B1", "B2")
    cache = method in ("B0cache", "B2")
    alpha = 0.5
    base = (1 - alpha) * p.share
    y = alpha * p.share
    z = p.zero.copy()
    loss, reg = p.loss(z), p.reg(z)
    t = loss.max()
    steps = backs = 0

    for k in range(1, outer + 1):
        tol = 1e-2 / k**4
        for j in range(inner + 1):
            if j and j % 20 == 0 and p.expired():
                log(z, t, y, k, steps, backs, reason="timeout")
                return z, t, y

            v = y + rho * loss
            qbar, tau = _projection(v, alpha)
            if reduced:
                t = tau / rho
                q, t_gap = qbar, 0.
            else:
                raw = v - rho * t
                q = np.maximum(raw, 0.)
                # 配方后避免两个相近的目标值相减。
                diff = q - qbar
                t_gap = (diff @ diff + 2 * (qbar @ (q - raw))) / (2 * rho)
            if t_gap <= tol:
                g = p.grad(z, base + qbar)
                if t_gap + p.dot(g, g) / (2 * p.sigma) <= tol:
                    break
            if j == inner:
                log(z, t, y, k, steps, backs, reason="inner_limit")
                return z, t, y

            # 联合法必须用实际乘子定方向，不能用检查误差时的投影代替。
            if not reduced:
                g = p.grad(z, base + q)
            dz = -g / p.diag
            gt = 0. if reduced else alpha - q.sum()
            dt = -gt / max(1., rho * y.size)
            if cache:
                d1, d2, r1, r2 = p.poly(z, dz)
                slope = r1 + (base + q) @ d1 + gt * dt
            else:
                slope = p.dot(g, dz) + gt * dt

            step = 1.
            for _ in range(30):
                if cache:
                    new_loss = loss + step * (d1 + step * d2)
                    new_reg = reg + step * (r1 + step * r2)
                else:
                    trial = z + step * dz
                    new_loss, new_reg = p.loss(trial), p.reg(trial)
                new_v = y + rho * new_loss
                if reduced:
                    new_q, new_tau = _projection(new_v, alpha)
                    new_t = new_tau / rho
                else:
                    new_t = t + step * dt
                    new_q = np.maximum(new_v - rho * new_t, 0.)
                change = (new_reg - reg + base @ (new_loss - loss)
                          + alpha * (new_t - t)
                          + (new_q - q) @ (new_q + q) / (2 * rho))
                if np.isfinite(change) and change <= 1e-4 * step * slope:
                    z = z + step * dz if cache else trial
                    loss, reg, t = new_loss, new_reg, new_t
                    steps += 1
                    break
                step *= 0.5
                backs += 1
            else:
                log(z, t, y, k, steps, backs, reason="line_search")
                return z, t, y

        y = q
        if log(z, t, y, k, steps, backs):
            break
    return z, t, y
