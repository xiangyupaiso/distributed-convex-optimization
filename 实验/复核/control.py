"""小规模配对消融。在实验目录运行 mpiexec -bind-to core -n 4 python 复核/control.py。"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from problem import Problem, comm
from phr import _projection
from ridge import Ridge
from run import Log


class TwoLevel(Ridge):
    def prepare(self, corrected):
        self.corrected = corrected
        if corrected:
            p = self.p
            self.Z = (self.deg/self.E)[:,None]*self.G
            self.H = np.linalg.inv(p.m*p.la*np.eye(p.d) + p.lb*self.G.T @ self.Z)

    def precondition(self, r):
        v = r/self.E
        if self.corrected:
            v += self.Z @ (self.H @ (self.Z.T @ r))
        return v

    def pcg(self, b, log=None, limit=500):
        p, xp = self.p, self.xp
        a, r = self.point(b)
        v = self.precondition(r)
        rr = float(r @ v)
        for j in range(limit+1):
            if log is not None:
                if self.paired(a,b,r,j+1,log):
                    return
                if self.restart:
                    a, r = self.point(b)
                    v = self.precondition(r)
                    rr = float(r @ v)
            else:
                bound = float(r @ r)/(2*p.N**2*p.sigma)
                if bound <= 1e-9 or j == limit or (j % 10 == 0 and p.expired()):
                    return xp.concatenate([a.ravel(), b]), j, bound
            da = -self.local(self.cross(v))
            Sv = self.E*v+self.transpose(da)
            curvature = float(v @ Sv)
            if not (0 < curvature < np.inf and 0 < rr < np.inf):
                raise ArithmeticError("PCG lost positive curvature")
            step = rr/curvature
            a, b, r = a+step*da, b+step*v, r-step*Sv
            h = self.precondition(r)
            new = float(r @ h)
            v, rr = h+(new/rr)*v, new


def solve(p, method, log, rho=1., outer=200, inner=500, reuse=False):
    """B0 联合更新，B1 消元，B2 消元加缓存，B0cache 只加缓存。"""
    gated, carry = method.endswith("gate"), method.endswith("carry")
    method = method.removesuffix("gate").removesuffix("carry")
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
        step = 1.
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
            # 只改变尝试验停的时机，最终仍通过原始内层证书。
            if gated:
                g = p.grad(z, base + q)
            if t_gap <= tol and (not gated or j == inner or p.dot(g,g)/(2*p.sigma) <= 4*tol):
                test = p.grad(z, base + qbar)
                if t_gap + p.dot(test, test) / (2 * p.sigma) <= tol:
                    break
                if reduced:
                    g = test
            if j == inner:
                log(z, t, y, k, steps, backs, reason="inner_limit")
                return z, t, y

            # 联合法必须用实际乘子定方向，不能用检查误差时的投影代替。
            if not (reduced or gated):
                g = p.grad(z, base + q)
            dz = -g / p.diag
            gt = 0. if reduced else alpha - q.sum()
            dt = -gt / max(1., rho * y.size)
            if cache:
                d1, d2, r1, r2 = p.poly(z, dz)
                slope = r1 + (base + q) @ d1 + gt * dt
            else:
                slope = p.dot(g, dz) + gt * dt

            step = min(1., 2*step) if carry else 1.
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
                    if reuse:
                        p.accept(z, step)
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


def test(name, names, out):
    with np.load("data/"+name+".npz") as data:
        p = Problem(data,"cpu")
    for rep in range(1,4):
        for method in names:
            meta = dict(dataset=name,device="cpu",rep=rep,budget=60.,rho=10.,eta=8/np.sqrt(200))
            log = Log(p,method,meta,1e-5,out)
            p.start(60.)
            if method.startswith("A"):
                log(p.zero,None,None,0,0,0)
                solver=TwoLevel(p)
                solver.weights(np.ones_like(p.share))
                solver.prepare(method=="A3A2")
                p.prep=p.elapsed()
                solver.pcg(p.zero[p.l:],log,999)
            else:
                log(p.zero,p.loss(p.zero).max(),.5*p.share,0,0,0)
                p.diagonal()
                p.prep=p.elapsed()
                solve(p,method,log,rho=10.)
        names=names[1:]+names[:1]


if __name__=="__main__":
    out = open("control.jsonl","x",encoding="utf-8") if comm.rank==0 else None
    for name in ("ml-1m-reg1","ml-1m","ml-1m-reg100"):
        test(name,["A3","A3A2"],out)
    for name in ("ml-100k","ml-1m"):
        test(name,["B0","B0gate","B0cachegate","B1","B1carry","B2","B2carry"],out)
    if out:
        out.close()
