"""1k 交替法与 Schur-PCG。2g 的 B3 只复用加权子程序。"""
import numpy as np
from scipy.sparse import csr_matrix


class Ridge:
    def __init__(self, p):
        self.p = p
        self.xp = xp = p.xp
        n, d, G = p.n, p.d, p.G
        # C 是用户特征列与电影指示列的交叉乘积。
        cols = np.repeat(p.i, np.diff(p.cpu.indptr))
        C = csr_matrix((p.cpu.data, (p.cpu.indices, cols)), shape=(p.l, n))
        self.C = p.sparse(C)
        self.Ct = p.sparse(C.T.tocsr()) if xp is not np else C.T
        S = csr_matrix((np.ones(len(p.i)), (p.u, p.i)), shape=(len(p.group), n))
        outer = G[:, :, None]*G[:, None, :]
        self.gram = (S @ outer.reshape(n,-1)).reshape(-1,d,d)
        self.ha = (p.Ut @ p.y).reshape(-1,d)
        self.yy = p.reduce(float(p.y @ p.y))
        self.G = xp.asarray(G)
        p.work += 3
        p.mv += 1

    def weights(self, omega):
        p, xp = self.p, self.xp
        wu = omega[p.group]
        self.w = xp.asarray(wu[:,None])
        D = self.gram*wu[:,None,None] + p.la*np.eye(p.d)
        # d ≤ 21，将小矩阵的解算子预先算好，CPU/GPU 均使用同一批双精度块。
        self.inv = xp.asarray(np.linalg.inv(D))
        wi = xp.asarray(wu[p.u])
        self.deg = p.reduce(xp.bincount(p.idx, weights=wi, minlength=p.n))
        self.E = self.deg + p.lb
        self.Y = p.reduce(xp.bincount(p.idx, weights=wi*p.y, minlength=p.n))
        p.work += 2

    def local(self, rhs):
        self.p.solves += self.p.m
        return (self.inv @ (self.w*rhs)[:,:,None])[:,:,0]

    def cross(self, b):
        self.p.work += 1
        self.p.mv += 1
        return (self.C @ b).reshape(-1, self.p.d)

    def transpose(self, a):
        self.p.work += 1
        self.p.mv += 1
        return self.p.reduce(self.Ct @ (self.w*a).ravel())

    def point(self, b):
        a = self.local(self.ha-self.cross(b))
        r = self.Y-self.transpose(a)-self.E*b
        return a, r

    def paired(self, a, b, r, k, log):
        # 正规方程给出当前配对点的目标和残差。达标前重扫原始数据。
        p = self.p
        ay = p.reduce(float(a.ravel() @ self.ha.ravel()))
        U = (self.yy-ay-float(b @ (self.Y+r)))/(2*p.N)
        bound = float(r @ r)/(2*p.N**2*p.sigma)
        gap = bound/max(1.,abs(U))
        z = self.xp.concatenate([a.ravel(), b])
        self.restart = False
        info = dict(objective=U, lower=U-bound, gap=gap, stationarity=np.sqrt(gap))
        if gap <= log.tol or k == 1000:
            info = p.check(z)
            self.restart = info["gap"] > log.tol
        return log.record(info, k, k, 0)

    def alternate(self, method, log):
        p, xp = self.p, self.xp
        b = xp.zeros(p.n)
        if method != "A0":
            scale = self.deg/self.E if method == "A2" else xp.ones_like(b)
            M = p.m*p.la*xp.eye(p.d)+p.lb*self.G.T @ (scale[:,None]*self.G)
            correction = xp.linalg.inv(M)
        p.prep = p.elapsed()
        for k in range(1,1001):
            a, r = self.point(b)
            if self.paired(a, b, r, k, log):
                return
            delta = r/self.E
            b = b+delta
            if method != "A0":
                c = correction @ (self.G.T @ (-self.deg*delta))
                # 下一轮会完全重算 a，因此只需保存校正后的 b。
                b = b-scale*(self.G @ c)

    def pcg(self, b, log=None, limit=500):
        p, xp = self.p, self.xp
        a, r = self.point(b)
        v = r/self.E
        rr = float(r @ v)
        for j in range(limit+1):
            if log is not None:
                if self.paired(a,b,r,j+1,log):
                    return
                if self.restart:
                    a, r = self.point(b)
                    v = r/self.E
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
            h = r/self.E
            new = float(r @ h)
            v, rr = h+(new/rr)*v, new


def solve(p, method, log, eta):
    if method == "B3" and p.by_item:
        raise ValueError("B3 currently requires groups fixed per user")
    s = Ridge(p)
    if method != "B3":
        s.weights(np.ones_like(p.share))
        if method == "A3":
            p.prep = p.elapsed()
            s.pcg(p.zero[p.l:], log, 999)
        else:
            s.alternate(method, log)
        return
    q = .5*p.share
    avg, qavg = p.zero.copy(), q.copy()
    b = p.zero[p.l:]
    steps = 0
    p.prep = p.elapsed()
    for k in range(1,201):
        s.weights(.5+q/p.share)
        z, j, bound = s.pcg(b)
        b = z[p.l:]
        steps += j
        loss = p.loss(z)
        avg, qavg = avg+(z-avg)/k, qavg+(q-qavg)/k
        last = p.check(z, loss.max(), q)
        info = p.check(avg, p.loss(avg).max(), qavg)
        # 末点的原始加权梯度已经由 check 重算，复核递推量。
        true_bound = last["stationarity"]**2*max(1.,abs(last["objective"]))
        bound = max(bound, true_bound)
        info.update(last_gap=last["gap"], last_obj=last["objective"], inner_bound=bound)
        if log.record(info, k, steps, 0, "inner_limit" if bound>1e-9 else ""):
            return
        logits = np.log(q)+eta*loss
        w = np.exp(logits-logits.max())
        q = .5*w/w.sum()
