"""用户分片、稀疏算子、通信及优化证书。"""
from time import perf_counter
import numpy as np
from mpi4py import MPI
from scipy.sparse import csr_matrix

from phr import project

comm = MPI.COMM_WORLD


class Problem:
    def __init__(self, data, device):
        u, i, G, group = (data[k] for k in ("u", "i", "G", "group"))
        self.N, self.m = len(u), len(group)
        self.n, self.d = G.shape
        # 只在完整用户的边界切分。每个进程持有一份电影变量。
        cuts = np.r_[0, u[np.arange(1, comm.size)*len(u)//comm.size], self.m]
        lo, hi = cuts[comm.rank:comm.rank+2]
        if min(np.diff(cuts)) <= 0:
            raise ValueError("Empty partition")
        j, k = np.searchsorted(u, [lo, hi])
        self.u, self.i = u[j:k] - lo, i[j:k]
        self.group, self.G = group[lo:hi], G
        self.l = len(self.group)*self.d
        self.la, self.lb = (float(data.get(key, 10.)) for key in ("la", "lb"))
        self.sigma = min(self.la, self.lb)/self.N
        self.by_item = "item_group" in data
        groups = data["item_group"][i] if self.by_item else group[u]
        self.count = np.bincount(groups)
        if np.any(self.count == 0):
            raise ValueError("Empty group")
        self.share = self.count/self.N
        self.y = data["y"][j:k]
        self.h = groups[j:k]
        self.idx = self.i
        self.xp, self.sparse, self.host = np, csr_matrix, np.asarray
        if device == "gpu":
            if comm.size != 1:
                raise ValueError("Single GPU only")
            import cupy as cp
            from cupyx.scipy.sparse import csr_matrix as gpu_csr
            self.xp, self.sparse, self.host = cp, gpu_csr, cp.asnumpy
            self.idx, self.y, self.h = map(cp.asarray, (self.idx, self.y, self.h))
        self.zero = self.xp.zeros(self.l + self.n)
        self.star = None
        if "astar" in data:
            self.star = self.xp.asarray(np.r_[data["astar"][lo:hi].ravel(), data["bstar"]])
        self.source = None

    def start(self, budget):
        self.calls = self.volume = self.work = self.solves = self.mv = 0
        self.wait = self.prep = 0.
        self.budget = budget
        self.sync()
        comm.Barrier()
        self.t0 = perf_counter()
        # 每次从同一内存分片重建。U 的每行仅指向一个用户的特征。
        rows = csr_matrix(self.G)[self.i]
        idx = rows.indices + np.repeat(self.u*self.d, np.diff(rows.indptr))
        self.cpu = csr_matrix((rows.data, idx, rows.indptr), shape=(len(self.i), self.l))
        self.U = self.sparse(self.cpu)
        self.Ut = self.U.T
        self.work += 1
        self.source = None

    def sync(self):
        if self.xp is not np:
            self.xp.cuda.get_current_stream().synchronize()

    def reduce(self, value, op=MPI.SUM):
        if comm.size == 1:
            return value
        x = np.ascontiguousarray(value, dtype=float)
        out = np.empty_like(x)
        t = perf_counter()
        comm.Allreduce(x, out, op=op)
        self.wait += perf_counter()-t
        self.calls += 1
        self.volume += x.nbytes
        return out if np.ndim(value) else float(out[0])

    def elapsed(self):
        self.sync()
        return self.reduce(perf_counter()-self.t0, MPI.MAX)

    def expired(self):
        return self.elapsed() >= self.budget

    def diagonal(self):
        a = self.cpu.power(2).sum(axis=0).A1 + self.la
        b = self.reduce(np.bincount(self.i, minlength=self.n)) + self.lb
        self.diag = self.xp.asarray(np.r_[a, b]/self.N)
        self.work += 1

    def apply(self, z):
        self.work += 1
        self.mv += 1
        return self.U @ z[:self.l] + z[self.l:][self.idx]

    def residual(self, z):
        # 迭代点一律用新数组赋值，方向改变时不复用旧点的残差。
        if z is not self.source:
            self.r = self.apply(z)-self.y
            self.source = z
        return self.r

    def groups(self, values):
        return self.host(self.xp.bincount(self.h, weights=values, minlength=len(self.count)))

    def loss(self, z):
        r = self.residual(z)
        return self.reduce(self.groups(r*r))/(2*self.count)

    def grad(self, z, w):
        self.mv += 1
        self.work += 1
        r = self.residual(z) * self.xp.asarray(w/self.count)[self.h]
        a = self.Ut @ r + self.la/self.N*z[:self.l]
        b = self.reduce(self.xp.bincount(self.idx, weights=r, minlength=self.n))
        return self.xp.concatenate([a, b+self.lb/self.N*z[self.l:]])

    def dot(self, x, v):
        return self.reduce(float(x[:self.l] @ v[:self.l])) + float(x[self.l:] @ v[self.l:])

    def penalty(self, x, v):
        a = self.la*float(x[:self.l] @ v[:self.l])
        if comm.rank == 0:
            a += self.lb*float(x[self.l:] @ v[self.l:])
        return a/self.N

    def reg(self, z):
        return self.reduce(self.penalty(z, z))/2

    def poly(self, z, v):
        r, e = self.residual(z), self.apply(v)
        s = self.reduce(np.r_[self.groups(r*e), self.groups(e*e),
                              self.penalty(z, v), self.penalty(v, v)])
        a, b = np.split(s[:-2], 2)
        return a/self.count, b/(2*self.count), s[-2], s[-1]/2

    def check(self, z, t=None, y=None):
        loss, reg = self.loss(z), self.reg(z)
        w = self.share if y is None else .5*self.share + y
        g = self.grad(z, w)
        norm2 = self.dot(g, g)
        gap = norm2/(2*self.sigma)
        U = reg+self.share@loss
        info = {}
        if y is not None:
            mx = loss.max()
            U += .5*(mx-self.share@loss)
            q = project(y)
            if not np.array_equal(q, y):
                gg = self.grad(z, .5*self.share+q)
                gap = self.dot(gg, gg)/(2*self.sigma)
            gap += .5*mx-q@loss
            info = dict(t=t, primal=max(0., mx-t), mass=abs(y.sum()-.5),
                        negative=max(0., -y.min()), comp=max(abs(y*(loss-t))),
                        worst=int(loss.argmax()), worst_N=int(self.count[loss.argmax()]),
                        ell=loss.tolist(), dual=y.tolist(), raw=U+.5*(t-mx))
        if self.star is not None:
            d = z-self.star
            info["error"] = np.sqrt(self.dot(d,d))
        if not np.isfinite([U, gap, norm2, *loss]).all() or (y is not None and not np.isfinite([t, *y]).all()):
            raise ArithmeticError("non-finite objective or KKT inputs")
        denom = max(1., abs(U))
        return dict(objective=U, lower=U-gap, gap=max(0.,gap)/denom,
                    stationarity=np.sqrt(norm2/(2*self.sigma*denom)), **info)
