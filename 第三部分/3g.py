"""3g 鲁棒拟合。运行示例见 README。与 1k 共享分片、MPI 计数器和加权回归。"""
import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '实验'))
from problem import Problem, comm
from ridge import Ridge


def worst(p, delta, loss):
    """从损失最低的组依次转给损失最高的组。"""
    w = p.copy()
    order = np.argsort(loss, kind='stable')
    target = order[-1]
    left = min(delta, 1-w[target])
    for j in order[:-1]:
        move = min(left, w[j])
        w[j] -= move
        w[target] += move
        left -= move
        if left <= 0:
            break
    return w


def vertices(p, delta):
    """C0。指定接收组，枚举被清空的组，至多再有一个部分供给组。"""
    n = len(p)
    if delta == 0:
        return p[None, :]
    bits = np.arange(2**n)[:, None] >> np.arange(n) & 1
    moved = bits @ p
    candidates = []
    for j in range(n):
        if 1-p[j] <= delta:
            candidates.append(np.eye(n)[j:j+1])
            continue
        mask = (bits[:, j] == 0) & (moved < delta)
        rows, cols = np.where(((bits[mask] == 0) & (delta-moved[mask, None] <= p+1e-14))
                              & (np.arange(n) != j))
        w = (1-bits[mask][rows])*p
        w[:, j] += delta
        w[np.arange(len(rows)), cols] -= delta-moved[mask][rows]
        candidates.append(w)
    w = np.maximum(np.vstack(candidates), 0)
    # 仅以舍入值识别重复项，保留原始精度的向量。
    return w[np.unique(w.round(13), axis=0, return_index=True)[1]]


def lp(c, A, b, eq):
    res = linprog(c, A_ub=A, b_ub=b, A_eq=eq[None, :], b_eq=[1.],
                  bounds=[(0, None)]*(len(c)-1)+[(None, None)], method='highs',
                  options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    if not res.success:
        raise RuntimeError(res.message)
    return res


def master(p, delta, L, R, W):
    """L、R 为历次组损失和正则项。返回下一次回归的组权重。"""
    n, k = len(p), len(R)
    if W is None:  # C2 变量依次是 w, d, h
        I = np.eye(n)
        A = np.block([[I, -I, np.zeros((n,1))], [-I, -I, np.zeros((n,1))],
                      [np.zeros((1,n)), np.ones((1,n)), np.zeros((1,1))],
                      [-L, np.zeros((k,n)), np.ones((k,1))]])
        res = lp(np.r_[np.zeros(2*n), -1], A, np.r_[p, -p, 2*delta, R],
                 np.r_[np.ones(n), np.zeros(n+1)])
        return res.x[:n], W, 1, -res.fun, -res.ineqlin.marginals[-k:]
    for count in range(1, 2001):
        # C0/C1 变量是历史模型的混合比例 beta 和公共上限 T。
        A = np.column_stack((W @ L.T + R, -np.ones(len(W))))
        res = lp(np.r_[np.zeros(k), 1], A, np.zeros(len(W)), np.r_[np.ones(k), 0])
        beta = res.x[:-1]
        w = worst(p, delta, beta @ L)
        if w @ (beta @ L) + beta @ R <= res.fun + 1e-8:
            return (-res.ineqlin.marginals) @ W, W, count, res.fun, beta
        if np.min(np.max(abs(W-w), axis=1)) < 1e-11:
            raise RuntimeError('重复情景仍有违反')
        W = np.vstack((W, w))
    raise RuntimeError('情景生成达到上限')


def feasible(q, p, delta):
    if q.min() < -1e-7 or abs(q.sum()-1) > 1e-7 or abs(q-p).sum() > 2*delta+1e-7:
        raise ValueError('LP 返回异常份额')
    q = q.clip(min=0)
    q /= q.sum()
    dist = abs(q-p).sum()/2
    return p+(q-p)*(delta/dist) if dist > delta else q


def solve(prob, method, delta, meta, fp):
    """每轮先算可独立检查的上下界，再解小 LP。日志在计时结束后一次写出。"""
    P = prob
    p = P.share
    P.start(60.)
    L, R, records = [], [], []
    upper, lower = np.inf, -np.inf
    w, b = p.copy(), P.zero[P.l:]
    s = Ridge(P)
    # 将同一零模型纳入初始上界和 LP，首个加权子问题取名义份额。
    loss = P.loss(P.zero)
    best_z, best_t = P.zero, float(worst(p, delta, loss) @ loss)
    upper = best_t
    lower = 0.  # 目标各项均非负
    L.append(loss)
    R.append(0.)
    start = perf_counter()
    W = None
    if comm.rank == 0:
        W = vertices(p, delta) if method == 'C0' else (p[None, :] if method == 'C1' else None)
    pcg_s = 0.
    lp_s = perf_counter()-start
    lps = steps = 0
    model_bound = beta = None
    history = [P.zero]
    for k in range(1, 81):
        start = perf_counter()
        s.weights(w/p)
        z, it, _ = s.pcg(P.zero[P.l:] if method == 'C2cold' else b)
        b = z[P.l:]
        steps += it
        pcg_s += perf_counter()-start
        # 回到实际观测，不用 PCG 递推误差代替完整误差。
        loss, reg = P.loss(z), P.reg(z)
        grad = P.grad(z, w)
        residual = P.dot(grad, grad)/(2*P.sigma)
        t = float(worst(p, delta, loss) @ loss)
        if reg+t < upper:
            upper, best_z, best_t = reg+t, z, t
        lower = max(lower, reg+w@loss-residual)
        # 主问题给出的混合系数也是可行解的构造方法。仅在有望达标时合并并逐条重验。
        mixed = False
        if method != 'C2single' and beta is not None and model_bound-lower <= 1e-5:
            beta = np.maximum(beta,0)
            beta /= beta.sum()
            combo = sum(beta[j]*history[j] for j in np.flatnonzero(beta))
            loss_c = P.loss(combo)
            t_c = float(worst(p,delta,loss_c) @ loss_c)
            obj_c = P.reg(combo)+t_c
            if obj_c < upper:
                upper, best_z, best_t, mixed = obj_c, combo, t_c, True
        gap = (upper-lower)/max(1., abs(upper))
        if gap < -1e-10 or not np.isfinite([reg, t, gap, residual]).all():
            raise ArithmeticError('上下界不一致')
        elapsed = P.elapsed()
        status = ('timeout' if elapsed > 60 else 'solved' if gap <= 1e-5 else
                  'inner_limit' if it >= 500 and residual > 1e-9 else
                  'outer_limit' if k == 80 else 'running')
        records.append(dict(**meta, method=method, delta=delta, iteration=k, status=status,
                            seconds=elapsed, score=max(0.,gap), upper=upper, lower=lower,
                            mv=P.mv, calls=P.calls, bytes=P.volume, scenarios=0 if W is None else len(W),
                            lp=lps, pcg=steps, lp_s_rank0=lp_s, pcg_s_rank0=pcg_s, weight=w.tolist(), share=p.tolist(),
                            loss=loss.tolist(), reg=reg, inner_bound=residual, master=model_bound,
                            mixed=mixed, beta=beta.tolist() if mixed else [], t=best_t, N=int(P.N), tol=1e-5, budget=60))
        if status != 'running':
            break
        L.append(loss)
        history.append(z)
        R.append(reg)
        start = perf_counter()
        # 协调进程统一选点，避免退化 LP 在不同进程上返回不同最优解。
        state = np.empty(len(p)+len(L)+1)
        if comm.rank == 0:
            q, W, count, value, coeff = master(p,delta,np.array(L),np.array(R),W)
            if method == 'C0' and count != 1:
                raise ArithmeticError('枚举未覆盖所有情景')
            state[:] = np.r_[feasible(q,p,delta),coeff,value]
            lps += count
            lp_s += perf_counter()-start
        if comm.size > 1:
            comm.Bcast(state,root=0)
            P.calls += 1
            P.volume += state.nbytes
        w, beta, model_bound = state[:len(p)], state[len(p):-1], state[-1]
    if fp:
        for row in records:
            print(json.dumps(row,allow_nan=False), file=fp)
        fp.flush()
    return best_z, records[-1]


FINE = [20,35,50,75,100,150,200,300,400,500,750]


def check():
    """随机损失含并列值。单步用线性规划交叉核对，再用已知最优值的回归算例验算。"""
    rng = np.random.default_rng(37)
    error, n = 0., 0
    for p in [np.array([.6,.3,.1]), np.ones(4)/4, rng.dirichlet(np.ones(7))]:
        for radius in (0., .09, .2, .5, 1.):
            W = vertices(p, radius)
            for k in (1, 3, 5):
                L = rng.random((k,len(p)))
                if k == 1:
                    L[0,0] = L[0,1]
                R = rng.random(k)
                direct = master(p, radius, L, R, None)[3]
                q, _, _, value, _ = master(p, radius, L, R, W)
                q = feasible(q,p,radius)
                error=max(error,abs(value-direct),abs(min(L@q+R)-direct))
                for row in L:
                    opt = master(p,radius,row[None,:],np.zeros(1),None)[3]
                    error = max(error, abs(worst(p,radius,row)@row-opt), abs(max(W@row)-opt))
                    n += 1
    assert error < 1e-7
    # 有意设置非零损失。每名用户、每部电影的残差均成对抵消，零模型是所有份额的最优解。
    data=dict(u=np.repeat(np.arange(8),2), i=np.tile([0,1],8), G=np.ones((2,1)),
              y=np.kron(np.arange(1.,5.),[1.,-1.,-1.,1.]), group=np.repeat(np.arange(4),2))
    prob=Problem(data,'cpu')
    test={}
    for method in ['C0','C2']:
        z, r = solve(prob, method, .1, {}, None)
        assert abs(r['upper']-4.5)<1e-10 and abs(r['lower']-4.5)<1e-10 and r['status']=='solved'
        test[method]=[r['lower'],r['upper']]
    if comm.rank==0:
        print(json.dumps(dict(separation_tests=n,master_tests=45,max_difference=error,analytic=test)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="MovieLens 1M 的分布式鲁棒回归")
    parser.add_argument('batch', nargs='?', choices=['check', 'main', 'extra'], default='main')
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    if args.batch == 'check':
        check()
        sys.exit()
    if comm.size not in (1, 2, 4) or (args.batch == 'extra' and comm.size != 4):
        parser.error('main 使用 1、2 或 4 个进程，extra 使用 4 个进程')
    filename = 'extra.jsonl' if args.batch == 'extra' else f'main-p{comm.size}.jsonl'
    output = args.output or Path('rerun') / filename
    if comm.bcast(output.exists() if comm.rank == 0 else None, root=0):
        parser.error(f'输出已存在，请指定新文件：{output}')

    with np.load(HERE.parent / '实验/data/ml-1m.npz') as f:
        data = dict(f)
    if args.batch == 'main':
        data['group'] = np.searchsorted(FINE, np.bincount(data['u']), side='right')
    P = Problem(data, 'cpu')
    groups = len(P.share)
    assert groups == (12 if args.batch == 'main' else 4)
    # 启动 LP 运行库，不使用评分数据或任何候选解。
    master(np.ones(2)/2, .1, np.array([[0., 1.]]), np.zeros(1), None)
    fp = None
    if comm.rank == 0:
        output.parent.mkdir(parents=True, exist_ok=True)
        fp = output.open('x', encoding='utf8')
    # 保留原批次中两种方法的相对顺序。
    for rep in range(1, 4):
        methods = ('C0', 'C2') if rep == 1 else ('C2', 'C0')
        for method in methods:
            meta = dict(dataset='ml-1m', p=comm.size, rep=rep, groups=groups)
            _, row = solve(P, method, .20, meta, fp)
            if fp:
                print(groups, .20, rep, method, row['status'], row['iteration'], row['scenarios'],
                      round(row['seconds'], 4), round(row['score'], 8), row['mixed'], flush=True)
    if fp:
        fp.close()
