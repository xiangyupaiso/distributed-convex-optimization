"""每个 JSONL 文件仅包含指定运行，输出路径须为新文件。"""
import argparse
import json
from pathlib import Path
import numpy as np

from problem import Problem, comm
import phr
import ridge


class Log:
    def __init__(self, p, method, meta, tol, out):
        self.p, self.tol, self.out = p, tol, out
        self.meta = dict(meta, method=method, p=comm.size, tol=tol, la=p.la, lb=p.lb)
        self.limit = 1000 if method.startswith("A") else 200
        self.rows = []

    def record(self, info, k, steps, backs, reason=""):
        p = self.p
        score = max(info["gap"], info["stationarity"]**2,
                    *(info.get(s,0.) for s in ("primal","mass","comp","negative")))
        elapsed = p.elapsed()
        status = reason or "running"
        if not np.isfinite([score, info["objective"], info["lower"], info["gap"], info["stationarity"]]).all():
            raise ArithmeticError("non-finite residual")
        if elapsed >= p.budget:
            status = "timeout"
        elif score <= self.tol:
            status = "solved"
        elif not reason and k >= self.limit:
            status = "outer_limit"
        if comm.rank == 0:
            self.rows.append(dict(self.meta, iteration=k, inner=steps, backtracks=backs,
                                  seconds=elapsed, work=p.work, calls=p.calls, bytes=p.volume,
                                  wait=p.wait, prep=p.prep, mv=p.mv, solves=p.solves,
                                  status=status, score=score, **info))
            if status != "running" and self.out:
                for row in self.rows:
                    print(json.dumps(row, allow_nan=False), file=self.out)
                self.out.flush()
                print(self.meta["dataset"],self.meta["method"],self.meta["rep"],status,
                      k,steps,backs,f"{score:.3g}",f"{elapsed:.4f}s",flush=True)
        return status != "running"

    def __call__(self, z, t, y, k, steps, backs, reason=""):
        return self.record(self.p.check(z,t,y), k, steps, backs, reason)


def execute(p, method, args, dataset, rep, out):
    meta = dict(dataset=dataset, device=args.device, rep=rep, budget=args.budget,
                rho=args.rho, eta=args.eta)
    log = Log(p, method, meta, args.tol, out)
    p.start(args.budget)
    if method.startswith("A"):
        stop = log(p.zero,None,None,0,0,0)
    else:
        stop = log(p.zero,p.loss(p.zero).max(),.5*p.share,0,0,0)
    if stop:
        return
    if method.startswith("A") or method == "B3":
        ridge.solve(p,method,log,args.eta)
    else:
        p.diagonal()
        p.prep = p.elapsed()
        phr.solve(p,method,log,args.rho)


def main(methods=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("output")
    parser.add_argument("--datasets", nargs="+", required=True)
    if methods is None:
        parser.add_argument("--methods", nargs="+", required=True,
                            choices="A0 A1 A2 A3 B0 B0cache B1 B2 B3".split())
    else:
        parser.set_defaults(methods=methods)
    parser.add_argument("--device", choices=("cpu","gpu"), default="cpu")
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--rho", type=float, default=10.)
    parser.add_argument("--eta", type=float, default=8/np.sqrt(200))
    parser.add_argument("--budget", type=float, default=60.)
    parser.add_argument("--repeat", type=int, default=1)
    args = parser.parse_args()
    if comm.rank == 0:
        Path(args.output).parent.mkdir(exist_ok=True,parents=True)
        out = open(args.output, "x", encoding="utf-8")
    else:
        out = None
    for name in args.datasets:
        with np.load(f"data/{name}.npz") as arrays:
            p = Problem(arrays, args.device)
        methods = [s for s in args.methods if name.startswith(("ml-",s[0].lower()+"-"))]
        if not methods:
            raise ValueError("No matching method")
        for rep in range(1,args.repeat+1):
            for method in methods:
                execute(p,method,args,name,rep,out)
            methods = methods[1:]+methods[:1]
        del p
    if out:
        out.close()


if __name__ == "__main__":
    main()
