"""单卡实验。先预热小算例，再轮换各方法的运行顺序。"""
from argparse import Namespace
from pathlib import Path
import sys
import numpy as np
from run import Problem, execute


def batch(name, methods, budget, reps, path=None):
    args = Namespace(device="gpu", tol=1e-5, budget=budget, rho=10., eta=8/np.sqrt(200))
    with np.load(f"data/{name}.npz") as data:
        p = Problem(data,"gpu")
    if path is None:
        for method in methods:
            execute(p,method,args,name,0,None)
        return
    with path.open("x",encoding="utf-8") as out:
        for rep in range(1,reps+1):
            for method in methods:
                execute(p,method,args,name,rep,out)
            methods = methods[1:]+methods[:1]


if __name__ == "__main__":
    import cupy as cp
    print("GPU",cp.cuda.runtime.getDeviceProperties(0)["name"],"CuPy",cp.__version__,
          "CUDA",cp.cuda.runtime.runtimeGetVersion(),flush=True)
    targets = sys.argv[1:] or ["ml-1m", "ml-32m"]
    assert all(x in ("ml-1m","ml-32m") for x in targets)
    batch("a-pos-64-0.1",["A2","A3"],60,1)
    batch("b-64-4",["B0","B1","B2","B3"],60,1)
    print("Warmup complete", flush=True)
    for name in targets:
        methods = ["A0","A1","A2","A3","B0","B0cache","B1","B2"]
        small = name == "ml-1m"
        if small:
            methods.append("B3")
        batch(name, methods, 180 if small else 900, 3 if small else 1,
              Path("results") / f"{name}-gpu.jsonl")
        print("CuPy pool reserved bytes after",name,cp.get_default_memory_pool().total_bytes(),flush=True)
        cp.get_default_memory_pool().free_all_blocks()
