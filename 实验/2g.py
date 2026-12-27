"""2G 电影评分。比较联合更新、消去上界和消元并缓存。
示例　mpiexec -bind-to core -n 4 python -m mpi4py 2g.py rerun/2g-p4.jsonl --datasets ml-1m --repeat 3 --budget 180
"""
from run import main


if __name__ == "__main__":
    main(["B0", "B1", "B2"])
