"""1K 电影评分。比较普通交替与联合校正。PCG 的单项对照见 README。
示例　mpiexec -bind-to core -n 4 python -m mpi4py 1k.py rerun/1k-p4.jsonl --datasets ml-1m --repeat 3 --budget 180
"""
from run import main


if __name__ == "__main__":
    main(["A0", "A2"])
