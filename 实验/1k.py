"""1k 章单独复跑。依次比较普通交替、平移、联合校正和 Schur-PCG。
示例　mpiexec -bind-to core -n 4 python 1k.py replay/1k-p4.jsonl --datasets ml-1m --repeat 3 --budget 180
"""
from run import main


if __name__ == "__main__":
    main("A0 A1 A2 A3".split())
