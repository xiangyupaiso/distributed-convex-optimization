"""2g 章单独复跑。依次比较联合、仅缓存、消元、消元与缓存和指数加权。
示例　mpiexec -bind-to core -n 4 python 2g.py replay/2g-p4.jsonl --datasets ml-1m --repeat 3 --budget 180
"""
from run import main


if __name__ == "__main__":
    main("B0 B0cache B1 B2 B3".split())
