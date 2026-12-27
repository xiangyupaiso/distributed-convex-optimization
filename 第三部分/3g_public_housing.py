"""3g 表 3.1。加州房价按经纬度划分为 16 区，比较转移半径 0.10 和 0.25。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from robust_general import DistributedRobustProblem, comm, run_robust_decomposition


def load_california_housing(csv_path):
    path = Path(csv_path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        header = [h.strip().strip('"').strip("'") for h in next(reader)]
        rows = [[float(v) for v in r] for r in reader if r]

    arr = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values in California Housing CSV")

    low_h = [h.lower() for h in header]
    lon_idx = next(i for i, h in enumerate(low_h) if "lon" in h)
    lat_idx = next(i for i, h in enumerate(low_h) if "lat" in h)
    # 目标列为最后一列 median_house_value / MedHouseVal
    target_idx = len(header) - 1
    feat_idx = [i for i in range(len(header)) if i != target_idx]

    lon_raw = arr[:, lon_idx]
    lat_raw = arr[:, lat_idx]
    X_raw = arr[:, feat_idx]
    y_raw = arr[:, target_idx]

    # 条件分位数地理分块：4 个经度分位带 x 带内 4 个纬度分位区 = 16 个非空地理环境
    lon_edges = np.quantile(lon_raw, [0.25, 0.50, 0.75])
    lon_band = np.searchsorted(lon_edges, lon_raw, side="right")
    group = np.empty(len(arr), dtype=np.int32)
    lat_edges_by_band = []
    for b in range(4):
        mask = lon_band == b
        lat_q = np.quantile(lat_raw[mask], [0.25, 0.50, 0.75])
        lat_sub = np.searchsorted(lat_q, lat_raw[mask], side="right")
        group[mask] = b * 4 + lat_sub
        lat_edges_by_band.append([float(v) for v in lat_q])

    counts = np.bincount(group, minlength=16)
    # T10 严格校验：16 组均非空，总和严格等于 N
    assert len(counts) == 16 and np.all(counts > 0) and int(np.sum(counts)) == len(arr), f"T10 failed: {counts}"

    # 标准化全部 8 个连续特征，并拼接同受 lambda 正则的常数列 1（p = 9，严格保持 sigma = lambda / N）
    xm = X_raw.mean(axis=0)
    xs = X_raw.std(axis=0)
    xs[xs == 0.0] = 1.0
    X_std = (X_raw - xm) / xs
    X = np.column_stack([np.ones(len(arr), dtype=np.float64), X_std])

    ym, ys = float(y_raw.mean()), float(y_raw.std())
    y = (y_raw - ym) / ys

    meta = dict(
        dataset="CaliforniaHousing",
        sha256=sha256,
        N=int(X.shape[0]),
        p=int(X.shape[1]),
        m_groups=16,
        lon_edges=[float(v) for v in lon_edges],
        lat_edges_by_band=lat_edges_by_band,
        group_counts=counts.tolist(),
    )
    return X, y, group, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/california_housing.csv")
    parser.add_argument("--output", type=Path, default=Path(f"rerun/systematic/3g_housing_p{comm.size}.jsonl"))
    args = parser.parse_args()
    if comm.size not in (1, 2, 4):
        parser.error("房价实验使用 1、2 或 4 个进程")
    if comm.bcast(args.output.exists() if comm.rank == 0 else None, root=0):
        parser.error(f"输出已存在，请指定新文件：{args.output}")

    pack = load_california_housing(args.csv) if comm.rank == 0 else None
    X, y, group, meta = comm.bcast(pack, root=0)
    if comm.rank == 0:
        print(json.dumps(meta), flush=True)

    prob = DistributedRobustProblem(X, y, group, lam=10.0)
    run_robust_decomposition(prob, "C2", delta=0.10, tol=1e-3, max_outer=5)  # warmup

    out_fp = None
    if comm.rank == 0:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out_fp = args.output.open("x", encoding="utf-8")

    for d_val in (0.10, 0.25):
        # 保留原批次中两种方法的相对顺序。
        for rep in range(1, 5):
            methods = ("C0", "C2") if rep in (1, 4) else ("C2", "C0")
            for m_name in methods:
                _, end_r, _ = run_robust_decomposition(
                    prob, m_name, delta=d_val, tol=1e-5, max_outer=80, budget=60.0, max_vertices=50000
                )
                rec = dict(
                    experiment="3g_public_housing",
                    dataset="CaliforniaHousing",
                    N=meta["N"],
                    dim_p=meta["p"],
                    sha256=meta["sha256"],
                    rep=rep,
                    **end_r,
                )
                if comm.rank == 0:
                    print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
        if comm.rank == 0:
            print(f"[3g-housing] p={comm.size} delta={d_val} done", flush=True)

    if out_fp:
        out_fp.close()


if __name__ == "__main__":
    main()
