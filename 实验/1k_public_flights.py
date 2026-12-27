"""表 1.1、图 1.1：比较航班到达延误去均值前后的普通交替与截距联合校正。"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, svds

from als_general import TwoBlockProblem, comm, run_solver


def load_nycflights13(csv_path):
    """清洗并按完整自然日切分 nycflights13，返回训练段双块数据与数据集统计元数据。"""
    rows = []
    with open(csv_path, "r", encoding="utf-8", newline="") as fp:
        reader = csv.DictReader(fp)
        for r in reader:
            arr = r.get("arr_delay", "NA")
            tail = r.get("tailnum", "NA")
            dist = r.get("distance", "NA")
            sdep = r.get("sched_dep_time", "NA")
            orig = r.get("origin", "NA")
            if arr in ("NA", "") or tail in ("NA", "") or dist in ("NA", "") or sdep in ("NA", ""):
                continue
            try:
                y_val = float(arr)
                dist_val = float(dist)
                yr, mo, dy = int(r["year"]), int(r["month"]), int(r["day"])
                sdep_int = int(float(sdep))
            except ValueError:
                continue
            if not (np.isfinite(y_val) and dist_val > 0):
                continue
            day_key = yr * 10000 + mo * 100 + dy
            hour = (sdep_int // 100) + (sdep_int % 100) / 60.0
            rows.append((day_key, sdep_int, orig, tail, hour, np.log(dist_val), y_val))

    # 按计划起飞自然日与计划时刻严格升序
    rows.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    total_valid = len(rows)
    cut_day = rows[int(total_valid * 0.8)][0]
    train = [x for x in rows if x[0] < cut_day]
    test_count = total_valid - len(train)

    # 构造局部块 (day_key, origin) 与全局列 tailnum
    block_keys = [f"{x[0]}_{x[2]}" for x in train]
    uniq_blocks, block_id = np.unique(block_keys, return_inverse=True)
    # 按 block_id 排序使同一局部块观测连续存放
    order = np.argsort(block_id, kind="stable")
    block_id = block_id[order].astype(np.int32)
    train_ord = [train[idx] for idx in order]

    tails = [x[3] for x in train_ord]
    uniq_tails, col_id = np.unique(tails, return_inverse=True)
    col_id = col_id.astype(np.int32)

    hours = np.array([x[4] for x in train_ord], dtype=np.float64)
    ldist = np.array([x[5] for x in train_ord], dtype=np.float64)
    y_raw = np.array([x[6] for x in train_ord], dtype=np.float64)

    # 仅用训练集估计标准化参数（无测试泄漏）
    h_mean, h_std = float(hours.mean()), float(hours.std() + 1e-12)
    d_mean, d_std = float(ldist.mean()), float(ldist.std() + 1e-12)
    rad = 2.0 * np.pi * hours / 24.0

    # d = 5 起飞前协变量：[1 (截距), z_hour, sin(2pi h/24), cos(2pi h/24), z_log_dist]
    # 注意：出发机场在同一个 (day_key, origin) 局部块内是常数，与局部截距共线，故不重复放入局部块以免人为奇异
    feat = np.column_stack([
        np.ones(len(train_ord), dtype=np.float64),
        (hours - h_mean) / h_std,
        np.sin(rad),
        np.cos(rad),
        (ldist - d_mean) / d_std,
    ])
    y_mean = float(y_raw.mean())
    y_centered = y_raw - y_mean

    meta = dict(
        total_valid_flights=total_valid,
        train_flights=len(train_ord),
        future_holdout_flights=test_count,
        cut_day_exclusive=int(cut_day),
        M_blocks=int(len(uniq_blocks)),
        p2_aircraft=int(len(uniq_tails)),
        d_features=int(feat.shape[1]),
        train_delay_mean=y_mean,
    )
    return dict(
        block_id=block_id,
        col_id=col_id,
        feat=feat,
        y_centered=y_centered,
        y_raw=y_raw,
        p2=len(uniq_tails),
        M=len(uniq_blocks),
        d=feat.shape[1],
        meta=meta,
    )


def measure_top_tau_sq(ds, la, lb):
    N, M, p2, d = len(ds["block_id"]), ds["M"], ds["p2"], ds["d"]
    p1 = M * d
    rows = np.repeat(np.arange(N, dtype=np.int32), d)
    cols = (ds["block_id"][:, None] * d + np.arange(d, dtype=np.int32)).ravel()
    C = csr_matrix((ds["feat"].ravel(), (cols, np.repeat(ds["col_id"], d))), shape=(p1, p2))
    Ct = C.T.tocsr()
    outer = (ds["feat"][:, :, None] * ds["feat"][:, None, :]).reshape(N, d * d)
    gram = np.zeros((M, d * d), dtype=np.float64)
    np.add.at(gram, ds["block_id"], outer)
    evals, evecs = np.linalg.eigh(gram.reshape(M, d, d) + la * np.eye(d))
    inv_sqrt_D = np.einsum("bij,bj,bkj->bik", evecs, 1.0 / np.sqrt(evals), evecs)
    inv_sqrt_E = 1.0 / np.sqrt(np.bincount(ds["col_id"], minlength=p2).astype(np.float64) + lb)
    op = LinearOperator(
        (p1, p2),
        matvec=lambda x: np.einsum("bij,bj->bi", inv_sqrt_D, (C @ (inv_sqrt_E * np.asarray(x).ravel())).reshape(M, d)).ravel(),
        rmatvec=lambda y: inv_sqrt_E * (Ct @ np.einsum("bij,bj->bi", inv_sqrt_D, np.asarray(y).ravel().reshape(M, d)).ravel()),
        dtype=np.float64,
    )
    s = np.sort(svds(op, k=6, tol=1e-5, return_singular_vectors=False))[::-1]
    return [float(v ** 2) for v in s]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/flights.csv")
    parser.add_argument("--output", default=f"rerun/systematic/1k_flights_p{comm.size}.jsonl")
    parser.add_argument("--trace-output", default="rerun/systematic/1k_flights_trace_p4.jsonl" if comm.size == 4 else None)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    ds = load_nycflights13(args.csv) if comm.rank == 0 else None
    ds = comm.bcast(ds, root=0)
    M, p2, d = ds["M"], ds["p2"], ds["d"]

    if comm.rank == 0:
        print(json.dumps(ds["meta"]), flush=True)

    # 秩一全局截距粗基 U_c = 1_M \otimes e_1，G_shift = 1_{p2}（满足 A U_c = B G_shift = 1_N）
    Uc_r1 = np.zeros((M * d, 1), dtype=np.float64)
    Uc_r1[0::d, 0] = 1.0
    G_r1 = np.ones((p2, 1), dtype=np.float64)

    out_fp = trace_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "x", encoding="utf-8")
        if args.trace_output:
            Path(args.trace_output).parent.mkdir(parents=True, exist_ok=True)
            trace_fp = open(args.trace_output, "x", encoding="utf-8")

    lam = 10.0
    tau_sq = measure_top_tau_sq(ds, lam, lam) if comm.rank == 0 else None
    tau_sq = comm.bcast(tau_sq, root=0)
    methods = ["A0", "A2"]
    targets = [("centered", ds["y_centered"])]
    if comm.size == 4:
        targets.append(("raw", ds["y_raw"]))
    for y_tag, y_vec in targets:
        prob = TwoBlockProblem(ds["block_id"], ds["col_id"], ds["feat"], y_vec, p2, lam, lam, Uc_r1, G_r1)
        run_solver(prob, "A2", max_iter=15, coarse_mode="intercept_sm")

        for rep in range(1, args.repeats + 1):
            offset = (rep - 1) % len(methods)
            for method in methods[offset:] + methods[:offset]:
                trace, end_row = run_solver(prob, method, tol=1e-5, max_iter=1000, budget=60.0, coarse_mode="intercept_sm")
                rec = dict(
                    experiment="1k_public_flights",
                    dataset=f"nycflights13_{y_tag}",
                    M=M,
                    p2=p2,
                    d=d,
                    N=int(prob.N),
                    la=lam,
                    lb=lam,
                    rc=1 if method == "A2" else 0,
                    tau1_sq=tau_sq[0],
                    tau2_sq=tau_sq[1],
                    rep=rep,
                    **end_row,
                )
                if comm.rank == 0:
                    print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
                    if trace_fp and y_tag == "centered":
                        for trow in trace:
                            trow_out = dict(trow, rep=rep, la=lam, dataset=rec["dataset"])
                            print(json.dumps(trow_out, allow_nan=False), file=trace_fp)
                        trace_fp.flush()
        if comm.rank == 0:
            print(f"[flights] p={comm.size} target={y_tag} lam={lam} tau1^2={tau_sq[0]:.4f} done", flush=True)

    if out_fp:
        out_fp.close()
    if trace_fp:
        trace_fp.close()


if __name__ == "__main__":
    main()
