"""2g 公开基准实验三：超导材料临界温度数据集 Superconduct (21,263 x 81) 材料属性分层最坏组风险 QCQP。

严格执行预先冻结的数据清洗、分组与评测协议：
  - 数据源：UCI / OpenML Superconduct 物理描述符表（21,263 种超导材料，81 个原始连续物理特征，目标 critical_temp）；
  - 分组协议（严禁使用目标变量分组）：取标准化前的原始物理属性 `wtd_mean_atomic_mass` 按全局八分位数划分为
    m = 8 个材料属性分层约束组，相同属性值归入同一侧不拆分，记录文件 SHA-256、分位边界与每组样本数；
  - 标准化：81 个数值特征逐列中心化并按标准差归一化（不额外拼截距），目标全局中心化并按标准差归一化；
  - 参数与规模扩展：alpha = 0.5, lambda = 10.0, rho = 10.0, tol = 1e-5，在 P in {1, 2, 4} 绑定独立物理核评测
    B0, B0cache, B1, B2, B2reuse, B3-adaptive（4 次循环轮换重复），输出完整强扩展与收敛轨迹。
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

from qcqp_general import DistributedQCQP, comm, solve_qcqp


def load_superconduct(csv_path):
    path = Path(csv_path)
    sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open("r", encoding="utf-8", newline="") as fp:
        reader = csv.reader(fp)
        header = [h.strip().strip('"').strip("'") for h in next(reader)]
        raw_rows = [[float(v) for v in row] for row in reader if row]

    arr = np.asarray(raw_rows, dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite entries in Superconduct CSV")

    # 识别目标列 critical_temp 与分组物理属性列 wtd_mean_atomic_mass
    lower_h = [h.lower() for h in header]
    target_idx = lower_h.index("critical_temp") if "critical_temp" in lower_h else len(header) - 1
    group_col_name = "wtd_mean_atomic_mass" if "wtd_mean_atomic_mass" in lower_h else header[1]
    group_feat_idx = lower_h.index(group_col_name.lower())

    feat_indices = [i for i in range(len(header)) if i != target_idx]
    X_raw = arr[:, feat_indices]
    y_raw = arr[:, target_idx]
    g_attr = arr[:, group_feat_idx]

    # 按未标准化的物理属性八分位数分组，相同边界值统一使用 side='right' 不拆分
    quantiles = np.quantile(g_attr, np.linspace(0.0, 1.0, 9)[1:-1])
    uniq_edges = np.unique(quantiles)
    group = np.searchsorted(uniq_edges, g_attr, side="right").astype(np.int32)
    # 压缩可能因大量并列值产生的空桶（Superconduct 该连续列无空桶，此处保底检查）
    _, group = np.unique(group, return_inverse=True)
    group = group.astype(np.int32)

    # 全局逐列中心化并按标准差归一化，不加截距
    x_mean = X_raw.mean(axis=0)
    x_std = X_raw.std(axis=0)
    x_std[x_std == 0.0] = 1.0
    X = (X_raw - x_mean) / x_std

    y_mean = float(y_raw.mean())
    y_std = float(y_raw.std())
    y = (y_raw - y_mean) / y_std

    meta = dict(
        dataset="Superconduct",
        sha256=sha256,
        N=int(X.shape[0]),
        p=int(X.shape[1]),
        m_groups=int(group.max() + 1),
        group_attribute=group_col_name,
        quantile_edges=[float(q) for q in uniq_edges],
        group_counts=np.bincount(group).tolist(),
        target_mean=y_mean,
        target_std=y_std,
    )
    return X, y, group, meta


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/superconduct.csv")
    parser.add_argument("--output", default="results/2g_superconduct.jsonl")
    parser.add_argument("--trace-output", default="")
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()

    pack = load_superconduct(args.csv) if comm.rank == 0 else None
    X, y, group, meta = comm.bcast(pack, root=0)
    if comm.rank == 0:
        print(json.dumps(meta), flush=True)

    out_fp = trace_fp = None
    if comm.rank == 0:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        out_fp = open(args.output, "w", encoding="utf-8")
        if args.trace_output:
            trace_fp = open(args.trace_output, "w", encoding="utf-8")

    # 主设定 sigma_reg = lam / N = 0.5, rho = 2.0（P=1,2,4 强扩展）；P=4 增设弱正则 sigma_reg = 0.2 与高罚参数 rho = 10.0 敏感性对照
    configs = [(0.5, 2.0)]
    if comm.size == 4:
        configs.extend([(0.2, 2.0), (0.5, 10.0)])

    methods = ["B0", "B0cache", "B1", "B2", "B2reuse", "B3-adaptive"]
    for sigma_reg, rho_val in configs:
        prob = DistributedQCQP(X, y, group, lam=sigma_reg * meta["N"], alpha=0.5)
        tr_w, _ = solve_qcqp(prob, "B2", tol=1e-2, rho=rho_val, outer_limit=3, inner_limit=2000)
        init_ell_max = float(tr_w[0]["ell_max"])
        for rep in range(1, args.repeats + 1):
            rot = methods[(rep - 1) % len(methods) :] + methods[: (rep - 1) % len(methods)]
            for m_name in rot:
                inn_cap = 500 if m_name.startswith("B3") else 2000
                trace, end_row = solve_qcqp(prob, m_name, tol=1e-5, rho=rho_val, outer_limit=200, inner_limit=inn_cap, budget=60.0)
                rec = dict(
                    experiment="2g_public_superconduct",
                    dataset="Superconduct",
                    N=meta["N"],
                    dim_p=meta["p"],
                    m_groups=meta["m_groups"],
                    sigma_reg=sigma_reg,
                    init_ell_max=init_ell_max,
                    sha256=meta["sha256"],
                    rep=rep,
                    **end_row,
                )
                if comm.rank == 0:
                    print(json.dumps(rec, allow_nan=False), file=out_fp, flush=True)
                    if trace_fp and sigma_reg == 0.5 and rho_val == 2.0:
                        for trow in trace:
                            print(
                                json.dumps(dict(trow, rep=rep, sigma_reg=sigma_reg, dataset="Superconduct"), allow_nan=False),
                                file=trace_fp,
                            )
                        trace_fp.flush()

    if out_fp:
        out_fp.close()
    if trace_fp:
        trace_fp.close()


if __name__ == "__main__":
    main()
