"""只读核对报告各表。加 --write 可从本分支日志重建三个 CSV。"""
import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
METHOD = dict(A0="普通交替", A2="联合校正", A3="PCG（外部对照）",
              B0="联合更新", B1="消去上界", B2="消元并缓存",
              C0="极点枚举", C2="紧凑求解")
STATUS = dict(solved="达标", inner_limit="内层上限", outer_limit="外层上限",
              vertex_budget_exceeded="极点超限")
COLUMNS = ["位置", "数据与条件", "方法", "进程数", "重复次数", "状态", "达标用时(ms)",
           "迭代次数", "矩阵向量乘", "通信次数", "通信量(字节)"]
EXTRA = {"1K": ["迭代用时(ms)", "校正预处理(ms)"],
         "2G": ["内层迭代", "回溯次数", "最大误差"],
         "3G": ["主问题用时(ms)", "枚举极点数", "相对间隙"]}


def identify(r):
    name = r.get("dataset")
    m = r["method"]
    if name == "nycflights13_raw":
        return "表1.1", "纽约航班 · 原始值"
    if name == "nycflights13_centered":
        return "表1.1", "纽约航班 · 去均值"
    if name == "Superconduct":
        return "表2.1", "超导材料 · 8组"
    if name == "CaliforniaHousing":
        return "表3.1", f"加州房价 · δ={r['delta']:.2f}"
    if name is None:
        if m.startswith("A"):
            return "补充实验", f"合成数据 · λ={r['la']:g}"
        if m.startswith("C"):
            return "补充实验", "合成数据 · 12组，δ=0.25"
        if "kappa_x" in r:
            return "表2.4", f"合成数据 · ρ={r['rho']:g}"
        return "表2.3", f"合成数据 · {r['m_groups']}组"
    if m == "A3":
        return "外部对照", "MovieLens 1M"
    if m.startswith("A"):
        return "表1.2", "MovieLens " + name[3:].upper()
    if m.startswith("C"):
        return "表3.2", f"MovieLens 1M · {r['groups']}组"
    if r["device"] == "gpu":
        return "单卡实验", "MovieLens " + name[3:].upper() + " · GPU"
    if name == "ml-1m-pop":
        return "按电影分组", "MovieLens 1M · 按电影"
    if name == "ml-100k":
        return "独立核验", "MovieLens 100K"
    return "表2.2", "MovieLens 1M · 按用户"


def collect():
    groups = defaultdict(list)
    for folder in ("实验/results", "第三部分/results"):
        for path in sorted((ROOT / folder).rglob("*.jsonl")):
            if "_trace_" in path.name:  # 同一次运行的逐步轨迹，末行已在主日志中。
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                if r["status"] == "running":
                    continue
                section, case = identify(r)
                key = (section, case, r["p"], r["method"])
                groups[key].append((r, path.relative_to(ROOT).as_posix()))
    return groups


def summarize(key, entries):
    section, case, p, method = key
    rows = [r for r, path in entries]
    source, = {path for r, path in entries}
    status, = {r["status"] for r in rows}
    if sorted(r["rep"] for r in rows) != list(range(1, len(rows) + 1)):
        raise ValueError(f"重复编号不完整或有重复 {key}")

    def mid(field, scale=1):
        if field not in rows[0]:
            return ""
        return round(median(r[field] for r in rows) * scale, 6)

    solved = status == "solved"
    if solved and any(not 0 <= (r["score"] if "score" in r else r["gap"]) <= 1e-5 for r in rows):
        raise ValueError(f"精度不符 {key}")
    row = [section, case, method + " " + METHOD[method], p, len(rows), STATUS[status],
           mid("seconds", 1000) if solved else "", mid("iteration"),
           mid("mv_total" if "mv_total" in rows[0] else "mv"), mid("calls"), mid("bytes")]
    if method.startswith("A"):
        row += [mid("solve_s", 1000), mid("method_prep_s", 1000) if method == "A2" else ""]
    elif method.startswith("B"):
        row += [mid("inner_steps" if "inner_steps" in rows[0] else "inner"),
                mid("backtracks"), max(r["score"] for r in rows)]
    else:
        if status == "vertex_budget_exceeded":
            lp = gap = ""
        else:
            gap = median(r["score"] for r in rows)
            if "lp_s_rank0" in rows[0]:
                lp = mid("lp_s_rank0", 1000)
            else:
                fields = ("vertex_enum_s", "lp_build_s", "lp_solve_s", "sep_s")
                lp = round(1000 * median(sum(r[f] for f in fields) for r in rows), 6)
        row += [lp, mid("scenarios") if method == "C0" else "", gap]
    return row + [source]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    groups = collect()
    counts = Counter(r["status"] for entries in groups.values() for r, _ in entries)
    if counts != Counter(solved=271, inner_limit=6, outer_limit=6, vertex_budget_exceeded=12):
        raise ValueError(f"记录数量或状态有变化 {counts}")
    for part, family in zip(EXTRA, "ABC"):
        table = [summarize(key, entries) for key, entries in groups.items() if key[3][0] == family]
        # 先列正文表格，组数按数值排序，MovieLens 按 100K、1M、32M 排列。
        def order(r):
            case = r[1].replace("100K", "0.1M")
            parts = re.split(r"(\d+(?:\.\d+)?)", case)
            parts[1::2] = map(float, parts[1::2])
            return not r[0].startswith("表"), r[0], parts, -r[3], r[2]

        table.sort(key=order)
        buf = io.StringIO()
        writer = csv.writer(buf, lineterminator="\n")
        writer.writerow(COLUMNS + EXTRA[part] + ["仓库内日志"])
        writer.writerows(table)
        path = OUT / f"{part}.csv"
        if args.write:
            path.write_bytes(buf.getvalue().encode("utf-8"))
        if path.read_text(encoding="utf-8") != buf.getvalue():
            raise ValueError(f"{path.name} 与日志不符")
        print(f"{part}  {len(table)} 种配置，{sum(r[4] for r in table)} 次运行")
    print(dict(counts))


if __name__ == "__main__":
    main()
