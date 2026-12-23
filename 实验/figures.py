"""Run from the experiment directory, e.g. python figures.py ml-1m --p 2."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path("results/plots")
METHODS = {"1k": ("A0", "A1", "A2", "A3"), "2g": ("B0", "B1", "B2", "B0cache", "B3")}
COLORS = ("#225C97", "#D35313", "#00836B", "#9457A4", "#72522D")
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})


def save(fig, name):
    path = OUT / f"{name}.pdf"
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    print(path)


def trace_plots(runs, methods, topic, args, tol, stem):
    sample = {m: runs[m, args.p, args.rep] for m in methods if (m, args.p, args.rep) in runs}
    if not sample:
        print(f"No trace for {topic} P={args.p}, rep={args.rep}")
        return
    for x, label in (("seconds", "Wall time (s)"), ("work", "Sparse operator and setup work units")):
        ys = [("gap", "Relative objective gap bound")]
        if x == "seconds" and topic == "2g" and all("primal" in r for rows in sample.values() for r in rows):
            ys.append(("primal", "Primal violation"))
        fig, axes = plt.subplots(1, len(ys), figsize=(6.6 if len(ys) == 1 else 9, 3.7), squeeze=False)
        floor = min(1e-12, tol / 1000)
        for ax, (y, ylabel) in zip(axes[0], ys):
            ax.set(yscale="log", xlabel=label, ylabel=ylabel)
            ax.grid(axis="y", alpha=.2)
            for m, rows in sample.items():
                k = methods.index(m)
                xs = [r[x] for r in rows]
                vals = [max(r[y], floor) for r in rows]
                status = rows[-1]["status"]
                solved = status == "solved"
                ax.plot(xs, vals, color=COLORS[k], marker="os^Dv"[k], ms=3.6,
                        markevery=max(1, len(rows) // 9), lw=1.4,
                        label=m if solved else f"{m} (unmet, {status})")
                if not solved:
                    ax.plot(xs[-1], vals[-1], "x", color=COLORS[k], ms=8, mew=2)
            ax.axhline(tol, ls="--", lw=1, color="#475569", label=f"Target {tol:g}")
        axes[0, -1].legend(loc="center left", bbox_to_anchor=(1, .5), frameon=False)
        fig.suptitle(f"{topic}   /   {args.dataset}   /   {args.device.upper()}   "
                     f"P = {args.p}   /   Repeat {args.rep}   /   Display floor {floor:g}", fontsize=10)
        fig.tight_layout()
        save(fig, f"{stem}-P{args.p}-r{args.rep}-gap-{'time' if x == 'seconds' else 'work'}")


def scaling(runs, methods, topic, args, tol, stem):
    ps = sorted({p for _, p, _ in runs})
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    ax.set(xlabel="CPU processes", ylabel="Time to target (s)", xticks=ps)
    ax.set_xlim(min(ps) - .35, max(ps) + .35)
    ax.grid(axis="y", alpha=.2)
    table, names = [], []
    for k, m in enumerate(methods):
        if not any(key[0] == m for key in runs):
            continue
        names.append(m)
        q, cells = [], []
        for p in ps:
            ends = [rows[-1] for (method, count, _), rows in runs.items() if (method, count) == (m, p)]
            times = [r["seconds"] for r in ends if r["status"] == "solved"]
            q.append(np.percentile(times, [25, 50, 75]) if times else [np.nan] * 3)
            cell = f"{len(times)}/{len(ends)}" if ends else "—"
            if ends and not times:
                cell += " unmet"
            elif times and ps[0] == 1 and p > 1 and np.isfinite(q[0][1]) and q[-1][1] > 0:
                cell += f"   {q[0][1] / q[-1][1]:.2f}×"
            cells.append(cell)
        table.append(cells)
        lo, med, hi = np.asarray(q).T
        ax.errorbar(ps, med, yerr=[med - lo, hi - med], color=COLORS[k],
                    marker="os^Dv"[k], ms=5, lw=1.5, capsize=3, label=m)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_title(f"{topic}   /   {args.dataset}   /   CPU   /   Target {tol:g}", loc="left")
    ax.text(0, -.28, "Median and IQR of solved runs only.   Table shows solved / total and speedup vs P = 1.",
            transform=ax.transAxes, fontsize=8, color="#334155")
    ax.table(cellText=table, rowLabels=names, colLabels=[f"P = {p}" for p in ps],
             cellLoc="center", edges="horizontal", bbox=[.05, -.45 - .1 * len(names), .95, .1 * (len(names) + 1)])
    save(fig, f"{stem}-scaling")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    parser.add_argument("--p", type=int, default=1)
    parser.add_argument("--rep", type=int, default=1)
    args = parser.parse_args()
    groups = defaultdict(lambda: defaultdict(list))
    topics = {m: t for t, methods in METHODS.items() for m in methods}
    for path in sorted(Path("results").glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("dataset") != args.dataset or r.get("device") != args.device:
                    continue
                if r.get("method") not in topics or r["rep"] < 1:
                    continue
                key = r["method"], r["p"], r["rep"]
                rows = groups[topics[r["method"]], r["tol"]][key]
                if rows and (rows[-1]["status"] != "running" or rows[-1]["seconds"] > r["seconds"]):
                    raise ValueError(f"Overlapping runs for {key} in {path}. Keep one run per key.")
                rows.append(r)
    if not groups:
        parser.error("No matching checkpoints in results/*.jsonl")
    OUT.mkdir(parents=True, exist_ok=True)
    for (topic, tol), runs in groups.items():
        stem = f"{args.dataset}-{args.device}-{topic}-tol{tol:g}"
        trace_plots(runs, METHODS[topic], topic, args, tol, stem)
        if args.device == "cpu":
            scaling(runs, METHODS[topic], topic, args, tol, stem)


if __name__ == "__main__":
    main()
