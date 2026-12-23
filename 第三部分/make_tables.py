"""读取 3g 正式日志，重建 summary.csv 和 3g.pdf。依赖 reportlab。

默认用微软雅黑。其他系统请用环境变量 PLOT_FONT 指定含中文的 TrueType 字体。
不重跑实验。时间只对达标运行取中位数，其他指标对所有末行取中位数。
"""
import csv
import json
import os
from collections import defaultdict
from math import ceil, floor, isfinite, log10
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
PROCS = (1, 2, 4)
KEY = "dataset groups delta p method".split()
METRICS = "iteration score upper lower scenarios lp lp_s_rank0 pcg mv calls bytes pcg_s_rank0".split()
INK, AXIS, GRID, BLUE, RED = map(HexColor, ("#162E40", "#546571", "#D3DDE2", "#15558B", "#C23E14"))


def read_logs():
    runs = defaultdict(lambda: defaultdict(list))
    for name in [*(f"main-p{p}.jsonl" for p in PROCS), "extra.jsonl"]:
        with (HERE / "results" / name).open(encoding="utf-8") as fp:
            for line in fp:
                r = json.loads(line)
                series = runs[tuple(r[k] for k in KEY)][r["rep"]]
                assert r["iteration"] == len(series) + 1
                assert all(isfinite(r[k]) for k in METRICS + ["seconds"])
                assert not series or series[-1]["status"] == "running" and series[-1]["seconds"] <= r["seconds"]
                assert r["status"] != "solved" or r["score"] <= r["tol"] and r["seconds"] <= r["budget"]
                series.append(r)
    return runs


def summarize(runs):
    rows = []
    for key, trials in sorted(runs.items()):
        assert sorted(trials) == [1, 2, 3], key
        ends = [trial[-1] for trial in trials.values()]
        assert all(r["status"] != "running" for r in ends)
        times = [r["seconds"] for r in ends if r["status"] == "solved"]
        rows.append(dict(zip(KEY, key), runs=len(ends), solved=len(times),
                         median_s=median(times) if times else None,
                         **{k: median(r[k] for r in ends) for k in METRICS}))
    with (HERE / "summary.csv").open("w", newline="", encoding="utf-8") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def ticks(maximum):
    scale = 10 ** floor(log10(maximum / 4))
    step = next(v * scale for v in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10) if v * scale >= maximum / 4)
    return [i * step for i in range(5)]


def plot(runs):
    font = os.environ.get("PLOT_FONT") or str(Path(os.environ.get("SystemRoot", "")) / "Fonts/msyh.ttc")
    pdfmetrics.registerFont(TTFont("CN", font))
    sets = []
    for label, color in (("C0 全部情景", BLUE), ("C2 直接求份额", RED)):
        middle = []
        for p in PROCS:
            trials = runs["ml-1m", 12, 0.2, p, label[:2]].values()
            assert len(trials) == 3 and all(t[-1]["status"] == "solved" for t in trials)
            middle.append(sorted(trials, key=lambda t: t[-1]["seconds"])[1])
        sets.append((label, color, middle))
    traces = [t[-1] for _, _, t in sets]
    overlap = len(traces[0]) == len(traces[1]) and all(
        a["mv"] == b["mv"] and abs(a["score"]-b["score"]) < 1e-9 for a, b in zip(*traces))
    xt = ticks(max(t[-1]["seconds"] for t in traces))
    xw = ticks(max(t[-1]["mv"] for t in traces))
    yt = ticks(max(t[-1]["seconds"] for _, _, trials in sets for t in trials))
    scores = [r["score"] for t in traces for r in t]
    low, high = min(-5.6, log10(min(scores)) - .2), max(-4, log10(max(scores)) + .2)
    powers = range(-5, ceil(high), max(1, ceil((high + 5) / 4)))
    c = Canvas(str(HERE / "3g.pdf"), pagesize=(493, 158))
    c.setTitle("3g 鲁棒优化  MovieLens 1M")
    c.setAuthor("")
    c.setFont("CN", 9)
    c.setLineJoin(1)

    def line(x, y, x1, y1, color, width=.55):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.line(x, y, x1, y1)

    def mark(x, y, color):
        c.setFillColor(color)
        if color == BLUE:
            c.circle(x, y, 2.3, fill=1, stroke=0)
        else:
            c.rect(x-2, y-2, 4, 4, fill=1, stroke=0)

    for start, (label, color, _) in zip((86, 199), sets):
        if color == RED:
            c.setDash(4, 2)
        line(start, 150, start+21, 150, color, 1.6)
        c.setDash()
        mark(start+10.5, 150, color)
        c.setFillColor(INK)
        c.drawString(start+26, 147, label)
    c.setDash(3, 2)
    line(318, 150, 339, 150, AXIS, .95)
    c.setDash()
    c.drawString(344, 147, "达标线")
    bottom, top, width = 31, 117, 127
    for j, (left, steps, title) in enumerate(zip(
            (28, 194, 354), (xt, xw, PROCS), ("用时（秒）", "稀疏乘法次数", "进程数"))):
        x = lambda v: left + width * (v-steps[0]) / (steps[-1]-steps[0])
        y = lambda v: bottom + (top-bottom) * ((v-low)/(high-low) if j < 2 else v/yt[-1])
        c.setFillColor(INK)
        c.drawString(left-2, 126, "相对误差上界" if j < 2 else "达标用时（秒）")
        if j == 1 and overlap:
            c.setFillColor(AXIS)
            c.drawRightString(left+width, 126, "两线几乎重合")
            c.setFillColor(INK)
        c.drawCentredString(left+width/2, 2.5, title)
        for v in steps:
            line(x(v), bottom, x(v), bottom-2.6, AXIS)
            c.drawCentredString(x(v), bottom-13, f"{v:g}")
        for v in powers if j < 2 else yt:
            if v == -5:
                c.setDash(3, 2)
                line(left, y(v), left+width, y(v), AXIS, .95)
                c.setDash()
            else:
                line(left, y(v), left+width, y(v), GRID)
            if j < 2:
                c.drawRightString(left-13, y(v)-3, "10")
                c.setFont("Helvetica", 7)
                c.drawString(left-13, y(v)+1, str(v))
                c.setFont("CN", 9)
            else:
                c.drawRightString(left-5, y(v)-3, f"{v:g}")
        line(left, bottom, left+width, bottom, AXIS)
        line(left, bottom, left, top, AXIS)
        for _, color, trials in sets:
            if j < 2:
                points = [(x(r["seconds" if j == 0 else "mv"]), y(log10(r["score"]))) for r in trials[-1]]
            else:
                points = [(x(p), y(t[-1]["seconds"])) for p, t in zip(PROCS, trials)]
            assert all(left <= a <= left+width and bottom <= b <= top for a, b in points)
            path = c.beginPath()
            path.moveTo(*points[0])
            for pt in points[1:]:
                path.lineTo(*pt)
            c.setLineWidth(1.55)
            c.setStrokeColor(color)
            if color == RED:
                c.setDash(4, 2)
            c.drawPath(path)
            c.setDash()
            for a, b in points[-1:] if j < 2 else points:
                mark(a, b, color)
    c.save()


if __name__ == "__main__":
    logs = read_logs()
    summarize(logs)
    plot(logs)
