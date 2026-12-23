"""用课程主实验日志重绘三联图。依赖 reportlab 和微软雅黑字体。"""
import json
import os
from math import log10
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
OUT = HERE / "fig"
OUT.mkdir(exist_ok=True)
pdfmetrics.registerFont(TTFont("YaHei", os.environ.get("PLOT_FONT") or str(Path(os.environ.get("SystemRoot", "")) / "Fonts/msyh.ttc")))
INK, AXIS, GRID, BLUE, RED = map(HexColor, ("#162E40", "#546571", "#D3DDE2", "#15558B", "#C23E14"))
PROCS = (1, 2, 4)
logs = {}
for p in PROCS:
    path = HERE.parent / "实验/results" / f"million-p{p}.jsonl"
    logs[p] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def medians(method):
    """选出每个进程数下达标时间居中的那次，保留它的所有检查点。"""
    selected = []
    for p in PROCS:
        rows = [r for r in logs[p] if r["method"] == method]
        ends = sorted((r for r in rows if r["status"] == "solved"), key=lambda r: r["seconds"])
        assert len(ends) == 3 and all(r["p"] == p and r["tol"] == 1e-5 for r in rows)
        run = [r for r in rows if r["rep"] == ends[1]["rep"]]
        assert run[-1]["score"] <= 1e-5 and all(r["score"] > 1e-5 for r in run[:-1])
        selected.append(run)
    return selected


def plot(topic, labels, time_ticks, work_ticks, scale_ticks):
    ms = topic == "1k"
    unit, factor = ("毫秒", 1000) if ms else ("秒", 1)
    c = Canvas(str(OUT / f"{topic}.pdf"), pagesize=(493, 158))
    c.setTitle(f"{topic} · MovieLens 1M")
    c.setFont("YaHei", 9)
    c.setLineJoin(1)

    def line(x, y, x1, y1, color, width=.55):
        c.setStrokeColor(color)
        c.setLineWidth(width)
        c.line(x, y, x1, y1)

    def mark(x, y, color):
        c.setFillColor(color)
        if color == BLUE:
            c.circle(x, y, 2.2, stroke=0, fill=1)
        else:
            c.rect(x-2, y-2, 4, 4, stroke=0, fill=1)

    methods = [(label, color, medians(label[:2])) for label, color in zip(labels, (BLUE, RED))]
    for start, (label, color, _) in zip((86, 199), methods):
        line(start, 150, start+21, 150, color, 1.6)
        mark(start+10.5, 150, color)
        c.setFillColor(INK)
        c.drawString(start+26, 147, label)
    c.setDash(3, 2)
    line(318, 150, 339, 150, AXIS, .95)
    c.setDash()
    c.drawString(344, 147, "达标线")

    bottom, top, width = 31, 117, 127
    for j, (left, xticks, title) in enumerate(zip(
            (28, 194, 354), (time_ticks, work_ticks, PROCS),
            (f"用时（{unit}）", "稀疏乘法次数", "进程数"))):
        x = lambda v: left + width * (v-xticks[0]) / (xticks[-1]-xticks[0])
        y = lambda v: bottom + (top-bottom) * ((v+6.3)/7.8 if j < 2 else v/scale_ticks[-1])
        c.setFillColor(INK)
        c.drawString(left-2, 126, "综合误差" if j < 2 else f"达标用时（{unit}）")
        c.drawCentredString(left+width/2, 2.5, title)
        for tick in xticks:
            line(x(tick), bottom, x(tick), bottom-2.6, AXIS)
            c.drawCentredString(x(tick), bottom-13, str(tick))
        for tick in ([1, -1, -3, -5] if j < 2 else scale_ticks):
            if tick == -5:
                c.setDash(3, 2)
                line(left, y(tick), left+width, y(tick), AXIS, .95)
                c.setDash()
            else:
                line(left, y(tick), left+width, y(tick), GRID)
            if j < 2:
                c.drawRightString(left-13, y(tick)-3, "10")
                c.setFont("Helvetica", 7)
                c.drawString(left-13, y(tick)+1, str(tick))
                c.setFont("YaHei", 9)
            else:
                c.drawRightString(left-5, y(tick)-3, str(tick))
        line(left, bottom, left+width, bottom, AXIS)
        line(left, bottom, left, top, AXIS)
        for _, color, runs in methods:
            if j < 2:
                pts = [(x(r["seconds"]*factor if j == 0 else r["mv"]), y(log10(r["score"])))
                       for r in runs[-1]]
            else:
                pts = [(x(p), y(run[-1]["seconds"]*factor)) for p, run in zip(PROCS, runs)]
            assert all(left <= a <= left+width and bottom <= b <= top for a, b in pts)
            path = c.beginPath()
            path.moveTo(*pts[0])
            for point in pts[1:]:
                path.lineTo(*point)
            c.setLineWidth(1.55)
            c.setStrokeColor(color)
            c.drawPath(path)
            for a, b in (pts[-1:] if j < 2 else pts):
                mark(a, b, color)
    c.save()


plot("1k", ("A0 普通交替", "A2 联合校正"), [0, 35, 70, 105, 140],
     [0, 20, 40, 60, 80], [0, 150, 300, 450, 600])
plot("2g", ("B0 联合求解", "B2 消元＋缓存"), [0, 2, 4, 6],
     [0, 500, 1000, 1500, 2000], [0, 6, 12, 18, 24])
