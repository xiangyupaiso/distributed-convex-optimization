"""用主分支的实验日志重绘六张图，输出至本目录的 fig/。

依赖 reportlab。默认查找微软雅黑、文泉驿微米黑、华文黑体。
可通过 PLOT_FONT、PLOT_BOLD_FONT 分别指定中文常规与粗体的 TrueType 字体文件。
"""
import json
import os
from math import log10
from pathlib import Path
from statistics import median

from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
OUT = HERE / "fig"
RES1 = HERE.parent / "实验/results"
RES3 = HERE.parent / "第三部分/results"
SYS1 = RES1 / "systematic"
SYS3 = RES3 / "systematic"

AXIS = HexColor("#546571")
GRID = HexColor("#DCE4E8")
BLACK = HexColor("#000000")
INK = HexColor("#18344B")
TEAL = HexColor("#00766D")
OCHRE = HexColor("#BE7638")
PROCS = (1, 2, 4)
BOTTOM, TOP, WIDTH = 31, 131, 111


def register_fonts():
    windows = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
    candidates = [
        (windows / "msyh.ttc", windows / "msyhbd.ttc"),
        (Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"), None),
        (Path("/System/Library/Fonts/STHeiti Light.ttc"), Path("/System/Library/Fonts/STHeiti Medium.ttc")),
    ]
    if os.getenv("PLOT_FONT"):
        regular = Path(os.environ["PLOT_FONT"]).expanduser()
        bold = regular.with_name("msyhbd.ttc") if regular.name == "msyh.ttc" else None
    else:
        regular, bold = next(((a, b) for a, b in candidates if a.is_file()), (None, None))
        if not regular:
            raise FileNotFoundError("请通过 PLOT_FONT 指定中文 TrueType 字体文件。")
    if os.getenv("PLOT_BOLD_FONT"):
        bold = Path(os.environ["PLOT_BOLD_FONT"]).expanduser()
    elif not bold or not bold.is_file():
        bold = regular
    pdfmetrics.registerFont(TTFont("CJK", str(regular)))
    pdfmetrics.registerFont(TTFont("CJKBold", str(bold)))


def read_jsonl(path):
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows if row.strip()]


def draw_marker(c, x, y, kind, color, r=2.2):
    c.setFillColor(color)
    c.setStrokeColor(color)
    if kind == "circle":
        c.circle(x, y, r, stroke=0, fill=1)
    elif kind == "square":
        c.rect(x - r, y - r, 2 * r, 2 * r, stroke=0, fill=1)
    elif kind == "triangle":
        p = c.beginPath()
        p.moveTo(x, y + r * 1.2)
        p.lineTo(x - r * 1.1, y - r * 0.9)
        p.lineTo(x + r * 1.1, y - r * 0.9)
        p.close()
        c.drawPath(p, stroke=0, fill=1)


def select(method):
    times = []
    for p in PROCS:
        if method.startswith("C"):
            rows = [r for r in read_jsonl(RES3 / f"main-p{p}.jsonl")
                    if r["method"] == method and r["groups"] == 12 and r["delta"] == .2]
        else:
            rows = [r for r in read_jsonl(RES1 / f"million-p{p}.jsonl")
                    if r["method"] == method and r["device"] == "cpu"
                    and r["la"] == r["lb"] == r["rho"] == 10]
        assert all(r["dataset"] == "ml-1m" and r["p"] == p and r["tol"] == 1e-5 for r in rows)
        ends = sorted((r for r in rows if r["status"] != "running"), key=lambda r: r["seconds"])
        assert sorted(r["rep"] for r in ends) == [1, 2, 3]
        assert all(r["status"] == "solved" and r["score"] <= 1e-5 for r in ends)
        times.append(ends[1]["seconds"])
    trace = [r for r in rows if r["rep"] == ends[1]["rep"]]
    assert trace[-1] == ends[1] and all(r["status"] == "running" for r in trace[:-1])
    return trace, times


def select_public(method):
    if method.startswith("A"):
        dataset, count = "1k_flights", 5
        match = {"dataset": "nycflights13_centered", "la": 10, "method": method}
    else:
        dataset, count = "2g_superconduct", 4
        match = {"dataset": "Superconduct", "sigma_reg": .5, "rho": 2, "method": method}

    def load(suffix):
        rows = read_jsonl(SYS1 / f"{dataset}_{suffix}.jsonl")
        return [r for r in rows if match.items() <= r.items()]

    times = []
    for p in PROCS:
        rows = sorted(load(f"p{p}"), key=lambda r: r["seconds"])
        assert sorted(r["rep"] for r in rows) == list(range(1, count + 1))
        assert all(r["p"] == p and r["status"] == "solved" for r in rows)
        times.append(median(r["seconds"] for r in rows))
    # 偶数次重复时，中间两条轨迹距中位数等远，选用时较短的那条。
    chosen = rows[(count - 1) // 2]
    trace = [r for r in load("trace_p4") if r["rep"] == chosen["rep"]]
    assert trace[-1]["seconds"] == chosen["seconds"] and trace[-1]["status"] == "solved"
    assert all(r["p"] == 4 and r["status"] == "running" for r in trace[:-1])
    return trace, times


def axes(c, left, title, xlabel, ticks, yticks, log_bounds=None, categorical=False):
    def x(v):
        if categorical:
            return left + WIDTH * (ticks.index(v) + .5) / len(ticks)
        return left + WIDTH * (v - ticks[0]) / (ticks[-1] - ticks[0])

    def y(v):
        low, high = log_bounds or (0, yticks[-1])
        assert low <= v <= high
        return BOTTOM + (TOP - BOTTOM) * (v - low) / (high - low)

    c.setFillColor(BLACK)
    c.setFont("CJKBold", 10)
    c.drawString(left, 141, title)
    c.setFont("CJK", 9.3)
    c.drawCentredString(left + WIDTH / 2, 3, xlabel)
    for v in yticks:
        threshold = v == -5
        c.setStrokeColor(AXIS if threshold else GRID)
        c.setLineWidth(.8 if threshold else .55)
        if threshold:
            c.setDash(3, 2)
        c.line(left, y(v), left + WIDTH, y(v))
        c.setDash()
        c.setFont("Helvetica", 8.7)
        if log_bounds:
            c.drawRightString(left - 12.5, y(v) - 3.5, "10")
            c.setFont("Helvetica", 8)
            c.drawString(left - 12, y(v) + .3, str(v))
        else:
            c.drawRightString(left - 5, y(v) - 3, str(v))
    c.setStrokeColor(AXIS)
    c.setLineWidth(.6)
    c.line(left, BOTTOM, left + WIDTH, BOTTOM)
    c.line(left, BOTTOM, left, TOP)
    c.setFont("Helvetica", 8.7)
    for v in ticks:
        c.line(x(v), BOTTOM, x(v), BOTTOM - 2.5)
        c.drawCentredString(x(v), BOTTOM - 12, str(v))
    return x, y


def plot(part, metric, labels, time_ticks, mv_ticks, duration_ticks, public=None):
    factor, unit = (1000, "ms") if part == "1k" or public else (1, "s")
    styles = [(INK, "circle", (5, 2.5)), (OCHRE, "triangle", (2, 1.5)), (TEAL, "square", ())]
    if len(labels) == 2:
        styles.pop(1)
    data = [select_public(method) if public else select(method) for method in labels]
    suffix = "public" if public else "focus"
    c = Canvas(str(OUT / f"{part}-{suffix}.pdf"), pagesize=(448, 180))
    c.setTitle(f"{public or 'MovieLens 1M'} · {part}")
    c.setAuthor("")
    c.setLineJoin(1)

    legend = styles + [(AXIS, None, (3, 2))]
    step = 104
    for i, ((color, marker, dash), name) in enumerate(zip(legend, [*labels.values(), "达标阈值"])):
        x = 224 - (len(legend) - 1) * step / 2 - 35 + i * step
        c.setStrokeColor(color)
        c.setLineWidth(1.5 if marker else .8)
        c.setDash(*dash)
        c.line(x, 169, x + 20, 169)
        c.setDash()
        if marker:
            draw_marker(c, x + 10, 169, marker, color, 2.3)
        c.setFillColor(BLACK)
        c.setFont("CJK", 9.5)
        c.drawString(x + 25, 165.5, name)

    lo, hi, powers = (-6.3, 1.7, (1, -1, -3, -5)) if part != "3g" else (-6, -1.8, (-2, -3, -4, -5))
    if part == "1k" and public:
        lo, hi, powers = -5.9, 0, (0, -1, -2, -3, -4, -5)
    panels = (
        (27, "(a) " + metric, f"累计时间 ({unit})", time_ticks),
        (181, "(b) " + metric, "累计矩阵向量乘次数", mv_ticks),
        (333, f"(c) 达标时间 ({unit})", "MPI 进程数", PROCS),
    )
    for j, (left, title, xlabel, ticks) in enumerate(panels):
        x, y = axes(c, left, title, xlabel, ticks, powers if j < 2 else duration_ticks,
                    (lo, hi) if j < 2 else None, categorical=j == 2)

        # 重合轨迹上将虚线画在实线上方，标记分开取样，坐标不作偏移。
        for i in reversed(range(len(data))):
            color, marker, dash = styles[i]
            trace, times = data[i]
            c.setFillColor(color)
            if j == 2:
                for p, elapsed in zip(PROCS, times):
                    start = x(p) + (i - len(data) / 2) * 9
                    c.rect(start + .7, BOTTOM, 7.6, y(elapsed * factor) - BOTTOM, stroke=0, fill=1)
                continue
            work = "mv_total" if public and part == "2g" else "mv"
            error = "gap" if part == "1k" else "score"
            pts = [(x(r["seconds"] * factor if j == 0 else r[work]), y(log10(r[error]))) for r in trace]
            path = c.beginPath()
            path.moveTo(*pts[0])
            for point in pts[1:]:
                path.lineTo(*point)
            c.setStrokeColor(color)
            c.setLineWidth(1.4)
            c.setDash(*dash)
            c.drawPath(path)
            c.setDash()
            marked = pts[i:-1:3] if len(pts) < 10 else pts[2 + 3*i:-3:max(4, len(pts)//4)]
            for point in marked + [pts[-1]]:
                draw_marker(c, *point, marker, color, 2)
        if j == 1 and part == "3g":
            c.setFont("CJK", 9)
            c.setFillColor(BLACK)
            c.drawString(left + 8, 66, "两条曲线近乎重合")
    c.save()


def housing():
    # 两轮即达标且末轮间隙为零，改用规模和时间对照。
    data = {}
    for p in PROCS:
        for r in read_jsonl(SYS3 / f"3g_housing_p{p}.jsonl"):
            if r["method"] in ("C0", "C2"):
                assert r["dataset"] == "CaliforniaHousing" and r["m"] == 16 and r["p"] == p
                data.setdefault((r["method"], r["delta"], p), []).append(r)
    for (method, radius, p), rows in data.items():
        assert sorted(r["rep"] for r in rows) == [1, 2, 3, 4]
        if method == "C0" and radius == .25:
            assert all(r["status"] == "vertex_budget_exceeded" and not r["lp_calls"] for r in rows)
        else:
            assert all(r["status"] == "solved" and r["score"] <= 1e-5 for r in rows)

    c = Canvas(str(OUT / "3g-public.pdf"), pagesize=(448, 180))
    c.setTitle("California Housing · 3g")
    c.setAuthor("")
    series = [("C0", .10, INK, "极点枚举"), ("C2", .10, TEAL, "紧凑求解"), ("C2", .25, OCHRE, "紧凑求解")]
    for i, (_, radius, color, name) in enumerate(series):
        left = 46 + i * 130
        c.setFillColor(color)
        c.rect(left, 165, 10, 8, stroke=0, fill=1)
        c.setFillColor(BLACK)
        c.setFont("CJK", 9.5)
        c.drawString(left + 15, 165.5, f"{name}  δ = {radius:.2f}")

    radii = ("0.10", "0.25")
    x, y = axes(c, 36, "(a) 极点数量", "转移半径 δ", radii, (0, 50000, 100000, 150000, 200000), categorical=True)
    for radius in radii:
        vertices, = {r["scenarios"] for p in PROCS for r in data["C0", float(radius), p]}
        c.setFillColor(AXIS)
        c.rect(x(radius) - 11, BOTTOM, 22, y(vertices) - BOTTOM, stroke=0, fill=1)
        c.setFillColor(BLACK)
        c.drawCentredString(x(radius), y(vertices) + 4, f"{vertices:,}")
    c.setDash(3, 2)
    c.setStrokeColor(BLACK)
    c.line(36, y(50000), 36 + WIDTH, y(50000))
    c.setDash()
    c.setFont("CJK", 8.8)
    c.drawString(43, y(50000) + 4, "枚举上限")

    durations = (0, 10, 20, 30, 40)
    x, y = axes(c, 181, "(b) 主问题用时 (ms)", "转移半径 δ", radii, durations, categorical=True)
    fields = ("vertex_enum_s", "lp_build_s", "lp_solve_s", "sep_s")
    for method, radius, color, _ in series:
        elapsed = 1000 * median(sum(r[k] for k in fields) for r in data[method, radius, 4])
        center = x(f"{radius:.2f}") + (-12 if method == "C0" else 12)
        c.setFillColor(color)
        c.rect(center - 7, BOTTOM, 14, y(elapsed) - BOTTOM, stroke=0, fill=1)
        c.setFillColor(BLACK)
        c.drawCentredString(center, y(elapsed) + 4, f"{elapsed:.2f}")
    c.setFont("CJK", 8.8)
    c.drawCentredString(x("0.25") - 12, BOTTOM + 4, "超限")

    x, y = axes(c, 333, "(c) 达标时间 (ms)", "MPI 进程数", PROCS, durations, categorical=True)
    for i, (method, radius, color, _) in enumerate(series):
        c.setFillColor(color)
        for p in PROCS:
            elapsed = 1000 * median(r["seconds"] for r in data[method, radius, p])
            c.rect(x(p) + (i - 1) * 9 - 3.8, BOTTOM, 7.6, y(elapsed) - BOTTOM, stroke=0, fill=1)
    c.save()


if __name__ == "__main__":
    register_fonts()
    OUT.mkdir(exist_ok=True)
    plot("1k", "相对误差上界", {"A0": "普通交替", "A2": "联合校正"},
         (0, 35, 70, 105, 140), (0, 20, 40, 60, 80), (0, 150, 300, 450, 600))
    plot("2g", "六项综合误差", {"B0": "联合更新", "B1": "消去上界", "B2": "消元并缓存"},
         (0, 1.5, 3, 4.5, 6), (0, 500, 1000, 1500, 2000), (0, 6, 12, 18, 24))
    plot("3g", "相对间隙", {"C0": "极点枚举", "C2": "紧凑求解"},
         (0, 2, 4, 6, 8), (0, 300, 600, 900, 1200), (0, 3, 6, 9, 12))
    plot("1k", "相对误差上界", {"A0": "普通交替", "A2": "截距校正"},
         (32, 34, 36, 38, 40), (0, 5, 10, 15, 20), (0, 40, 80, 120, 160), public="nycflights13")
    plot("2g", "六项综合误差", {"B0": "联合更新", "B1": "消去上界", "B2": "消元并缓存"},
         (0, 150, 300, 450, 600), (0, 1200, 2400, 3600, 4800), (0, 350, 700, 1050, 1400), public="Superconduct")
    housing()
