"""只读核验随附工作簿的检查点与 JSONL 原始记录。Python 标准库，无需下载数据。"""
from collections import Counter
import json
from math import isclose
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile


def matches(value, raw):
    if isinstance(raw, list):
        return json.loads(value) == raw
    if isinstance(raw, (int, float)):
        return isclose(float(value), raw, rel_tol=1e-12, abs_tol=1e-15)
    return value == (raw or "")


def check(book, logs):
    with ZipFile(book) as z:
        rows = ElementTree.fromstring(z.read("xl/worksheets/sheet3.xml")).findall(".//{*}row")
    # 第 6 行为表头，数据从 B 列开始。file 和 line 唯一定位原始检查点。
    headers = ["".join(c.itertext()) for c in rows[4][1:]]
    counts = Counter()
    for row in rows[5:]:
        cells = dict(zip(headers, ("".join(c.itertext()) for c in row), strict=True))
        source = cells.pop("file"), int(cells.pop("line"))
        cells.pop("id")
        raw = logs.pop(source)
        for name, value in cells.items():
            if not matches(value, raw.get(name)):
                raise ValueError((book.name, source, name, value, raw.get(name)))
        counts[raw["status"]] += 1
    print(book.name, "检查点", counts.total(), "达标", counts["solved"],
          "未达标", counts.total() - counts["running"] - counts["solved"])
    return counts


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    for folder, books in [("results", ["1k", "2g"]), ("复核", ["control", "reuse"])]:
        logs = {(f.name, i): json.loads(s) for f in (root / folder).glob("*.jsonl")
                for i, s in enumerate(f.read_text(encoding="utf-8").splitlines(), 1)}
        for name in books:
            check((root if folder == "results" else root / folder) / (name + ".xlsx"), logs)
        if logs:
            raise ValueError(f"{folder} 还有 {len(logs)} 条日志未在工作簿中找到")
