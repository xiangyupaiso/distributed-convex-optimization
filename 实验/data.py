"""生成训练矩阵与可控实例。用法：python data.py ml-100k a-pos-1024-0.1 b-1024-2"""
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ROOT = Path("data")
FILES = {
    "ml-100k": ("u.data", "u.item", 100_000),
    "ml-1m": ("ratings.dat", "movies.dat", 1_000_209),
    "ml-32m": ("ratings.csv", "movies.csv", 32_000_204),
}
# GroupLens ml-32m-README.html 公布的四个原始文件校验值。
CHECKS = {
    "links.csv": "8f033867bcb4e6be8792b21468b4fa6e",
    "movies.csv": "0df90835c19151f9d819d0822e190797",
    "ratings.csv": "cf12b74f9ad4b94a011f079e26d4270a",
    "tags.csv": "963bf4fa4de6b8901868fddd3eb54567",
}


def digest(stream, algorithm):
    h = hashlib.new(algorithm, usedforsecurity=False)
    for block in iter(lambda: stream.read(1 << 20), b""):
        h.update(block)
    return h.hexdigest()


def genres(archive, name, path):
    if name == "ml-100k":
        labels = [r.split("|")[0] for r in archive.read("ml-100k/u.genre").decode().splitlines() if r]
        items = [r.split("|") for r in archive.read(path).decode("latin1").splitlines()]
        return {int(r[0]): [g for g, mark in zip(labels, r[-19:]) if mark == "1"] for r in items}
    if name == "ml-1m":
        items = [r.split("::") for r in archive.read(path).decode("latin1").splitlines()]
        return {int(r[0]): r[-1].split("|") for r in items}
    with io.TextIOWrapper(archive.open(path), encoding="utf-8", newline="") as stream:
        return {int(r["movieId"]): r["genres"].split("|") for r in csv.DictReader(stream)}


def movielens(name):
    ratings, movies, size = FILES[name]
    file = ROOT / (name + ".zip")
    with file.open("rb") as stream:
        sha = digest(stream, "sha256")
    with ZipFile(file) as archive:
        bad = archive.testzip()
        if bad:
            raise ValueError(f"CRC mismatch: {bad}")
        if name == "ml-32m":
            for part, expected in CHECKS.items():
                with archive.open(f"{name}/{part}") as stream:
                    if digest(stream, "md5") != expected:
                        raise ValueError(f"GroupLens checksum mismatch: {part}")
        tags = genres(archive, name, f"{name}/{movies}")
        with archive.open(f"{name}/{ratings}") as stream:
            if name == "ml-1m":
                source = (r.replace(b"::", b" ") for r in stream)
            else:
                source = stream
            csv_file = name == "ml-32m"
            rows = np.loadtxt(source, delimiter="," if csv_file else None,
                              skiprows=int(csv_file), comments=None)
    if rows.shape != (size, 4) or not np.isfinite(rows).all():
        raise ValueError(f"Invalid or missing ratings in {name}")
    users, items, ratings, times = rows.T
    if min(users.min(), items.min()) < 1 or times.min() < 0 or times.max() >= 2**32:
        raise ValueError("Expected positive IDs and timestamps in Unix seconds")
    if ratings.min() < 0.5 or ratings.max() > 5:
        raise ValueError("Invalid rating")

    # 80% 和 90% 的时间戳本身归入后一段，同秒记录不可拆开。
    k, l = size * 8 // 10, size * 9 // 10
    t1, t2 = np.partition(times, (k, l))[[k, l]]
    train = times < t1
    valid = (times >= t1) & (times < t2)
    test = times >= t2
    windows = {}
    for key, select in (("train", train), ("valid", valid), ("test", test)):
        t = times[select]
        windows[key] = [len(t), int(t.min()), int(t.max())]
    uid, u = np.unique(users[train].astype(np.int32), return_inverse=True)
    iid, i = np.unique(items[train].astype(np.int32), return_inverse=True)
    r = ratings[train]
    mean = float(r.mean())
    pairs = u.astype(np.int64) * len(iid) + i
    order = pairs.argsort(kind="stable")
    dup = int(np.count_nonzero(np.diff(pairs[order]) == 0))
    if dup:
        raise ValueError(f"{name}: {dup} repeated training pairs")
    u, i = u[order].astype(np.int32), i[order].astype(np.int32)
    degree = np.bincount(u)
    bins, group = np.unique(np.searchsorted([50, 150, 500], degree, side="right"),
                            return_inverse=True)

    missing = [int(j) for j in iid if j not in tags]
    if missing:
        raise ValueError(f"Missing movie metadata for {len(missing)} training IDs")
    labels = [tags[j] or ["unknown"] for j in iid]
    vocabulary = sorted({g for row in labels for g in row})
    index = {g: k + 1 for k, g in enumerate(vocabulary)}
    G = np.zeros((len(iid), len(index) + 1))
    G[:, 0] = 1.
    for j, row in enumerate(labels):
        G[j, [index[g] for g in row]] = len(row) ** -0.5
    assert np.allclose((G[:, 1:] ** 2).sum(axis=1), 1.)
    meta = dict(sha256=sha, crc="ok", md5_32m="ok" if csv_file else None,
                split_count_min_max_utc_s=windows, boundaries_s=[int(t1), int(t2)],
                fields=["intercept", *vocabulary], mean=mean, repeated_pairs=dup,
                missing_movies=len(missing), nonfinite_rows=0,
                activity_bins=[["1-49", "50-149", "150-499", "500+"][b] for b in bins])
    return dict(u=u, i=i, y=r[order] - mean, G=G, group=group.astype(np.int32)), meta


def synthetic(name):
    """构造循环稀疏矩阵，真解仅供验算。"""
    h = 16
    parts = name.split("-")
    a_case = parts[0] == "a"
    n = int(parts[2 if a_case else 1])
    if n < h or n % (4 if a_case else 2):
        raise ValueError("Invalid cycle size")
    m = n if a_case else 8 * n
    row = np.arange(m, dtype=np.int32)
    col = np.arange(n, dtype=np.int32)
    u = np.repeat(row, h)
    i = (u + np.tile(np.arange(h, dtype=np.int32), m)) % n
    tau = 1. - 2. * (col % 2)
    if a_case:
        _, mode, _, ratio = parts
        la = lb = h * float(ratio)
        if mode not in ("pos", "neg") or not (0 < la < np.inf):
            raise ValueError(name)
        positive = mode == "pos"
        scale = h / ((2 if positive else 1) * h + la)
        target = tau if positive else 1. - 2. * ((col // 2) % 2)
        G = np.column_stack((np.ones(n), tau))
        group = np.zeros(m, dtype=np.int32)
        y, bstar = target[i], scale * target
        astar = np.zeros((m, 2))
        if positive:
            astar[:, 1] = scale
        opt = la * scale / (2 * h)
    else:
        kind, _, k = parts
        k = int(k)
        if kind != "b" or k not in (1, 2, 4):
            raise ValueError(name)
        la, lb = h, 8 * h
        G = np.ones((n, 1))
        # 每组有两种符号，每种各有 n 个不同起点。组别由构造给定。
        group = row // (2 * n)
        s = 1. - 2. * ((row // n) % 2)
        c = np.where(group < k, 0.4, 0.2)
        v = 0.5 + (2. / k) * (group < k)
        astar, bstar = (-v * s * c)[:, None], -0.2 * tau
        y = (-(1 + v) * s * c)[u] - 0.4 * tau[i]
        opt = {1: 0.22625, 2: 0.19750, 4: 0.2}[k]
    residual = (astar[u] * G[i]).sum(axis=1) + bstar[i] - y
    reg = (la * np.sum(astar**2) + lb * np.sum(bstar**2)) / (2 * len(u))
    losses = (residual**2).reshape(1 if a_case else 4, -1).mean(axis=1) / 2
    assert np.isclose(reg + 0.5 * (losses.mean() + losses.max()), opt, rtol=0, atol=1e-12)
    return dict(u=u, i=i, y=y, G=G, group=group, la=la, lb=lb,
                opt=opt, astar=astar, bstar=bstar)


if __name__ == "__main__":
    ROOT.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        arrays, meta = movielens(name) if name in FILES else (synthetic(name), {})
        u, G, group = arrays["u"], arrays["G"], arrays["group"]
        assert np.all(u[:-1] <= u[1:]) and u[-1] + 1 == len(group)
        np.savez(ROOT / (name + ".npz"), **arrays)
        print(json.dumps(dict(dataset=name, m=len(group), n=len(G), d=G.shape[1], N=len(u),
                              users_by_group=np.bincount(group).tolist(),
                              ratings_by_group=np.bincount(group[u]).tolist(), **meta)), flush=True)
