"""Read the raw records without importing Torch or accessing the network."""

from __future__ import annotations

import json
import math
import statistics
import struct
from pathlib import Path

MIB = 2**20
RAW = Path(__file__).resolve().parent / "raw"


def read(raw, *parts):
    name = "-".join(map(str, parts)) + ".jsonl"
    return [json.loads(row) for row in (raw / name).read_text(encoding="utf-8").splitlines()]


def ratio(delta, ref):
    if ref == 0:
        return 0.0 if delta == 0 else math.inf
    return delta / ref


def relative(pair):
    return ratio(pair[1], pair[0])


def gradient(norms):
    a = math.sqrt(math.fsum(x * x for x, _ in norms))
    b = math.sqrt(math.fsum(x * x for _, x in norms))
    errors = [relative(p) for p in norms]
    i = max(range(len(errors)), key=errors.__getitem__)
    return dict(
        global_error=ratio(b, a),
        absolute=b,
        reference_norm=a,
        worst=errors[i],
        index=i,
        local_absolute=norms[i][1],
        local_norm=norms[i][0],
        over=sum(e > 0.02 for e in errors),
        zero=sum(a == 0 for a, _ in norms),
        nonzero_on_zero=sum(a == 0 and b != 0 for a, b in norms),
    )


def probe(raw, layout, path, seed):
    meta, row = read(raw, "audit", layout, path, seed)
    return {**meta, **row, **gradient(row["norms"])}


def margin(row):
    r, v, _ = row["logp"]
    fp32 = row["dtype"] == "float32"
    tol = 1e-5 if fp32 else 1e-2
    limit = 1e-4 if fp32 else 2e-2
    dx, dw = (relative(row[key]) for key in ("dx", "dw"))
    return dict(
        **row,
        logp_error=abs(v - r),
        logp_ok=abs(v - r) <= tol * (1 + abs(r)),
        dx_error=dx,
        dw_error=dw,
        grad_ok=max(dx, dw) <= limit,
        ref_ideal=ratio(row["dw"][3], row["dw"][2]),
        got_ideal=ratio(row["dw"][4], row["dw"][2]),
    )


def timing(raw, layout, path, repeat, *, peer=False):
    key = ("peer", "benchmark") if peer else ("benchmark", layout)
    meta, *steps, telemetry = read(raw, *key, path, repeat)
    assert meta["layout"] == layout and meta["path"] == path
    measured = steps[2:]
    start = measured[0]["start"]
    stop = measured[-1]["start"] + measured[-1]["wall_s"]
    samples = [s for s in telemetry["samples"] if start <= s[0] <= stop]
    points = [start, *(s[0] for s in samples), stop]
    reserved = max(s["reserved"] for s in measured)
    excess = max((s[1] for s in samples), default=math.inf) - reserved / MIB
    return dict(
        **meta,
        repeat=repeat,
        start=start,
        stop=stop,
        flagged=excess > 1536,
        samples=len(samples),
        gap_s=max(b - a for a, b in zip(points[:-1], points[1:], strict=True)),
        excess=excess,
        wall=sum(s["wall_s"] for s in measured),
        worker=sum(s["worker_s"] for s in measured),
        allocated=max(s["allocated"] for s in measured) / MIB,
        reserved=reserved / MIB,
        steps=steps,
    )


def rates(trials):
    total = sum(s["wall"] for s in trials)
    return dict(
        step_ms=100 * total / len(trials),
        tps=40960 * len(trials) / total,
        allocated=max(s["allocated"] for s in trials),
        reserved=max(s["reserved"] for s in trials),
        flagged=sum(s["flagged"] for s in trials),
    )


def paired(control, treatment):
    pairs = list(zip(control, treatment, strict=True))
    assert all(a["repeat"] == b["repeat"] for a, b in pairs)
    changes = [100 * (a["wall"] / b["wall"] - 1) for a, b in pairs]
    clean = [x for x, (a, b) in zip(changes, pairs, strict=True) if not a["flagged"] and not b["flagged"]]
    savings = [a["allocated"] - b["allocated"] for a, b in pairs]

    def pooled(both):
        return 100 * (sum(a["wall"] for a, _ in both) / sum(b["wall"] for _, b in both) - 1)

    omitted = [pooled(pairs[:i] + pairs[i + 1 :]) for i in range(len(pairs))] if len(pairs) > 1 else []
    return dict(
        median=statistics.median(changes),
        pooled=pooled(pairs),
        clean=statistics.median(clean) if clean else None,
        count=len(clean),
        wins=sum(x > 0 for x in changes),
        savings=savings,
        changes=changes,
        omit=omitted,
    )


def split_zeros(k, probabilities):
    """Predict all zero target gradients from the two BF16 addends, including midpoint ties."""

    def bits(x):
        return struct.unpack(">I", struct.pack(">f", x))[0]

    def value(b):
        return struct.unpack(">f", struct.pack(">I", b))[0]

    u = value(bits(1 / k))
    high, low = divmod(bits(u), 65536)
    index = high + int(low > 32768 or (low == 32768 and high % 2))
    q = value(index << 16)
    previous = value((index - 1) << 16)
    midpoint = (q + previous) / 2
    zeros = []
    for i, p in enumerate(probabilities):
        assert 0 <= p <= 1 and p == value(bits(p))
        product = value(bits(p * u))
        if product > midpoint or (product == midpoint and index % 2 == 0):
            zeros.append(i)
    return midpoint / u, zeros
