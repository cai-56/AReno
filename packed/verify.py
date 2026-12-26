"""Validate pairings, worker records and analytic controls. Python 3.10+, standard library."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import struct
from collections import Counter
from pathlib import Path

from metrics import MIB, RAW, gradient, margin, read, split_zeros, timing
from run import CORE, LAYOUTS, PATHS, bench_order

DATA = "17b76155a2cb8b43a83e73b83738fd4e5582a3d4943eeb358595d32648952d93"
ROUTES = {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}
PACKS = {"long": 1, "m1": 4, "m2": 2, "m4": 1, "uneven": 1}
SEEDS = (588, 589, 590)


def finite(x):
    if isinstance(x, (tuple, list)):
        return all(map(finite, x))
    if isinstance(x, dict):
        return finite(list(x.values()))
    return not isinstance(x, float) or math.isfinite(x)


def sha(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def common(meta, mode, path, layout, seed):
    assert meta["mode"] == mode and meta["path"] == path and meta["layout"] == layout and meta["seed"] == seed
    assert meta["route"] == ROUTES.get(path, "packed_next_token_logprobs")
    assert meta["packs"] == PACKS[layout] and meta["mini_bs"] * meta["packs"] == (1 if layout == "long" else 4)
    assert meta["data"] == DATA and meta["torch"] == "2.9.1+cu128"
    if layout == "uneven":
        ranges = [(510, 1), (1000, 7), (1046, 49), (1536, 64)]
    elif layout == "long":
        ranges = [(4095, 64)]
    else:
        ranges = [(1023, 64)] * 4
    mask = []
    start = 0
    for n, k in ranges:
        mask.extend([start + n - 1] if k == 1 else [start + n - 64 + i * 63 // (k - 1) for i in range(k)])
        start += n
    assert meta["mask"] == sha(mask) and meta["targets"] == len(mask)


def step(s, path, layout, i, *, measured=True):
    assert s["step"] == s["version"] == i
    assert s["calls"] == PACKS[layout] and s["tied"] == int(path.startswith("701"))
    assert s["loss"] > 0 and s["grad_norm"] > 0 and re.fullmatch("[0-9a-f]{64}", s["inputs"])
    if measured:
        assert 0 < s["allocated"] <= s["reserved"] <= 12227 * MIB


def families(raw, kind):
    for path in CORE:
        yield path, read(raw, kind, path)
    yield "707", read(raw, "peer", kind)


def check_margin(raw):
    reference = {}
    for path, rows in families(raw, "margin"):
        keys = set()
        for s in rows:
            key = s["dtype"], s["width"], s["gap"], s["column"]
            assert s["path"] == path and key not in keys
            keys.add(key)
            _, v, gap, col = key
            assert v in (32768, 65536, 151936) and col in (0, 8192, v - 1)
            assert key[0] in ("bfloat16", "float32") and 12 <= gap <= 25 and type(gap) is int
            tail = math.exp(-gap) * (v - 1)
            y = -math.log1p(tail)
            target = -tail / (64 * (1 + tail))
            assert math.isclose(s["logp"][2], y) and math.isclose(s["target"][2], target)
            assert math.isclose(s["dx"][2], abs(target * gap), rel_tol=1e-8)
            assert math.isclose(s["dw"][2], abs(target) * math.sqrt(v / (v - 1)), rel_tol=1e-8)
            for k in ("dx", "dw"):
                observed, delta, ideal, a, b = s[k]
                assert min(observed, delta, ideal, a, b) >= 0
                assert abs(a - b) <= delta + 1e-11 and delta <= a + b + 1e-11
            assert abs(s["target"][0] - s["target"][1]) <= s["dw"][1] + 1e-11
            ref = (s["logp"][0], s["target"][0], *(s[k][j] for k in ("dx", "dw") for j in (0, 2, 3)))
            assert ref == reference.setdefault(key, ref)
        assert len(keys) == 252 and finite(rows)
    print(f"{(len(CORE) + 1) * len(reference)} single-row probes with common materialized and analytic controls")


def check_spot(raw):
    from decimal import Decimal, localcontext

    def key(v):
        return v["dtype"], v["width"], v["gap"], v["column"]

    count = 0
    for (path, original), (other, records) in zip(families(raw, "margin"), families(raw, "spot"), strict=True):
        assert path == other
        rows = {key(v): v for v in original}
        assert len(records) == len(set(map(key, records))) == 12 and finite(records)
        for s in records:
            ref = rows[key(s)]
            assert s["path"] == path and (s["width"], s["gap"]) in ((32768, 20), (151936, 25))
            with localcontext() as ctx:
                ctx.prec = 64
                tail = Decimal(s["width"] - 1) * (-Decimal(s["gap"])).exp()
                target = -tail / (64 * (1 + tail))
            assert math.isclose(float(target), s["exact_target"], rel_tol=1e-15)
            assert math.isclose(ref["target"][2], s["exact_target"], rel_tol=1e-14)
            assert math.isclose(ref["logp"][2], s["exact_logp"], rel_tol=1e-14)
            assert s["actual_target"] == ref["target"][1]
            for k in ("dx", "dw"):
                assert math.isclose(s[k + "_ref_l2"], ref[k][0], rel_tol=1e-7)
                assert math.isclose(s[k + "_abs_l2"], ref[k][1], rel_tol=1e-7)
            test = margin(ref)
            assert s["passed"] == (test["logp_ok"] and test["grad_ok"])
            count += 1
    print(f"{count} last-channel reproductions with the PR audit and independent decimal target values")


def check_audit(raw):
    (test,) = read(raw, "oracle-test")
    assert test == dict(rows=138, precisions=[32, 64], width=151936, sites=10, max_score=0, max_gradient=0)
    names = None
    weights, inputs = {}, {}
    count = 0
    for seed in SEEDS:
        for layout in LAYOUTS:
            oracle = None
            for path in ("oracle", "double", *(PATHS if seed == SEEDS[0] else CORE)):
                meta, s = read(raw, "audit", layout, path, seed)
                assert finite((meta, s))
                common(meta, "audit", path, layout, seed)
                step(s, path, layout, 1, measured=False)
                family = layout if layout in ("long", "uneven") else "matched"
                assert s["inputs"] == inputs.setdefault(family, s["inputs"])
                stamp = s["stamp"]
                assert stamp["before"] == weights.setdefault(seed, stamp["before"])
                assert all(re.fullmatch("[0-9a-f]{64}", x) for x in stamp.values())
                assert stamp["upstream"] == s["reference"]["upstream"]
                assert len(s["norms"]) == 392 and all(min(pair) >= 0 for pair in s["norms"])
                assert math.isclose(s["loss"], s["selected_loss"], abs_tol=2e-6, rel_tol=2e-6)
                assert 0 <= s["active_max"] <= s["max_logp"] and 0 <= s["max_scaled"] <= 100 * s["max_logp"] + 1e-5
                if path == "oracle":
                    assert len(set(s["names"])) == 392 and sorted(s["names"]) == s["names"]
                    names = names or s["names"]
                    assert s["names"] == names
                    oracle = s
                    if layout in ("m2", "m4"):
                        assert s["reference"] == read(raw, "audit", "m1", "oracle", seed)[1]["stamp"]
                    else:
                        assert s["reference"] == stamp and gradient(s["norms"])["absolute"] == s["max_logp"] == 0
                else:
                    assert s["reference"] == oracle["stamp"] and s["reference_loss"] == oracle["selected_loss"]
                    assert math.isclose(gradient(s["norms"])["reference_norm"], oracle["grad_norm"], rel_tol=1e-4)
                    if stamp["gradients"] == oracle["stamp"]["gradients"]:
                        assert gradient(s["norms"])["absolute"] == 0
                    if stamp["scores"] == oracle["stamp"]["scores"]:
                        assert s["max_logp"] == 0
                    if path == "double":
                        other = s
                        continue
                    extra = s["double"]
                    assert extra["stamp"] == stamp and extra["reference"] == other["stamp"]
                    assert extra["reference_loss"] == other["selected_loss"]
                    assert len(extra["norms"]) == 392 and all(min(pair) >= 0 for pair in extra["norms"])
                    assert math.isclose(gradient(extra["norms"])["reference_norm"], other["grad_norm"], rel_tol=1e-4)
                    count += 1
    assert len(set(weights.values())) == 3 and len(set(inputs.values())) == 3
    print(f"{count} same-layout comparisons, {count * len(names)} pre-clip parameter tensors")
    return inputs


def check_inputs(raw, first, batches):
    rows = read(raw, "inputs")
    assert len(rows) == 14 and finite(rows)
    for s in rows:
        k = s["layout"]
        stepno = s["step"]
        layout = "m4" if k == "grouped" else k
        assert s["inputs"] == (batches[stepno] if k == "grouped" else first[k])
        assert s["count"] == (4095 if k == "long" else 4092)
        info = read(raw, "audit", layout, "oracle", 588)[0]
        assert info["mask"] == s["mask"] and info["targets"] == s["targets"]
    assert [s["step"] for s in rows[:12]] == list(range(1, 13))
    assert [s["layout"] for s in rows] == ["grouped"] * 12 + ["long", "uneven"]
    print("CPU target order, masks and token fingerprints matched the CUDA runs")


def check_benchmark(raw, first):
    plan = list(bench_order())
    assert len(set(plan)) == len(plan) == 108
    rounds = [[(k, path) for r, k, path in plan if r == i] for i in range(1, 7)]
    assert all(rounds[i] == rounds[i + 1][::-1] for i in (0, 2, 4))
    orders = [tuple(dict.fromkeys(k for k, _ in row)) for row in rounds]
    assert set(orders) == set(itertools.permutations(("m1", "m2", "m4")))
    for k in ("m1", "m2", "m4"):
        table = [[p for r, a, p in plan if k == a and r == i] for i in range(1, 7)]
        assert all(set(order) == set(PATHS) for order in zip(*table, strict=True))
        pairs = Counter(pair for row in table for pair in zip(row[:-1], row[1:], strict=True))
        assert len(pairs) == 30 and set(pairs.values()) == {1}
    inputs = {1: first}
    prev = -math.inf
    flagged = 0
    separate = 0
    for peer, r, layout, path in [*((False, *key) for key in plan), *followup_order()]:
        key = ("peer", "benchmark") if peer else ("benchmark", layout)
        rows = read(raw, *key, path, r)
        assert finite(rows)
        meta, *steps, trace = rows
        common(meta, "benchmark", path, layout, 588)
        assert len(steps) == 12 and trace["start"][1] <= 1024 and trace["start"][2] <= 15
        assert steps[0]["start"] >= trace["start"][0] >= prev
        stamp = trace["start"][0]
        for sample in trace["samples"]:
            assert sample[0] >= stamp
            stamp = sample[0]
        for i, s in enumerate(steps, 1):
            step(s, path, layout, i)
            assert 0 < s["worker_s"] <= s["wall_s"]
            if i > 1:
                assert s["start"] > steps[i - 2]["start"]
            # Epoch timestamps can shift relative to perf_counter. Surface any
            # warmup discrepancy and require disjoint intervals for timed calls.
            if s["start"] < prev:
                print(f"Clock discrepancy before step {i} in {key} {path} pair {r}: {s['start'] - prev:.6f} s")
                assert i in (2, 3), "Clock discrepancy inside the measurement window"
            prev = s["start"] + s["wall_s"]
            assert s["inputs"] == inputs.setdefault(i, s["inputs"])
        t = timing(raw, layout, path, r, peer=peer)
        assert t["wall"] > 0 and t["start"] == steps[2]["start"]
        if peer:
            separate += t["flagged"]
        else:
            flagged += t["flagged"]
    assert len(set(inputs.values())) == 12
    print(f"108 order-balanced public Trainer trials, 1080 timed updates, {flagged} flagged trials retained")
    print(f"8 separate Trainer trials at 35b20f3, 80 timed updates, {separate} flagged trials retained")
    return inputs


def followup_order():
    for r in range(1, 5):
        for path in ("707off", "707") if r % 2 else ("707", "707off"):
            yield True, r, "m4", path


def check_budget(raw, inputs):
    series = [
        (layout, path, ("budget", layout, path, 588)) for layout, path in itertools.product(("m1", "m2", "m4"), PATHS)
    ]
    series.extend(("m4", path, ("peer", "budget", path, 0)) for path in ("707off", "707"))
    for layout, path, key in series:
        meta, *steps = read(raw, *key)
        common(meta, "budget", path, layout, 588)
        assert finite((meta, steps)) and meta["budget"] == 6 * 2**30
        assert abs(meta["total"] * meta["fraction"] - meta["budget"]) < 1024
        assert 1 <= len(steps) <= 12 and (len(steps) == 12 or steps[-1]["oom"])
        for i, s in enumerate(steps, 1):
            assert s["step"] == i and inputs[i] == s["inputs"] and s["reserved"] <= meta["budget"]
            if s["oom"]:
                assert i == len(steps) and s["num_ooms"] >= 1
            else:
                step(s, path, layout, i)
    print("18 original and two follow-up constrained worker trials, including any allocation failures")


def check_floor(raw):
    for seed in SEEDS:
        rows = read(raw, "rounding", seed)
        assert [r["source"] for r in rows] == ["m1", "m2"] and finite(rows)
        grouped = read(raw, "audit", "m4", "oracle", seed)[1]
        for r in rows:
            initial = read(raw, "audit", r["source"], "oracle", seed)[1]
            assert r["seed"] == seed and r["entries"] == 5046272
            assert r["grouped"] == grouped["stamp"]["gradients"]
            assert r["accumulated"] == initial["stamp"]["gradients"]
            assert r["max_logp"] >= 0
            if r["max_logp"] == 0:
                assert grouped["stamp"]["scores"] == initial["stamp"]["scores"]
            assert 0 <= r["not_bf16"] <= r["active"] <= r["entries"]
            assert r["not_bf16"] <= r["different"] <= r["entries"]
            assert r["entries"] - r["different"] <= r["nearest"] <= r["entries"]
            assert 0 <= r["floor2"] <= r["actual2"] and r["norm2"] > 0
            assert math.isclose(math.sqrt(r["norm2"]), initial["grad_norm"], rel_tol=1e-4)
            if r["source"] == "m1":
                actual = gradient(grouped["norms"])
                assert math.isclose(actual["absolute"] ** 2, r["actual2"], rel_tol=1e-9)
                assert math.isclose(actual["reference_norm"] ** 2, r["norm2"], rel_tol=1e-9)
    print(f"{2 * len(SEEDS)} BF16 representability bounds tied to the original gradient digests")


def check_port(raw):
    routes = ("revised", "701", "707")
    pairs, count = set(), 0
    for writer in routes:
        layout = "m1" if writer == "revised" else "m4"
        final = read(raw, "budget", layout, writer, 588)[-1]
        if final["oom"]:
            continue
        saved = final["saved"]
        assert re.fullmatch("[a-f0-9]{64}", saved)
        for reader in routes:
            (r,) = read(raw, "port", writer, reader)
            assert finite(r) and (r["writer"], r["reader"]) == (writer, reader)
            assert r["seed"] == 588 and r["route"] == ROUTES.get(reader, "packed_next_token_logprobs")
            assert r["tied"] == int(reader == "701") and r["step"] == 1
            assert r["loss"] > 0 and r["grad_norm"] > 0 and 1 <= len(r["logp"]) <= 8
            assert all(re.fullmatch("[0-9a-f]{64}", r[k]) for k in ("inputs", "prompt", "greedy", "updated"))
            assert r["loaded"] == saved and r["updated"] != saved
            pairs.add((r["inputs"], r["prompt"]))
            count += 1
    assert len(pairs) <= 1
    print(f"{count} LoRA readbacks and successful fresh-optimizer updates")
    return count


def bf16(x):
    bits = struct.unpack("<I", struct.pack("<f", x))[0]
    high, low = divmod(bits, 65536)
    rounded = high + int(low > 32768 or (low == 32768 and high % 2))
    return struct.unpack("<f", struct.pack("<I", rounded << 16))[0]


def check_extra(raw):
    two = {}
    for path in ("base", "revised"):
        rows = read(raw, "two", path)
        assert finite(rows) and [r["denominator"] for r in rows] == [128, 121]
        assert rows[0]["logp"] == rows[1]["logp"] and rows[0]["ref_logp"] == rows[1]["ref_logp"]
        for r in rows:
            assert len(r["actual"]) == len(r["reference"]) == 2
            assert r["reference"][0] < 0 < r["reference"][1]
            assert r["reference"] == two.setdefault(r["denominator"], r["reference"])
    for seed in SEEDS:
        (s,) = read(raw, "cause", seed)
        assert s["seed"] == seed and finite(s) and s["checked"] is True
        _, original = read(raw, "audit", "uneven", "base", seed)
        for key in ("before", "scores", "upstream"):
            assert s[key] == original["stamp"][key]
        for key in ("inputs", "loss", "grad_norm"):
            assert s[key] == original[key]
        cases = s["results"]
        assert set(cases) == {"oracle", "base", "erased", "targets", "others", "residual"}
        assert cases["oracle"]["gradients"] == original["reference"]["gradients"]
        assert cases["base"]["gradients"] == original["stamp"]["gradients"]
        assert cases["base"]["norms"] == original["norms"]
        assert gradient(cases["oracle"]["norms"])["absolute"] == 0
        assert [r["k"] for r in s["trials"]] == [64, 120, 121, 122, 127, 128, 129, 256]
        data = s["details"]
        for p, x in zip(data["probability"], data["logp"], strict=True):
            assert math.isclose(p, math.exp(x), rel_tol=3e-7, abs_tol=2e-38)
        for r in s["trials"]:
            _, zeros = split_zeros(r["k"], data["probability"])
            assert zeros == r["zeros"] and r["ref_zeros"] == sorted(set(r["ref_zeros"]))
            assert set(r["ref_zeros"]) <= set(range(121))
            assert len(set(zeros) - set(r["ref_zeros"])) == r["lost"]
            assert len(r["ref_zeros"]) + r["ref_nonzero"] == 121
            assert 0 <= r["lost"] <= r["ref_nonzero"] <= 121 and r["reference"] > 0
            assert r["target_count"] >= r["lost"] and r["other"] >= 0 and r["target"] >= 0
        natural = s["trials"][2]
        assert all(len(xs) == 121 for xs in data.values())
        assert math.isclose(-math.fsum(data["logp"]) / 121, s["loss"], rel_tol=2e-6)
        assert math.isclose(-math.fsum(data["ref_logp"]) / 121, original["reference_loss"], rel_tol=2e-6)
        expected, original_target = data["expected"], data["actual"]
        # Reconstruct both casting orders from the stored FP32 probabilities.
        u = struct.unpack("<f", struct.pack("<f", 1 / 121))[0]
        for p, a, b in zip(data["probability"], original_target, data["residual"], strict=True):
            assert bf16(bf16(u * p) - bf16(u)) == a
            delta = struct.unpack("<f", struct.pack("<f", p - 1))[0]
            assert bf16(delta * u) == b
        pairs = list(zip(expected, original_target, strict=True))
        assert natural["zeros"] == [i for i, v in enumerate(original_target) if v == 0]
        assert natural["ref_zeros"] == [i for i, v in enumerate(expected) if v == 0]
        assert natural["ref_nonzero"] == sum(a != 0 for a, _ in pairs)
        assert natural["lost"] == sum(a != 0 and b == 0 for a, b in pairs)
        targets = dict(
            oracle=expected,
            base=original_target,
            others=original_target,
            targets=expected,
            residual=data["residual"],
            erased=[b or a for a, b in pairs],
        )
        for name, r in cases.items():
            assert len(r["norms"]) == 392 and all(min(p) >= 0 for p in r["norms"])
            assert [p[0] for p in r["norms"]] == [p[0] for p in original["norms"]]
            assert re.fullmatch("[0-9a-f]{64}", r["gradients"])
            assert math.isclose(math.dist(targets[name], expected), r["target"], rel_tol=1e-10)
            assert sum(x != y for x, y in zip(targets[name], expected, strict=True)) == r["target_count"]
            for key in ("other", "other_count"):
                assert r[key] == (0 if name in ("oracle", "others") else natural[key])
        assert natural["target"] == cases["base"]["target"]
    print("Two-logit controls and three retained graphs matched the independent first-update records")


def check_integration(raw):
    refs = {}
    for path in ("oracle", "double"):
        meta, s = read(raw, "peer", "audit", path)
        common(meta, "audit", path, "uneven", 588)
        step(s, path, "uneven", 1, measured=False)
        previous = read(raw, "audit", "uneven", path, 588)[1]
        assert finite(s) and previous["inputs"] == s["inputs"]
        assert previous["stamp"] == s["stamp"] and s["reference"] == refs.get("oracle", s)["stamp"]
        refs[path] = s
    for src, path in itertools.product(("patched", "joint"), ("707off", "707")):
        meta, s = read(raw, "peer", "audit", src, path)
        common(meta, "audit", path, "uneven", 588)
        step(s, path, "uneven", 1, measured=False)
        assert finite(s) and s["inputs"] == refs["oracle"]["inputs"]
        assert math.isclose(s["loss"], s["selected_loss"], abs_tol=2e-6, rel_tol=2e-6)
        for k, row in (("oracle", s), ("double", s["double"])):
            ref = refs[k]
            assert row["reference"] == ref["stamp"] and row["stamp"] == s["stamp"]
            assert row["reference_loss"] == ref["selected_loss"]
            for key in ("before", "upstream"):
                assert s["stamp"][key] == ref["stamp"][key]
            assert len(row["norms"]) == 392 and all(min(pair) >= 0 for pair in row["norms"])
            norm = gradient(row["norms"])
            assert math.isclose(norm["reference_norm"], ref["grad_norm"], rel_tol=1e-4)
            if s["stamp"]["scores"] == ref["stamp"]["scores"]:
                assert row["max_logp"] == 0
            if s["stamp"]["gradients"] == ref["stamp"]["gradients"]:
                assert norm["absolute"] == 0
    print("Two fresh references and four switch checks on the 121-target update")


def manifest(here):
    found = {}
    for line in (here / "SHA256SUMS").read_text().splitlines():
        sha256, path = line.split("  ", 1)
        assert path not in found and re.fullmatch("[a-f0-9]{64}", sha256)
        found[path] = sha256
    actual = {
        f.relative_to(here).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in here.rglob("*")
        if f.is_file() and f.name != "SHA256SUMS" and "__pycache__" not in f.parts
    }
    bad = sorted(name for name in set(actual) | set(found) if actual.get(name) != found.get(name))
    assert not bad, f"Mismatched or unlisted files {bad}"
    print(f"{len(actual)} checked files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, help="Check a local rerun instead of the archived data")
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    root = args.raw or RAW
    if not args.raw:
        manifest(RAW.parent)
    check_margin(root)
    check_spot(root)
    first = check_audit(root)
    batches = check_benchmark(root, first["matched"])
    check_budget(root, batches)
    check_inputs(root, first, batches)
    check_floor(root)
    check_extra(root)
    ports = check_port(root)
    from peer_report import check_controls

    check_controls(root, finite)
    check_integration(root)
    assert len(list(root.glob("*.jsonl"))) == 4 + 4 + 1 + 1 + 100 + 108 + 18 + 3 + 5 + ports + 30
    if not args.raw:
        import contextlib
        import io

        from plot import draw
        from tables import TITLE, accuracy, budget, diagnosis, margins, training

        summary = io.StringIO()
        with contextlib.redirect_stdout(summary):
            print(TITLE)
            for fn in (training, budget, accuracy, diagnosis, margins):
                fn(root)
        assert summary.getvalue() == (root.parent / "tables.md").read_text(encoding="utf-8")
        picture = io.StringIO()
        with contextlib.redirect_stdout(picture):
            draw(root)
        assert picture.getvalue() == (root.parent / "choices.svg").read_text(encoding="utf-8")
        from peer_report import report

        followup = io.StringIO()
        with contextlib.redirect_stdout(followup):
            report(root)
        assert followup.getvalue() == (root.parent / "crosscheck.md").read_text(encoding="utf-8")
        print("All decision tables, the cross-check and the figure reproduce exactly")
