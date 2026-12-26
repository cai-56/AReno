"""Offline tables and consistency checks for the follow-up to #707."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import Counter
from itertools import product
from pathlib import Path

from metrics import MIB, RAW, gradient, margin, paired, rates, read, relative, timing
from peer import NEW, OLD, SHIFT, SWITCH, TILED
from run import EVIDENCE
from tables import headline, interval, line, link, table

TYPES = {"torch.float32": "FP32", "torch.bfloat16": "BF16"}
LABEL = {"old": OLD[:7], "new": NEW[:7], "base": "original", "revised": "#737"}
OFFSETS = (0, 32, -32)
TARGETS = (128, 0)
OLD_RAW = EVIDENCE / "raw"


def shifted(raw, route):
    records = read(raw, "peer", "shift", route)
    groups = {key: [] for key in product(TARGETS, OFFSETS)}
    for r in records:
        groups[r["target"], r["shift"]].append(r)
    return groups


def shift_pass(r):
    a, b = r["logp"]
    return abs(a - b) <= 1e-5 * (1 + abs(a)) and max(relative(r[k]) for k in ("dx", "dw")) <= 1e-4


def check_shifts(raw, finite):
    reference = {}
    for route in SHIFT:
        for (target, offset), rows in shifted(raw, route).items():
            assert finite(rows) and [x["trial"] for x in rows] == list(range(1, 11))
            for r in rows:
                assert r["route"] == route and r["runner"] == (127 if target == 128 else 128)
                obs = tuple(r[k][0] for k in ("logp", "target_dw", "dw", "dx"))
                assert obs == reference.setdefault((target, offset), obs)
                assert obs[0] < 0 < obs[1] <= obs[2] and obs[3] > 0
                assert abs(r["target_dw"][1] - obs[1]) <= r["dw"][1] + 1e-18 and r["dx"][1] >= 0
    print("420 FP32 calls at two tile placements and three shifts with matching references")


def check_errors(row):
    fp32 = row["dtype"] == "torch.float32"
    tol, limit = (1e-5, 1e-4) if fp32 else (1e-2, 2e-2)
    ok = row["loss_max_abs"] <= tol * (1 + abs(row["reference_loss"]))
    for k, excluded in (("dx", "head_only"), ("dw", "frozen")):
        if row.get("case") == excluded:
            assert k + "_ref_l2" not in row
            continue
        ref, err, rel = (row[k + suffix] for suffix in ("_ref_l2", "_abs_l2", "_rel_l2"))
        assert min(ref, err) >= 0 and rel == (err / ref if ref else None)
        ok &= err <= limit * ref
    # A max below atol is sufficient. A larger max on a batch needs the original elementwise check.
    if "gap" in row or row["case"] in ("centered", "shifted"):
        ok &= row["logp_max_abs"] <= tol * (1 + abs(row["reference_loss"]))
        assert row["passed"] == ok
    elif row["logp_max_abs"] <= tol:
        assert row["passed"] == ok
    elif not ok:
        assert not row["passed"]


def check_projection(head, shapes, sweep):
    meta, *cases = head
    assert meta["scorer"] == TILED and meta["seed"] == 588
    expected = ["masked", "head_only", "odd", "frozen", "tied", "centered", "shifted"]
    expected += [[4096, 1024, v] for v in (32768, 65536)]
    assert [(r["dtype"], r["case"]) for r in cases] == list(product(TYPES, expected))
    for r in cases:
        check_errors(r)
        if "baseline" in r:
            for path in ("baseline", "candidate"):
                sample = r[path]
                assert len(sample["ms"]) == 10 and min(sample["ms"]) > 0
                assert 0 < sample["extra"] <= sample["allocated"] <= sample["reserved"]
            dense = 4096 * r["case"][2] * (4 if r["dtype"] == "torch.float32" else 2)
            assert r["memory_passed"] == (r["candidate"]["extra"] < min(dense, r["baseline"]["extra"]))
    assert [(r["dtype"], r["vocab"], r["scorer"]) for r in shapes] == list(
        product(TYPES, (32768, 65536), ("materialized", TILED))
    )
    for r in shapes:
        assert r["observed"] > 0 and bool(r["at_least_dense"]) == (r["scorer"] == "materialized")
        largest = r["largest"]
        assert largest["bytes"] == math.prod(largest["shape"]) * (4 if largest["dtype"] == "torch.float32" else 2)
    assert [(r["dtype"], r["gap"], r["offset"]) for r in sweep] == list(
        product(TYPES, range(4, 17, 2), (0, 4, 8, 16, 32, 64))
    )
    for r in sweep:
        check_errors(r)
        tail = math.exp(-r["gap"]) + 127 * math.exp(-32)
        for key in ("reference_vs_analytic", "candidate_vs_analytic"):
            assert math.isclose(r[key]["true_target_grad"], tail / (1 + tail), rel_tol=1e-14)
            assert abs(r[key]["target_grad"] - r["reference_vs_analytic"]["target_grad"]) <= r["dw_abs_l2"] + 1e-13


def check_controls(raw, finite):
    check_shifts(raw, finite)
    tests = read(raw, "peer", "tests")
    assert len(tests) == len({r["test"] for r in tests}) == 33
    assert sum(r["test"].startswith("test_cce_fp32_small_target_residual[") for r in tests) == 6
    assert all(r["outcome"] in ("passed", "failed", "skipped") for r in tests)
    joint = read(raw, "peer", "joint", "tests")
    reports = Counter(r["test"] for r in joint)
    # pytest 9 emits a call report for each unittest subTest as well as its parent.
    assert len(reports) == 51
    assert {name: n for name, n in reports.items() if n != 1} == {
        "test_many_small_logits_match_native_row_reduction": 3,
        "test_shifted_confident_target_preserves_projection_gradients": 3,
    }
    assert {r["test"] for r in tests} <= {r["test"] for r in joint}
    assert all(r["outcome"] in ("passed", "failed", "skipped") for r in joint)
    groups = [read(raw, "peer", part) for part in ("head", "shapes", "sweep")]
    assert finite(groups)
    check_projection(*groups)
    print("Updated #707 tests", dict(Counter(r["outcome"] for r in tests)), "and 18 + 8 + 84 records checked")


def shifts(raw):
    headline(
        "129 logits across two tiles",
        "One FP32 hidden value x = 1, upstream +1. The target, runner-up and 127 other weights are "
        "s, s − 12 and s − 32. The runner-up is 127 for target 128 and 128 for target 0. "
        "The same device materializes linear(x, W), FP32 log-softmax and selection. "
        "Maxima cover all ten calls per cell. With a single target the absolute loss and logp errors coincide.",
    )
    data = {k: shifted(raw, k) for k in SHIFT}
    table("Target", "s", "Path", "Target dW", "Δlogp", "dW abs / rel L2", "dX abs / rel L2", "Passed")
    for target, shift in product(TARGETS, OFFSETS):
        for path in ("old", "new", "base", "revised") if target == 128 else ("old", "new"):
            rows = data[path][target, shift]
            line(
                target,
                f"{shift:+d}" if shift else 0,
                link(LABEL[path], "peer", "shift", path),
                span([r["target_dw"][1] for r in rows]),
                f"{max(abs(r['logp'][0] - r['logp'][1]) for r in rows):.3g}",
                *(f"{max(r[k][1] for r in rows):.3g} / {max(relative(r[k]) for r in rows):.6g}" for k in ("dw", "dx")),
                f"{sum(map(shift_pass, rows))}/10",
            )
    tail = math.exp(-12) + 127 * math.exp(-32)
    ref = [rows[0]["target_dw"][0] for rows in data["new"].values()]
    print(
        f"\nThe FP32 target dW was {span(ref)}. Its real-arithmetic value is t / (1 + t) ≈ {tail / (1 + tail):.8g}, "
        "where t = exp(−12) + 127 exp(−32). The pass criterion uses the full dW and dX relative L2 ≤ 1e−4 "
        "against materialized PyTorch, with logp atol = rtol = 1e−5."
    )
    print()
    for path in ("oldoff", "newoff"):
        pairs = [(x, y) for k in data[path] for x, y in zip(data[path][k], data["base"][k], strict=True)]
        equal = sum(all(x[c] == y[c] for c in ("target_dw", "logp", "dw", "dx")) for x, y in pairs)
        print(
            f"* {link(LABEL[path[:-3]] + ' off', 'peer', 'shift', path)} matched the original "
            f"scorer’s four recorded metrics in {equal}/60 calls."
        )
    for path in ("base", "revised", "old", "new"):
        passed = sum(shift_pass(r) for rows in data[path].values() for r in rows)
        print(f"* {link(LABEL[path], 'peer', 'shift', path)} passed {passed}/60 calls across both targets.")


def span(values):
    ends = [f"{f(values):.8g}" for f in (min, max)]
    return ends[0] if ends[0] == ends[1] else " to ".join(ends)


def suite(raw, part, path):
    if path == "new":
        return read(raw, "peer", part)
    if part in ("spot", "margin"):
        return read(raw, part, "707")
    return read(OLD_RAW, part, "707")


def rows_for(raw, part, path, dtype):
    rows = [v for v in suite(raw, part, path) if v.get("dtype") in (dtype, dtype[6:])]
    if part == "margin":
        checks = [margin(v) for v in rows]
        return [(v["logp_ok"], v["grad_ok"], v["dw"][1], v["dw_error"], v["dx_error"]) for v in checks]
    return [
        (r["passed"], r["passed"], r.get("dw_abs_l2", 0), r.get("dw_rel_l2") or 0, r.get("dx_rel_l2") or 0)
        for r in rows
    ]


def wide(raw):
    tests = read(raw, "peer", "tests")
    focused = [r for r in tests if r["test"].startswith("test_cce_fp32_small_target_residual[")]
    headline(
        "Coverage beyond the reproducer",
        f"The updated checkout’s [CUDA and CPU CCE tests](raw/peer-tests.jsonl) passed "
        f"{sum(r['outcome'] == 'passed' for r in tests)}/{len(tests)}, including "
        f"{sum(r['outcome'] == 'passed' for r in focused)}/{len(focused)} new small-residual tests. "
        "The independent projection audit also includes masked, one-sided, tied and non-contiguous inputs. "
        "The [84-case sweep](../evidence/sweep.py) varies the gap and common shift at target 128. "
        "The [wide sweep](margin.py) varies vocabulary, gap and label with upstream −1/64. "
        "The [last-channel check](spot.py) repeats two of those cases at all three label positions.",
    )
    table(
        "Audit",
        "Dtype",
        "503e0af passed",
        "35b20f3 passed",
        "Fail → pass",
        "Pass → fail",
        "New max abs dW",
        "New max rel dW",
        "New max rel dX",
    )
    for part, name in (("head", "Projection"), ("sweep", "129 classes"), ("margin", "Wide"), ("spot", "Last channel")):
        fields = ("dtype", "case", "gap", "offset", "width", "column")

        def keys(path):
            return [tuple(r.get(k) for k in fields) for r in suite(raw, part, path)]

        assert keys("old") == keys("new")
        for dtype, tag in TYPES.items():
            old, new = (rows_for(raw, part, path, dtype) for path in ("old", "new"))
            a, b = ([v[0] and v[1] for v in rows] for rows in (old, new))
            counts = Counter(zip(a, b, strict=True))
            before = f"{sum(a)}/{len(a)}"
            after = f"{sum(b)}/{len(b)}"
            source = (
                link(before, part, "707")
                if part in ("margin", "spot")
                else f"[{before}](../evidence/raw/{part}-707.jsonl)"
            )
            line(
                name,
                tag,
                source,
                link(after, "peer", part),
                counts[False, True],
                counts[True, False],
                *(f"{max(v[i] for v in new):.4g}" for i in (2, 3, 4)),
            )
    print(
        "\nEach input counts once within its suite. Suites overlap. Absolute and relative maxima may occur "
        "on different rows. Relative L2 limits are 1e−4 for FP32 and 2% for BF16. The logp and loss "
        "absolute and relative tolerances are 1e−5 and 1e−2 respectively for the two precisions."
    )
    print("\nThe wide sweep also has a closed form. Counts below include both dX and dW in the gradient check.\n")
    table("Commit", "Dtype", "Logp misses", "Gradient misses", "dW closer to closed form among misses")
    for path, (dtype, tag) in product(("old", "new"), TYPES.items()):
        rows = [margin(v) for v in suite(raw, "margin", path) if v["dtype"] == dtype[6:]]
        bad = [v for v in rows if not v["grad_ok"]]
        better = sum(v["got_ideal"] < v["ref_ideal"] - 1e-10 for v in bad)
        line(
            LABEL[path],
            tag,
            sum(not v["logp_ok"] for v in rows),
            f"{len(bad)}/{len(rows)}",
            f"{better}/{len(bad)}" if bad else "–",
        )
    print(
        "\nThe last column requires an improvement in relative dW error above 1e−10. "
        "The [derivation and reference](PROTOCOL.md#output-head-only) are the same for both versions."
    )


def by_dtype(raw):
    headline(
        "The same shifted input in two dtypes",
        "The independent projection audit also uses target 128 with a +32 shift. "
        "Casting this input to BF16 preserves all its values exactly (x = 1, weights 0, 20 and 32). "
        "The references materialize in the respective projection dtype, then use FP32 log-softmax. "
        "These four cases already count toward the projection rows above. "
        "The small absolute errors matter here because the gradient norms are small.",
    )
    table("Commit", "Dtype", "Δlogp", "dW abs / ref L2", "dW rel L2", "dX abs / ref L2", "dX rel L2", "Passed")
    for revision, link_to in (("old", "../evidence/raw/head-707.jsonl"), ("new", "raw/peer-head.jsonl")):
        for dtype, label in TYPES.items():
            (row,) = [r for r in suite(raw, "head", revision) if r.get("case") == "shifted" and r["dtype"] == dtype]
            cells = []
            for k in ("dw", "dx"):
                cells.append(f"{row[k + '_abs_l2']:.5g} / {row[k + '_ref_l2']:.5g}")
                cells.append(f"{row[k + '_rel_l2']:.6g}")
            line(f"[{LABEL[revision]}]({link_to})", label, f"{row['logp_max_abs']:.5g}", *cells, row["passed"])
    print(
        "\nFor a quick reproduction after preparing the [checkouts and environment](PROTOCOL.md#environment), "
        "run the following from their parent directory. Change `pr707fix` to `pr707` for the previous version. "
        "This uses the [same comparator](../scripts/audit_projection.py) and needs no model weights.\n"
    )
    print("""```bash
NVIDIA_TF32_OVERRIDE=0 TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0 \\
PYTHONPATH="$PWD/pr707fix:$PWD/revised/scripts" python - <<'PY'
import torch
from audit_projection import compare, confidence_case
from areno.accel.cce import cut_logprobs

torch.set_float32_matmul_precision("highest")
for dtype in (torch.float32, torch.bfloat16):
    print(dtype, compare(confidence_case(32, dtype, "cuda"), cut_logprobs))
PY
```""")


def compatibility(raw):
    tests = read(raw, "peer", "joint", "tests")
    names = {r["test"] for r in tests}
    passed = len(names - {r["test"] for r in tests if r["outcome"] != "passed"})
    ok = sum(shift_pass(r) for rows in shifted(raw, "joint").values() for r in rows)
    headline(
        "Can both fixes run together?",
        "The [temporary worktree](peer-plan.md#compatibility-check) applies only the six #737 files "
        f"to 35b20f3. [Focused tests](raw/peer-joint-tests.jsonl) passed {passed}/{len(names)}. "
        f"The {len(tests)} reports include four dtype subtests from two "
        "[unittest methods](../tests/test_logprobs_cpu.py). Each parent counts once. "
        f"The [combined fallback](raw/peer-shift-joint.jsonl) passed {ok}/60 calls on the FP32 regression. "
        "On the BF16 uneven pack, 4096 tokens carry 121 supervised targets. One fresh update per route, "
        "seed 588. Input, initial weights and upstream gradients match across all four runs.",
    )
    ref = read(raw, "peer", "audit", "oracle")[1]
    table("Tree", "CCE", "Δloss", "Max Δlogp", "Global rel L2", "Worst tensor", "Abs / ref L2 at worst", "Over 2%")
    for (src, name), (path, switch) in product(
        (("patched", NEW[:7]), ("joint", NEW[:7] + " + #737")), zip(SWITCH, ("Off", "On"), strict=True)
    ):
        s = read(raw, "peer", "audit", src, path)[1]
        g = gradient(s["norms"])
        line(
            link(name, "peer", "audit", src, path),
            switch,
            f"{abs(s['loss'] - ref['loss']):.4g}",
            f"{s['max_logp']:.4g}",
            f"{g['global_error']:.4%}",
            f"{g['worst']:.4%}",
            f"{g['local_absolute']:.5g} / {g['local_norm']:.5g}" if g["worst"] else "–",
            f"{g['over']}/392",
        )
    on = [read(raw, "peer", "audit", src, "707")[1]["stamp"] for src in ("patched", "joint")]
    off = read(raw, "peer", "audit", "joint", "707off")[1]["stamp"]
    print(
        "\nThe [fresh materialized control](raw/peer-audit-oracle.jsonl) and "
        "[FP64 normalization check](raw/peer-audit-double.jsonl) reproduce their respective earlier reference "
        "digests. The table uses FP32 normalization. Each row compares the full pre-clip LoRA gradient and "
        "the individual tensors. Enabling CCE bypasses the dense fallback. "
        f"After applying #737 the CCE score and gradient digests "
        f"{'stayed unchanged' if on[0] == on[1] else 'changed'}. The combined fallback "
        f"{'matched' if off == ref['stamp'] else 'differed from'} the materialized digests."
    )


def allocation(raw):
    headline(
        "Output head only",
        "Updated checkout, 4096 × 1024, trainable W. Two warmups, ten synchronized forward/backward calls "
        "per scorer. The dense baseline here materializes FP32 log-softmax. Extra allocation subtracts "
        "the resident inputs. Times are medians in milliseconds. Each pair is reference / CCE.",
    )
    table("Dtype", "V", "Allocated MiB", "Reserved MiB", "Extra MiB", "ms", "Dense-sized CCE returns")
    for r in suite(raw, "head", "new")[1:]:
        if "candidate" not in r:
            continue
        v = r["case"][2]
        (trace,) = (
            t for t in read(raw, "peer", "shapes") if (t["scorer"], t["dtype"], t["vocab"]) == (TILED, r["dtype"], v)
        )
        paths = [r["baseline"], r["candidate"]]
        line(
            TYPES[r["dtype"]],
            v,
            *(" / ".join(f"{p[k] / MIB:.2f}" for p in paths) for k in ("allocated", "reserved", "extra")),
            " / ".join(f"{statistics.median(p['ms']):.2f}" for p in paths),
            len(trace["at_least_dense"]),
        )
    print(
        "\nThe [shape trace](raw/peer-shapes.jsonl) checks ATen returns, including views. "
        "It cannot see kernel-local storage. The [allocator test](raw/peer-head.jsonl) also checks whether "
        "extra peak allocation is below one dense input-dtype logits buffer and below the reference."
    )


def train(raw):
    headline(
        "Four rows per BF16 update at 35b20f3",
        "Qwen3-0.6B on the same 12 GB device. Four independent on/off pairs alternate which switch runs first. "
        "Each trial runs twelve public Trainer calls including two warmups. All 80 timed updates enter the rates. "
        "These runs are separate from the original [six-round comparison](tables.md).",
    )
    trials = {path: [timing(raw, "m4", path, i, peer=True) for i in range(1, 5)] for path in SWITCH}
    table("CCE", "6 GiB cap", "Capped peak MiB", "Uncapped alloc / reserved MiB", "ms / update", "Tokens/s", "Flagged")
    for path, name in zip(SWITCH, ("Off", "On"), strict=True):
        _, *rows = read(raw, "peer", "budget", path, 0)
        pressure = f"OOM step {len(rows)}" if rows[-1]["oom"] else "12/12"
        peak = "–" if rows[-1]["oom"] else f"{max(r['allocated'] for r in rows) / MIB:.2f}"
        v = rates(trials[path])
        line(
            name,
            link(pressure, "peer", "budget", path, 0),
            peak,
            f"{v['allocated']:.2f} / {v['reserved']:.2f}",
            f"{v['step_ms']:.1f}",
            f"{v['tps']:.2f}",
            f"{v['flagged']}/4",
        )
    previous = read(raw, "budget", "m4", "707", 588)[-1].get("saved")
    current = read(raw, "peer", "budget", "707", 0)[-1].get("saved")
    if previous and current:
        print(
            "\nThe capped CCE runs on [503e0af](raw/budget-m4-707-588.jsonl) and "
            "[35b20f3](raw/peer-budget-707-0.jsonl) produced "
            f"{'identical' if previous == current else 'different'} adapter tensor digests after 12 BF16 updates. "
            "This checks this particular trajectory only."
        )
    on = trials["707"]
    off = trials["707off"]
    impact = paired(off, on)
    print(
        f"\nCCE saved {interval(impact['savings'])} MiB of peak allocated memory. "
        f"Median paired throughput change {impact['median']:+.2f}%, pooled {impact['pooled']:+.2f}%, "
        f"{impact['wins']}/4 pairs faster. The cap applies to the worker allocator. "
        "The capped trials are untimed. A flag marks possible concurrent use, as defined in the "
        "[protocol](PROTOCOL.md#memory-and-timing).\n"
    )
    table("Pair", "First", "Off tokens/s", "On tokens/s", "Δ throughput", "Saved MiB", "Flagged")
    for i, (a, b) in enumerate(zip(off, on, strict=True), 1):
        line(
            i,
            "Off" if i % 2 else "On",
            *(link(f"{rates([r])['tps']:.2f}", "peer", "benchmark", r["path"], i) for r in (a, b)),
            f"{impact['changes'][i - 1]:+.2f}%",
            f"{impact['savings'][i - 1]:.2f}",
            ", ".join(name for name, r in (("Off", a), ("On", b)) if r["flagged"]) or "–",
        )
    print(
        f"\nDropping each pair in turn gives pooled changes from {min(impact['omit']):+.2f}% "
        f"to {max(impact['omit']):+.2f}%. These comparisons are within the new checkout. "
        "Differences from earlier sessions cannot isolate the FP32 code change."
    )
    for path, runs in trials.items():
        for i, trial in enumerate(runs):
            warmup, measured = trial["steps"][1:3]
            delta = measured["start"] - warmup["start"] - warmup["wall_s"]
            if delta < 0:
                print(
                    f"\n**Clock discrepancy.** For {link('pair ' + str(i + 1), 'peer', 'benchmark', path, i + 1)} "
                    f"({path}), elapsed epoch time between calls 2 and 3 was {-delta:.3f} s shorter than "
                    "the monotonic duration of call 2, the last warmup. Calls ran sequentially. "
                    "Rates sum only the monotonic durations of calls 3–12. No trial was removed. "
                    f"Excluding this whole pair would give {impact['omit'][i]:+.2f}% pooled."
                )


def report(raw):
    print("# Rechecking the #707 FP32 fix on the RTX 5070 Ti Laptop\n")
    print(
        "[Author’s 4090 results](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8089237941) · "
        "[Original report](https://github.com/inclusionAI/AReno/issues/588#issuecomment-8016027336) · "
        "[Protocol and commit pins](peer-plan.md) · [Driver](peer.py)"
    )
    new = shifted(raw, "new")
    total = sum(shift_pass(r) for rows in new.values() for r in rows)
    print(
        f"\n**Updated CCE passed {total}/60 FP32 calls on the 129-class regression.** "
        "The following tables keep the earlier measurements and use a separate record for every new call. "
        "PyTorch 2.9.1+cu128, Triton 3.5.1, TF32 off, one GPU."
    )
    shifts(raw)
    wide(raw)
    by_dtype(raw)
    compatibility(raw)
    allocation(raw)
    train(raw)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    report(parser.parse_args().raw)
