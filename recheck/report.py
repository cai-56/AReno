"""Rebuild the supplemental tables using only Python's standard library."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics as stats
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
E = Path(os.environ.get("EVIDENCE", HERE.parent / "evidence"))
OLD = E / "raw"
sys.path.insert(0, str(E))

from screen import screen  # noqa: E402
from timings import ORDERS  # noqa: E402

MIB = 2**20
STAGES = ("base", "prior", "revised")
SEEDS = (588, 589, 590)
DTYPES = ("torch.float32", "torch.bfloat16")


def read(name, root=None):
    root = root or RAW
    records = list(map(json.loads, (root / (name + ".jsonl")).read_text(encoding="utf8").splitlines()))
    # A fresh run contains all event tag names. The archive omits that extra
    # line. Both formats contain the actual two native GRPO scalar series.
    return [r for r in records if "scalars" not in r]


def fingerprint(name):
    return hashlib.sha256((E / (name + ".jsonl")).read_bytes()).hexdigest()


def section(name, columns):
    print(f"\n## {name}\n")
    print(f"| {columns} |")
    print("|" + "---|" * (1 + columns.count("|")))


def inputs(length):
    return [s["inputs"] for s in read(f"sft-base-{length}-1", OLD) if "step" in s]


def error(row, dtype):
    atol, limit = (1e-5, 1e-4) if dtype == DTYPES[0] else (1e-2, 0.02)
    assert max(row["logp_max_abs"], row["loss_max_abs"]) <= atol
    for key in ("dx", "dw"):
        if key + "_ref_l2" not in row:
            continue
        ref, err = row[key + "_ref_l2"], row[key + "_abs_l2"]
        assert 0 <= err <= ref * limit
        ratio = row[key + "_rel_l2"]
        assert (ref == 0 and ratio is None) or (ref > 0 and math.isclose(err / ref, ratio))
    assert row["passed"]


def cancellation():
    section(
        "When early rounding cancels the target gradient",
        "Reference probability | Sites | Observed range | Zeros in base | Zeros in prior | Zeros in revised | Zeros in reference",
    )
    baseline = read("replay-base", OLD)[0]["supervised_positions"]
    prior = read("replay-fixed", OLD)[0]["supervised_positions"]
    revised = read("replay-revised")[0]["supervised_positions"]
    for series in (baseline, prior, revised):
        assert [r["position"] for r in series] == list(range(959, 1023))
    for a, b, c in zip(baseline, prior, revised, strict=True):
        for key in ("reference_logp", "reference_dz_target"):
            assert a[key] == b[key] == c[key]
    # g = -1/64 is an exact power of two in magnitude. The preceding
    # BF16 magnitude is (1 - 2**-8) / 64. A midpoint tie rounds to 1/64.
    threshold = 1 - 2**-9
    prob = [math.exp(r["reference_logp"]) for r in baseline]
    for high in (False, True):
        where = [i for i, p in enumerate(prob) if (p >= threshold) == high]
        chosen = [prob[i] for i in where]
        bounds = f"{min(chosen):.8f} to {max(chosen):.8f}" if chosen else "–"
        zeros = [sum(series[i]["dz_target"] == 0 for i in where) for series in (baseline, prior, revised)]
        reference = sum(baseline[i]["reference_dz_target"] == 0 for i in where)
        print(
            f"| {'≥' if high else '<'} {threshold} | {len(where)} | {bounds} | "
            f"{zeros[0]} | {zeros[1]} | {zeros[2]} | {reference} |"
        )
    print(
        "\nWith upstream g = −1/64, rounding −p·g to BF16 first gives +1/64 from the midpoint "
        "p = 1 − 2⁻⁹ up to 1. Adding g then gives zero. This post-hoc grouping uses the reference "
        "logp for each position. The threshold addresses cancellation. Nonzero values still depend on the reduction and exponential kernels. "
        "Other upstream values can have a different midpoint."
    )


def projections():
    info, *head = read("head-revised")
    assert info == read("head-fixed", OLD)[0] and len(head) == 18
    sweep = read("sweep-revised")
    assert len(sweep) == 84
    section("CUDA projection checks", "Suite | Dtype | Passed | Max logp abs | Max loss abs | Max dX rel | Max dW rel")
    for title, suite in (("Standard", head), ("Stress", sweep)):
        for dtype in DTYPES:
            rows = [r for r in suite if r["dtype"] == dtype]
            assert len(rows) * 2 == len(suite)
            for r in rows:
                error(r, dtype)
            fields = ["logp_max_abs", "loss_max_abs", "dx_rel_l2", "dw_rel_l2"]
            maxima = " | ".join(f"{max(r.get(k) or 0 for r in rows):.6g}" for k in fields)
            print(f"| {title} | {dtype[6:]} | {len(rows)}/{len(rows)} | {maxima} |")
    traces = read("shapes-revised")
    assert len(traces) == 8 and all("aten.mm.default" in r["at_least_dense"] for r in traces)
    section(
        "4096 × 1024 projection and backward",
        "Dtype | Vocab | Path | Allocated MiB | Reserved MiB | Extra MiB | Median ms",
    )
    for row in head:
        if "candidate" not in row:
            continue
        for name in ("baseline", "candidate"):
            p = row[name]
            assert len(p["ms"]) == 10 and min(p["ms"]) > 0
            title = "FP32 log-softmax" if name == "baseline" else "revised dense"
            print(
                f"| {row['dtype'][6:]} | {row['case'][2]} | {title} | {p['allocated'] / MIB:.2f} | {p['reserved'] / MIB:.2f} | {p['extra'] / MIB:.2f} | {stats.median(p['ms']):.3f} |"
            )
    section(
        "Frozen Qwen3 replay",
        "Layout | Positions | Max logp abs | Loss abs | dX abs | dX rel | Lost target derivatives",
    )
    sft, packed = read("replay-revised")
    assert [r["actions"] for r in (sft, packed)] == [1023, 1018]
    for r in (sft, packed):
        error(r, DTYPES[1])
        positions = r["supervised_positions"]
        lost = sum(p["reference_dz_target"] != 0 and p["dz_target"] == 0 for p in positions)
        count = f"{lost}/{len(positions)}" if positions else "n/a"
        print(
            f"| {r['layout']} | {r['actions']} | {r['logp_max_abs']:.6g} | {r['loss_max_abs']:.6g} | {r['dx_abs_l2']:.6g} | {r['dx_rel_l2']:.6g} | {count} |"
        )
    assert len(sft["supervised_positions"]) == 64
    cancellation()
    section(
        "Target-entry intervention on 64 supervised sites",
        "Path | Changed denominators | Max difference | Changed dZ entries | Changed targets | Changed targets with reference denominator | dZ L2 before / after | dX L2 before / after",
    )
    for stage in ("prior", "revised"):
        (row,) = read(f"ablation-{stage}")
        assert row["positions"] == 64 and row["changed_targets"] <= row["changed_logit_grads"]
        paired_replay = read("replay-fixed", OLD)[0] if stage == "prior" else sft
        assert math.isclose(row["dx_abs"], paired_replay["dx_abs_l2"], rel_tol=1e-6, abs_tol=1e-14)
        assert math.isclose(row["dx_reference"], paired_replay["dx_ref_l2"], rel_tol=1e-6)
        print(
            f"| {stage} | {row['changed_denominators']} | {row['max_denom_delta']:.6g} | {row['changed_logit_grads']} | {row['changed_targets']} | {row['wrong_targets_with_ref_denom']} | {row['dz_abs']:.6g} / {row['dz_after']:.6g} | {row['dx_abs']:.6g} / {row['dx_after']:.6g} |"
        )
    print(
        "\nBefore and after refer to replacing only the target entries in the logit gradient and projecting back through the same frozen head. This off-line diagnostic never runs inside Trainer."
    )
    section(
        "Long tails of small logits",
        "Path | Dtype | Upstream | Rows | Zero VJPs | Outside gradient limit | Max abs L2 | Max relative L2",
    )
    for name in STAGES:
        values = read(f"tails-{name}")
        assert len(values) == 240
        for dtype in DTYPES:
            for mode in ("binary", "signed"):
                g = [r for r in values if r["dtype"] == dtype and r["mode"] == mode]
                assert {(r["width"], r["margin"]) for r in g} == {
                    (v, m) for v in (8193, 16385, 32768, 65536, 151936) for m in range(14, 26)
                }
                limit = 0.0001 if dtype == DTYPES[0] else 0.02
                nonzero = [r for r in g if r["reference_norm"]]
                failed = sum(r["absolute"] > limit * r["reference_norm"] for r in g)
                max_rel = max(r["absolute"] / r["reference_norm"] for r in nonzero)
                print(
                    f"| {name} | {dtype[6:]} | {mode} | {len(g)} | {len(g) - len(nonzero)} | {failed} | {max(r['absolute'] for r in g):.6g} | {max_rel:.6g} |"
                )
    section(
        "How closely do individual target derivatives match the analytic value?",
        "Path | Dtype | Active rows | Zero targets | Zero reference targets | Closer than reference | Farther | Max target abs error | Max reference abs error",
    )
    for name in STAGES:
        for dtype in DTYPES:
            active = [r for r in read(f"tails-{name}") if r["dtype"] == dtype and r["upstream"]]
            assert len(active) == 105
            pairs = []
            for row in active:
                mass = (row["width"] - 1) * math.exp(-row["margin"])
                actual = row["upstream"] * mass / (1 + mass)
                assert math.isclose(row["analytic_logp"], -math.log1p(mass), rel_tol=1e-12)
                assert math.isclose(row["analytic_target"], actual, rel_tol=1e-12)
                pairs.append((abs(row["candidate_target"] - actual), abs(row["reference_target"] - actual)))
            print(
                f"| {name} | {dtype[6:]} | {len(active)} | {sum(r['candidate_target'] == 0 for r in active)} | {sum(r['reference_target'] == 0 for r in active)} | {sum(a < b for a, b in pairs)} | {sum(a > b for a, b in pairs)} | {max(a for a, b in pairs):.6g} | {max(b for a, b in pairs):.6g} |"
            )
    print(
        "\nOnly nonzero upstream entries contribute. The analytic target derivative is g times m/(1+m), where m = (vocabulary − 1) × exp(−margin). At width 8193, margin 25 and g = 0.25, the expected target is about 2.84425e-8. Both the reference and revised scorer returned zero there. These absolute errors are a separate diagnostic. The issue's acceptance test compares the full gradient to the materialized FP32 normalization."
    )
    section("Forward scratch above live Qwen3 logits", "Rows | Base MiB | Prior MiB | Revised MiB")
    memory = {p: read("workspace-" + p) for p in STAGES}
    for i, n in enumerate((1, 8, 32, 256)):
        assert all(memory[p][i]["rows"] == n and len(memory[p][i]["ms"]) == 10 for p in STAGES)
        print(f"| {n} | " + " | ".join(f"{memory[p][i]['extra'] / MIB:.4f}" for p in STAGES) + " |")


def paired(seed, name):
    rows = read(f"paired-{name}-{seed}")
    info = rows[0]
    steps = [r for r in rows if "step" in r]
    assert info["seed"] == seed and info["path"] == name and info["data_sha256"] == fingerprint("sft")
    assert rows[-1]["saved"] != info["initial"]
    n = 12 if name in ("revised", "oracle") else 1
    assert [r["step"] for r in steps] == list(range(1, n + 1))
    assert [r["inputs"] for r in steps] == inputs(1024)[:n]
    return info, steps, rows[-1]["saved"]


def norms(row):
    pairs = row["norms"]
    assert len(pairs) == 392
    assert all(math.isfinite(x) and x >= 0 for pair in pairs for x in pair)
    nonzero = [b / a for a, b in pairs if a]
    ref = math.sqrt(math.fsum(a * a for a, b in pairs))
    err = math.sqrt(math.fsum(b * b for a, b in pairs))
    return ref, err, err / ref, max(nonzero), sum(b > 0.02 * a for a, b in pairs)


def trajectories():
    section(
        "Pre-clip gradients on the first SFT update",
        "Seed | Path | Max logp abs | Loss abs | Grad abs L2 | Ref L2 | Global % | Worst nonzero % | Over limit | Layer 0 query B abs L2",
    )
    old = {r["path"]: r for r in read("calibration", OLD)}
    overview = []
    for seed in SEEDS:
        start, expected, final = paired(seed, "oracle")
        keys = read(f"paired-oracle-{seed}")[1]["names"]
        assert len(keys) == len(set(keys)) == 392 and sorted(keys) == keys
        query = keys.index("layers.0.self_attn.q_proj.lora_B.weight")
        for name in STAGES:
            info, steps, last = paired(seed, name)
            assert info["initial"] == start["initial"]
            for obs, ref in zip(steps, expected[: len(steps)], strict=True):
                assert obs["same_weights"] == (obs["stamp"]["before"] == ref["stamp"]["before"])
                assert math.isclose(obs["sft_loss"], obs["selected_loss"], rel_tol=1e-5, abs_tol=1e-6)
                assert math.isclose(ref["sft_loss"], obs["ref_loss"], rel_tol=1e-5, abs_tol=1e-6)
                assert math.isclose(norms(obs)[0], ref["grad_norm"], rel_tol=1e-4)
                if obs["stamp"]["gradients"] == ref["stamp"]["gradients"]:
                    assert norms(obs)[1] == 0
                if obs["stamp"]["logp"] == ref["stamp"]["logp"]:
                    assert obs["logp_max_abs"] == 0
            first = steps[0]
            assert first["same_weights"]
            rn, e, ratio, worst, over = norms(first)
            assert sum(a > 0 for a, b in first["norms"]) == 196
            if seed == 588 and name != "revised":
                check = old["fixed" if name == "prior" else name]
                assert math.isclose(ratio, check["grad_rel_l2"], rel_tol=1e-6)
                assert math.isclose(worst, check["max_per_param"], rel_tol=1e-6)
            print(
                f"| {seed} | {name} | {first['logp_max_abs']:.6g} | {abs(first['selected_loss'] - first['ref_loss']):.6g} | {e:.6g} | {rn:.6g} | {ratio * 100:.6f} | {worst * 100:.6f} | {over} | {first['norms'][query][1]:.6g} |"
            )
            if name == "revised":
                same = [s for s in steps if s["same_weights"]]
                for s in same:
                    assert s["logp_close"] and math.isclose(
                        s["selected_loss"], s["ref_loss"], abs_tol=0.01, rel_tol=0.01
                    )
                    assert norms(s)[2] <= 0.02 and norms(s)[-1] == 0
                logp = sum(a["stamp"]["logp"] == b["stamp"]["logp"] for a, b in zip(steps, expected, strict=True))
                matches = sum(
                    a["stamp"]["gradients"] == b["stamp"]["gradients"] for a, b in zip(steps, expected, strict=True)
                )
                errors = [norms(s) for s in same]
                cells = [
                    seed,
                    f"{len(same)}/12",
                    f"{logp}/12",
                    f"{matches}/12",
                    len(same) * 392,
                    sum(r > 0 for s in same for r, _ in s["norms"]),
                    sum(n[-1] for n in errors),
                    f"{max(n[2] for n in errors) * 100:.6g}",
                    f"{max(n[3] for n in errors) * 100:.6g}",
                    "yes" if last == final else "no",
                ]
                overview.append("| " + " | ".join(map(str, cells)) + " |")
    section(
        "Independent revised and oracle trajectories",
        "Seed | Same starting weights | Same score hash | Same gradient hash | Same-point tensors | Nonzero references | Over limit | Max global % | Max tensor % | Same final adapter",
    )
    print(*overview, sep="\n")
    print(
        "\nOnly comparisons with matching pre-update adapter digests enter the tensor counts. A zero reference requires an exactly zero error. Gradient hashes cover the entire set of 392 tensors for each step. The score hash covers all 1023 selected log probabilities."
    )


def updates(tag, length, seed=588, root=None):
    info, *rows = read(tag, root)
    assert (info["algo"], info["context"], info["seed"]) == ("sft", length, seed)
    assert info["route"] == "packed_next_token_logprobs" and info["data_sha256"] == fingerprint("sft")
    assert info["path"] == ("base" if "-base-" in tag else "fixed")
    steps = [r for r in rows if "step" in r]
    assert [r["inputs"] for r in steps] == inputs(length)
    assert [r["step"] for r in steps] == list(range(1, 13))
    assert [r["phase"] for r in steps] == ["warmup"] * 2 + ["measured"] * 10
    for s in steps:
        r = s["result"]
        assert r["audit_step"] == r["adapter_version"] == s["step"]
        assert s["tokens"] == length and r["sft_target_tokens"] == 64 and r["audit_tied"] == 0
        assert r["grad_norm"] > 0 and 0 < r["audit_worker_s"] <= s["wall_s"]
    return steps


def timing():
    section(
        "Public Trainer updates",
        "Tokens | Path | Rounds | Peak allocated / reserved MiB | Median wall ms | Pooled input tok/s | Median paired change % [range] | Wins | Pooled change % | Worker change %",
    )
    excluded = []
    all_tags = set()
    for length, count in ((256, 3), (1024, 3), (4096, 6)):
        by_path = {n: [] for n in STAGES}
        for r in range(1, count + 1):
            suffix = f"-{length}-{r}"
            attempts = {int(f.name.split("-")[1]) for f in RAW.glob(f"excluded-*-sft-*{suffix}.jsonl")}
            assert attempts == set(range(1, len(attempts) + 1))
            prev = 0
            for prefix in [*(f"excluded-{i}-" for i in sorted(attempts)), ""]:
                flags = []
                for name in ORDERS[r - 1]:
                    tag = f"{prefix}sft-{name}{suffix}"
                    all_tags.add(tag)
                    steps = updates(tag, length)
                    assert steps[0]["start_time"] > prev
                    prev = steps[-1]["start_time"] + steps[-1]["wall_s"]
                    flags.append(screen(RAW, tag)["flagged"])
                    if not prefix:
                        by_path[name].append(steps[2:])
                assert any(flags) == bool(prefix)
                if prefix:
                    excluded.append(f"{prefix}sft-*{suffix}")
        totals = {}
        for name, runs in by_path.items():
            wall = [sum(s["wall_s"] for s in run) for run in runs]
            worker = [sum(s["result"]["audit_worker_s"] for s in run) for run in runs]
            all_steps = [s for run in runs for s in run]
            peaks = [max(s["result"]["audit_" + key] for s in all_steps) / MIB for key in ("allocated", "reserved")]
            totals[name] = (wall, worker)
            bw, bt = totals["base"]
            gain = [100 * (a / b - 1) for a, b in zip(bw, wall, strict=True)]
            rate = 10 * length * count / sum(wall)
            print(
                f"| {length} | {name} | {count} | {peaks[0]:.2f} / {peaks[1]:.2f} | {stats.median(s['wall_s'] for s in all_steps) * 1000:.2f} | {rate:.2f} | {stats.median(gain):+.2f} [{min(gain):+.2f}, {max(gain):+.2f}] | {sum(v > 0 for v in gain) if name != 'base' else '–'} | {100 * (sum(bw) / sum(wall) - 1):+.2f} | {100 * (sum(bt) / sum(worker) - 1):+.2f} |"
            )
    assert {f.stem for f in RAW.glob("*sft-*.jsonl")} == all_tags == {f.stem for f in RAW.glob("*sft-*.monitor")}
    print(
        "\nAll changes compare equal tokens per second against the unmodified base in the same block. The worker column pools the synchronized worker intervals."
    )
    print(
        "\nFull blocks replaced by the external memory screen and retained under raw/ — "
        + (", ".join(f"`{s}`" for s in excluded) or "none.")
    )


def first_attempts():
    section(
        "Sensitivity to complete block replacement in the new dense timings",
        "Tokens | Path | Accepted blocks | Replaced blocks | Median % first / accepted | Pooled % first / accepted | Pooled % all attempts | Pooled % leaving out accepted round 1, 2, ...",
    )
    for n, blocks in ((256, 3), (1024, 3), (4096, 6)):
        for name in ("prior", "revised"):
            first, accepted, all_runs = [], [], []
            for k in range(1, blocks + 1):
                suffix = f"-{n}-{k}"
                retained = f"sft-base{suffix}"
                tags = sorted(p.stem for p in RAW.glob("excluded-*-" + retained + ".jsonl")) + [retained]
                for i, tag in enumerate(tags):
                    a, b = (updates(tag.replace("sft-base", "sft-" + key), n) for key in ("base", name))
                    pair = (sum(s["wall_s"] for s in a[2:]), sum(s["wall_s"] for s in b[2:]))
                    all_runs.append(pair)
                    if i == 0:
                        first.append(pair)
                    if tag == retained:
                        accepted.append(pair)

            def median(pairs):
                return stats.median(100 * (a / b - 1) for a, b in pairs)

            def pooled(pairs):
                return 100 * (sum(a for a, b in pairs) / sum(b for a, b in pairs) - 1)

            omitted = [pooled(accepted[:i] + accepted[i + 1 :]) for i in range(blocks)]
            sensitivity = ", ".join(f"{x:+.2f}" for x in omitted)
            print(
                f"| {n} | {name} | {len(accepted)} | {len(all_runs) - blocks} | {median(first):+.2f} / {median(accepted):+.2f} | "
                f"{pooled(first):+.2f} / {pooled(accepted):+.2f} | {pooled(all_runs):+.2f} | {sensitivity} |"
            )
    print(
        "\nAll entries compare each patch against the unmodified base in its own three-path block. First keeps the first complete attempt per round regardless of device pressure. All attempts includes every replacement as well as each first attempt. The last column starts from the accepted blocks and omits one complete block at a time in chronological order."
    )


def check_reload(row):
    assert row["phase"] == "restart" and row["heldout_sha256"] == fingerprint("heldout")
    assert row["saved"] == row["loaded"] and len({row[k] for k in ("initial", "saved", "updated")}) == 3
    assert row["greedy_tokens"] and row["reload_logp_max_abs"] <= 1e-5
    assert row["result"]["audit_step"] == 1 and row["result"]["sft_target_tokens"] == 512

    assert row["result"]["grad_norm"] > 0


def dense_repeats():
    section(
        "All dense trials including flagged blocks",
        "Tokens | Path | Attempts | Unique 12-step scalar traces | Adapters reloaded | Distinct saved / updated digests | Max reload logp error",
    )
    for n in (256, 1024, 4096):
        for name in STAGES:
            files = sorted(RAW.glob(f"*sft-{name}-{n}-*.jsonl"))
            traces, reloads = set(), []
            for file in files:
                steps = updates(file.stem, n)
                traces.add(tuple((s["result"]["sft_loss"], s["result"]["grad_norm"]) for s in steps))
                if n == 1024 and file.stem.endswith("-1"):
                    row = read(file.stem)[-1]
                    check_reload(row)
                    reloads.append(row)
            counts = (
                f"{len({r['saved'] for r in reloads})} / {len({r['updated'] for r in reloads})}" if reloads else "–"
            )
            gap = f"{max(r['reload_logp_max_abs'] for r in reloads):.6g}" if reloads else "–"
            print(f"| {n} | {name} | {len(files)} | {len(traces)} | {len(reloads)} | {counts} | {gap} |")
    print(
        "\nAll attempts use seed 588. A scalar trace is the ordered sequence of all 12 (loss, gradient norm) pairs before rounding for display. Each 1024-token first round includes save, reload and one more update. Repeated timing attempts do not count as extra validation seeds."
    )


def heldout():
    section("Adapter reload and held-out loss", "Path | 588 | 589 | 590 | Mean | Max reload logp error")
    initial = {seed: set() for seed in SEEDS}
    for name in STAGES:
        losses, errors = [], []
        for seed in SEEDS:
            tag = f"sft-{name}-1024-1" if seed == 588 else f"heldout-{name}-{seed}"
            root = RAW
            if seed != 588 and name != "revised":
                tag = tag.replace("prior", "fixed")
                root = OLD
            updates(tag, 1024, seed, root)
            row = read(tag, root)[-1]
            check_reload(row)
            info, _, end = paired(seed, name)
            initial[seed].update([row["initial"], info["initial"]])
            losses.append(row["result"]["sft_loss"])
            errors.append(row["reload_logp_max_abs"])
        print(
            f"| {name} | " + " | ".join(f"{x:.7f}" for x in [*losses, stats.mean(losses)]) + f" | {max(errors):.6g} |"
        )
    assert all(len(group) == 1 for group in initial.values())
    print(
        "\nBase and prior seeds 589–590 come from the original archive. All three revised seeds have new reloads. Each held-out loss precedes the first update with a fresh optimizer."
    )


def uninstrumented():
    section(
        "Independent runs without gradient capture",
        "Seed | Matching losses / 12 | Matching gradient norms / 12 | Max loss gap | Max gradient norm gap | Same final adapter as captured revision | Same as oracle",
    )
    for seed in SEEDS:
        tag = "sft-revised-1024-1" if seed == 588 else f"heldout-revised-{seed}"
        ordinary = updates(tag, 1024, seed)
        final = read(tag)[-1]
        info, captured, revised_end = paired(seed, "revised")
        ref_info, _, ref_end = paired(seed, "oracle")
        assert final["initial"] == info["initial"] == ref_info["initial"]
        assert final["saved"] == final["loaded"]
        loss, norm = [], []
        for a, b in zip(ordinary, captured, strict=True):
            assert (a["step"], a["inputs"]) == (b["step"], b["inputs"])
            loss.append(abs(a["result"]["sft_loss"] - b["sft_loss"]))
            norm.append(abs(a["result"]["grad_norm"] - b["grad_norm"]))
        print(
            f"| {seed} | {loss.count(0)} | {norm.count(0)} | {max(loss):.6g} | {max(norm):.6g} | {'yes' if final['saved'] == revised_end else 'no'} | {'yes' if final['saved'] == ref_end else 'no'} |"
        )
    print(
        "\nThe normal benchmark still observes timing and the scorer call count. It does not intercept the value of a score, copy gradients or use a reference during training. The scalar gaps compare the normal revised run to the corresponding captured revised run. The digest covers saved adapter tensors before reload."
    )


def policy(secondary=False):
    from mixed import dataset

    section(
        "Mixed arithmetic GRPO diagnostic" if secondary else "Original addition GRPO diagnostic",
        "Path | Seed | Mean native diff | Steps with gradients | Final four rewards | Mean last four",
    )
    answers = list(map(json.loads, dataset().splitlines())) if secondary else read("grpo", E)
    expected_sha = hashlib.sha256(dataset()).hexdigest() if secondary else fingerprint("grpo")
    paths = ("base", "revised", "701", "707") if secondary else STAGES
    order = {s: [] for s in range(588, 592)}
    curves = {}
    for name in paths:
        results = []
        counts = []
        rewards = []
        for seed in range(588, 592):
            key = "fixed" if name in ("prior", "revised") else name
            tag = f"mixed-{name}-{seed}" if secondary else f"grpo-{name if name != 'prior' else 'fixed'}-{seed}"
            data = read(tag, RAW if secondary or name == "revised" else OLD)
            assert data[0]["seed"] == seed and data[0]["data_sha256"] == expected_sha
            assert data[0]["path"] == key and data[0]["algo"] == "grpo" and data[0]["context"] == 56
            assert data[0]["route"] == {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}.get(
                name, "packed_next_token_logprobs"
            )
            steps = [r for r in data if "step" in r]
            assert [s["result"]["audit_step"] for s in steps] == list(range(1, 13))
            order[seed].append((steps[0]["start_time"], key))
            scalars = {r["tag"]: r["values"] for r in data if "tag" in r}
            logp = scalars["train/logp_abs_diff_mean"]
            curve = scalars["rollout/rewards_mean"]
            assert [i for i, v in logp] == [i for i, v in curve] == list(range(12))
            for r, q, (_, metric), (_, reward) in zip(steps, answers, logp, curve, strict=True):
                assert math.isclose(metric, r["result"]["logp_abs_diff_mean"], rel_tol=1e-6, abs_tol=1e-10)
                assert len(r["completions"]) == 4 and reward == stats.mean(r["rewards"])
                # Re-evaluate exactly the same reward for both stored first
                # integers and unprocessed completions from a fresh run.
                matches = [re.match(r"\s*([0-9]+)", s) for s in r["completions"]]
                assert r["rewards"] == [float(m is not None and int(m[1]) == q["answer"]) for m in matches]
            results.append(stats.mean(v for i, v in logp[2:]))
            counts.append(sum(s["result"]["grad_norm"] > 0 for s in steps))
            rewards.append([v for i, v in curve])
            print(
                f"| {name} | {seed} | {results[-1]:.6f} | {counts[-1]}/12 | "
                + ", ".join(f"{v:g}" for v in rewards[-1][-4:])
                + f" | {stats.mean(rewards[-1][-4:]):.4f} |"
            )
        average = list(map(stats.mean, zip(*rewards, strict=True)))
        curves[name] = average
        print(
            f"| **{name}** | **all** | **{stats.mean(results):.6f}** | **{sum(counts)}/48** | "
            + ", ".join(f"{v:g}" for v in average[-4:])
            + f" | **{stats.mean(average[-4:]):.4f}** |"
        )
    print("\nThe diff uses the native TensorBoard series on steps 3–12. All 12 updates enter the gradient counts.")
    if secondary:
        from matrix import RL_ORDERS

        for seed, expected in enumerate(RL_ORDERS, 588):
            assert tuple(k for t, k in sorted(order[seed])) == expected
    else:
        print("The first two paths use the original runs.")
    section(
        "Mixed arithmetic mean reward by update" if secondary else "Original addition mean reward by update",
        "Path | " + " | ".join(map(str, range(1, 13))),
    )
    for key, values in curves.items():
        print(f"| {key} | " + " | ".join(f"{v:g}" for v in values) + " |")


def rollout_alignment():
    """Compare token identities. Always keep the full native series for the reported means."""
    section(
        "GRPO token batch agreement by seed",
        "Task | Path vs base | Matched first batches | Max first native metric gap | Matched batches on updates 3–12 | First differing step per seed",
    )

    def series(task, name, seed):
        key = "fixed" if name == "prior" else name
        source = RAW if name == "revised" or task == "mixed" else OLD
        rows = read(f"{task}-{key}-{seed}", source)
        steps = [r for r in rows if "step" in r]
        assert rows[0]["seed"] == seed and [s["step"] for s in steps] == list(range(1, 13))
        assert [s["phase"] for s in steps] == ["warmup"] * 2 + ["measured"] * 10
        (metric,) = [r["values"] for r in rows if r.get("tag") == "train/logp_abs_diff_mean"]
        assert [i for i, x in metric] == list(range(12))
        return [s["inputs"] for s in steps], metric[0][1]

    for task, paths in (("grpo", ("prior", "revised", "701", "707")), ("mixed", ("revised", "701", "707"))):
        for path in paths:
            initial = []
            matched = 0
            divergence = []
            for seed in range(588, 592):
                base, start = series(task, "base", seed)
                other, test = series(task, path, seed)
                same = [a == b for a, b in zip(base, other, strict=True)]
                if same[0]:
                    initial.append(abs(test - start))
                matched += sum(same[2:])
                divergence.append(str(same.index(False) + 1) if False in same else "none")
            gap = f"{max(initial):.6g}" if initial else "–"
            print(
                f"| {'addition' if task == 'grpo' else task} | {path} | {len(initial)}/4 | {gap} | {matched}/40 | {', '.join(divergence)} |"
            )
    print(
        "\nPost-hoc diagnostic. Each digest covers four ordered prompt and response token sequences. The first update is a warmup. Its gap compares the native metrics only when both paths received the same tokens. The last column follows seeds 588–591. Even equal tokens do not establish equal scores, optimizer state or weights. The main means above still use all 40 measured updates."
    )


def repetitions():
    section(
        "Frozen-head repeatability",
        "Tokens | Path | Distinct score hashes | Distinct dX hashes | Most changed elements vs first | Largest dX deviation vs first | Largest dX error vs oracle",
    )
    for n in (256, 1024):
        common = set()
        for name in ("base", "revised", "701", "707"):
            records = read(f"repeat-{name}")
            assert len(records) == 24
            run = [r for r in records if r["context"] == n]
            assert [r["step"] for r in run] == list(range(1, 13))
            assert [r["phase"] for r in run] == ["warmup"] * 2 + ["measured"] * 10
            batch = inputs(n)[0]
            for row in run:
                assert row["inputs"] == batch and row["path"] == name
                common.add(
                    tuple(row[k] for k in ("hidden_sha", "upstream_sha", "weight_sha", "ref_dx_sha", "dx_ref_l2"))
                )
            kept = run[2:]
            assert kept[0]["changed_from_first"] == kept[0]["difference_l2"] == 0
            ds = len({s["score_sha"] for s in kept})
            dg = len({s["dx_sha"] for s in kept})
            count = max(s["changed_from_first"] for s in kept)
            span = max(s["difference_l2"] / s["dx_ref_l2"] for s in kept)
            err = max(s["dx_abs_l2"] / s["dx_ref_l2"] for s in kept)
            print(f"| {n} | {name} | {ds}/10 | {dg}/10 | {count} | {span:.6g} | {err:.6g} |")
        assert len(common) == 1
    print(
        "\nTwo warmups precede ten calls in one process per path. Both deviations are L2 ratios with the same oracle dX norm in the denominator. The first measured call is the anchor. Hash counts track bit patterns, while changed elements use numeric inequality."
    )


def propagation():
    section(
        "Repeat backward through one fixed model graph",
        "Tokens | Distinct dX / 10 | Distinct LoRA gradients / 10 | Changed dX elements | Max dX spread | Max LoRA spread | Max control spread | LoRA norm range | Max LoRA error vs oracle",
    )
    for n in (256, 1024):
        first = next(r for r in read("repeat-707") if r["context"] == n and r["step"] == 3)
        info, *rows = read(f"propagate-{n}")
        assert info["context"] == n and info["seed"] == 588 and info["path"] == "707"
        for key in ("inputs", "weight_sha", "hidden_sha", "upstream_sha", "ref_dx_sha"):
            assert info[key] == first[key]
        assert math.isclose(info["dx_ref_l2"], first["dx_ref_l2"], rel_tol=1e-10)
        _, oracle, _ = paired(588, "oracle")
        assert info["before"] == oracle[0]["stamp"]["before"]
        if n == 1024:
            assert info["ref_grad_sha"] == oracle[0]["stamp"]["gradients"]
            assert math.isclose(info["reference_grad_l2"], oracle[0]["grad_norm"], rel_tol=1e-4)
        assert [r["step"] for r in rows] == list(range(1, 11))
        assert rows[0]["difference_l2"] == rows[0]["grad_delta"] == 0
        assert all(x["score_sha"] == first["score_sha"] for x in rows)
        for row in rows:
            if row["control_sha"] == rows[0]["gradients"]:
                assert row["control_delta"] == 0
            if row["gradients"] == rows[0]["gradients"]:
                assert row["grad_delta"] == 0
        dx_count = len({r["dx_sha"] for r in rows})
        grad_count = len({r["gradients"] for r in rows})
        changed = max(r["changed_from_first"] for r in rows)
        dy = max(r["difference_l2"] for r in rows) / info["dx_ref_l2"]
        spread = max(r["grad_delta"] for r in rows) / info["reference_grad_l2"]
        control = max(r["control_delta"] for r in rows) / info["reference_grad_l2"]
        err = max(r["grad_abs_l2"] for r in rows) / info["reference_grad_l2"]
        values = [r["grad_norm"] for r in rows]
        print(
            f"| {n} | {dx_count} | {grad_count} | {changed} | {dy:.6g} | {spread:.6g} | {control:.6g} | {min(values):.6g} to {max(values):.6g} | {err:.6g} |"
        )
    print(
        "\nThis follow-up uses a fresh series on the pinned #707. The anchor is the first of ten calls. Each dX and then the unchanged anchor are propagated through the same backbone graph. Spread is the largest L2 distance to the first call divided by the corresponding oracle norm. The last column instead compares each result with the materialized oracle. The control column uses the ten repeated anchor passes. These extra derivatives do not enter the optimizer."
    )


def single_sites():
    section(
        "Swapping one observed hidden gradient value",
        "Tokens | First donor | Row, feature | First → alternate | dX gap, absolute / relative | LoRA gap on call 1, absolute / relative | Full donor gradient recovered | LoRA gap on oracle background, relative",
    )
    for n in (256, 1024):
        info, trace, *rows = read(f"single-{n}")
        assert info == read(f"propagate-{n}")[0]
        counts = trace["changed_from_first"]
        assert len(trace["dx_sha"]) == len(counts) == 10 and counts[0] == 0
        assert trace["score_sha"] == [read(f"propagate-{n}")[1]["score_sha"]] * 10
        assert 0 <= trace["variants"] <= sum(counts) and len(rows) == 2 * min(16, trace["variants"])
        if not rows:
            print(f"| {n} | None | — | — | — | — | — | — |")
        actual = [0] * 10
        sites = set()
        previous = (0, 0, 0)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert (a["background"], b["background"]) == (0, 1)
            for key in ("position", "feature", "old_value", "new_value", "difference_l2", "calls", "donor_sha"):
                assert a[key] == b[key]
            pos, feature = a["position"], a["feature"]
            old, new = a["old_value"], a["new_value"]
            calls = a["calls"]
            assert calls and calls == sorted(set(calls)) and 2 <= calls[0] <= calls[-1] <= 10
            assert 0 <= pos < n and 0 <= feature < 1024 and old != new
            assert previous < (calls[0], pos, feature) and (pos, feature, new) not in sites
            previous = calls[0], pos, feature
            sites.add((pos, feature, new))
            for call in calls:
                actual[call - 1] += 1
            gap = a["difference_l2"]
            assert gap == abs(new - old) and math.isfinite(gap)
            assert a["left_sha"] == trace["gradients"]
            for row in (a, b):
                assert row["left_sha"] == row["control_sha"] and row["right_sha"] == row["repeat_sha"]
                assert row["control_delta"] == row["repeat_delta"] == 0 and 0 <= row["grad_delta"] < math.inf
                if row["left_sha"] == row["right_sha"]:
                    assert row["grad_delta"] == 0
            recovered = a["right_sha"] == a["donor_sha"]
            if counts[calls[0] - 1] == 1:
                assert recovered
            den = info["reference_grad_l2"]
            print(
                f"| {n} | {calls[0]} | {pos}, {feature} | {old:.7g} → {new:.7g} | "
                f"{gap:.6g} / {gap / info['dx_ref_l2']:.6g} | {a['grad_delta']:.6g} / "
                f"{a['grad_delta'] / den:.6g} | {'Yes' if recovered else 'No'} | {b['grad_delta'] / den:.6g} |"
            )
        assert all(x <= y for x, y in zip(actual, counts, strict=True))
        if trace["variants"] <= 16:
            assert actual == counts
        else:
            print(f"| {n} | First 16 of {trace['variants']} | — | — | — | — | — | — |")
    print(
        "\nEach row uses one distinct substitution from ten new calls. Row and feature start at zero. "
        "The first donor is the earliest call supplying that value. All other entries stay fixed at call 1 "
        "or at the materialized reference. Relative gaps use the full oracle norms. "
        "For every pair, both unchanged replays had identical gradient hashes. "
        "Recovery compares the substituted gradient digest with the one from the entire donor dX. "
        "These are sensitivity measurements on a frozen graph, not errors against the oracle."
    )


def budget():
    section(
        "4096 tokens with a 6 GiB worker allocator cap",
        "Commit / CCE | Updates completed | Failed update | Max allocated MiB | Max reserved MiB | Device free at failure MiB",
    )
    for name in ("701off", "701", "707off", "707"):
        info, *rows = read("budget-" + name)
        assert info["path"] == name and info["seed"] == 588 and info["data_sha256"] == fingerprint("sft")
        assert info["budget"] == 6 * 2**30 and abs(info["fraction"] * info["total"] - info["budget"]) < 1024
        assert [r["inputs"] for r in rows] == inputs(4096)[: len(rows)]
        assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
        failures = [r for r in rows if r["oom"]]
        assert not failures or (failures == [rows[-1]] and failures[0]["num_ooms"] > 0)
        assert failures or len(rows) == 12
        assert all(0 < r["allocated"] <= r["reserved"] <= info["budget"] for r in rows)
        assert all(
            r["calls"] == 1 and r["tied"] == int(name.startswith("701")) and r["grad_norm"] > 0
            for r in rows
            if not r["oom"]
        )
        free = f"{failures[0]['free'] / MIB:.2f}" if failures else "–"
        print(
            f"| #{name[:3]} {'off' if name.endswith('off') else 'on'} | {len(rows) - len(failures)} | {len(rows) if failures else '–'} | {max(r['allocated'] for r in rows) / MIB:.2f} | {max(r['reserved'] for r in rows) / MIB:.2f} | {free} |"
        )
    print(
        "\nIncludes warmups. The cap applies to the PyTorch allocator in one process on the same larger GPU. This does not establish the minimum GPU capacity."
    )


def cpu():
    section(
        "Optional Linux CPU controls", "Suite | Rows | Max absolute gradient L2 | Max nonzero-reference relative L2"
    )
    for tag, abs_key, rel_key in (
        ("shards", "grad_abs_l2", "grad_rel_l2"),
        ("tails-cpu", "absolute", "reference_norm"),
    ):
        vals = read(tag)
        assert len(vals) == (16 if tag == "shards" else 240)
        errors = []
        for row in vals:
            limit = 0.0001 if row["dtype"] == DTYPES[0] else 0.02
            err = row[abs_key]
            if tag == "shards":
                rel = row[rel_key]
            elif row[rel_key]:
                rel = err / row[rel_key]
            else:
                assert err == 0
                continue
            assert rel <= limit
            errors.append(rel)
        print(f"| {tag} | {len(vals)} | {max(v[abs_key] for v in vals):.6g} | {max(errors):.6g} |")


def joint():
    section(
        "Temporary combinations with the revised fallback",
        "Path | CCE | Shared storage | Max logp abs | Loss abs | Grad abs L2 | Global % before → after | Worst % before → after | Above 2% before → after",
    )
    original = {r["path"]: r for r in read("calibration", OLD)}
    combined = {r["path"]: r for r in read("joint-calibration")}
    assert set(combined) == {"701off", "701", "707off", "707"}
    reference = None
    for name in ("oracle", "701off", "701", "707off", "707"):
        info, record = read("joint-" + name)
        assert info["path"] == name and info["algo"] == "sft"
        assert info["data_sha256"] == fingerprint("sft") and info["context"] == 1024 and info["seed"] == 588
        assert info["route"] == {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}.get(
            name, "packed_next_token_logprobs"
        )
        assert record["step"] == 1 and record["inputs"] == inputs(1024)[0] and record["tokens"] == 1024
        metrics = record["result"]
        assert metrics["audit_step"] == 1 and metrics["grad_norm"] > 0 and metrics["sft_target_tokens"] == 64
        shared = int(metrics["audit_tied"])
        assert shared == int(name.startswith("701"))
        if name == "oracle":
            reference = metrics
            continue
        old, new = original[name], combined[name]
        assert new["nonzero"] == 196 and new["grad_count"] == 392
        assert math.isclose(new["reference_grad_l2"], reference["grad_norm"], rel_tol=1e-4)
        assert math.isclose(new["reference_loss"], reference["sft_loss"], rel_tol=1e-5, abs_tol=1e-6)
        assert math.isclose(new["grad_abs_l2"] / new["reference_grad_l2"], new["grad_rel_l2"])
        assert all(ratio > 0.02 for ratio in new["above_two_percent"].values())
        assert (new["max_per_param"] > 0.02) == bool(new["above_two_percent"])
        assert new["global_passed"] and new["grad_rel_l2"] <= 0.02
        print(
            f"| #{name[:3]} | {'off' if name.endswith('off') else 'on'} | {'yes' if shared else 'no'} | {new['logp_max_abs']:.6g} | {new['loss_error']:.6g} | {new['grad_abs_l2']:.6g} | "
            f"{old['grad_rel_l2'] * 100:.5f} → {new['grad_rel_l2'] * 100:.5f} | {old['max_per_param'] * 100:.5f} → {new['max_per_param'] * 100:.5f} | "
            f"{len(old['above_two_percent'])} → {len(new['above_two_percent'])} |"
        )
    print(
        "\nBefore uses the original candidate. After applies just the six-file change to that candidate. Each number is a comparison against a separate materialized first update, not a measurement of the difference between checkouts. No combination was used for timings."
    )


def original_attempts():
    """Include every pair in the original schedule, even the replaced blocks."""
    section(
        "Every complete CCE attempt including flagged blocks",
        "Tokens | CCE | Pairs | Allocated MiB saved min to max | Reserved MiB saved min to max | Median paired % | Wins | Pooled %",
    )
    for n in (256, 1024, 4096):
        tags = sorted(p.stem for p in OLD.glob(f"*sft-base-{n}-*.jsonl"))
        expected = inputs(n)[2:]
        for candidate in ("701", "707"):
            pairs = []
            for tag in tags:
                pair = []
                for name in (candidate + "off", candidate):
                    info, *rows = read(tag.replace("sft-base-", f"sft-{name}-"), OLD)
                    assert info["path"] == name and info["context"] == n and info["seed"] == 588
                    steps = [s for s in rows if s.get("phase") == "measured"]
                    assert len(steps) == 10 and [s["inputs"] for s in steps] == expected
                    assert all(s["result"]["audit_tied"] == int(candidate == "701") for s in steps)
                    pair.append(
                        (
                            sum(s["wall_s"] for s in steps),
                            max(s["result"]["audit_allocated"] for s in steps) / MIB,
                            max(s["result"]["audit_reserved"] for s in steps) / MIB,
                        )
                    )
                off, on = pair
                pairs.append((off[0], on[0], off[1] - on[1], off[2] - on[2]))
            control, trial, allocated, reserved = zip(*pairs, strict=True)
            ratios = [a / b for a, b in zip(control, trial, strict=True)]
            print(
                f"| {n} | #{candidate} | {len(pairs)} | {min(allocated):.2f} to {max(allocated):.2f} | "
                f"{min(reserved):.2f} to {max(reserved):.2f} | {100 * (stats.median(ratios) - 1):+.2f} | "
                f"{sum(x > 1 for x in ratios)}/{len(pairs)} | {100 * (sum(control) / sum(trial) - 1):+.2f} |"
            )
    print(
        "\nThis post-hoc view includes every complete on/off pair from the first archive. A round that required retries contributes more than once. It tests whether the decision depends on the load screen. The main results use each scheduled round once."
    )


def original_pairs():
    """Keep all six accepted rounds. The omission ranges are sensitivity checks, not intervals."""
    section(
        "Same-commit CCE comparisons from the first archive",
        "Tokens | CCE | Allocated MiB saved min to max | Median paired % | Wins | Pooled % | Pooled % leaving out one pair | Pooled worker % | Pooled % on first attempts",
    )
    details = []
    periods_4096 = []
    for n in (256, 1024, 4096):
        for candidate in ("701", "707"):
            pairs, first = [], []
            for run in range(1, 7):
                data = []
                initial = []
                for name in (candidate + "off", candidate):
                    tag = f"sft-{name}-{n}-{run}"
                    checked = screen(OLD, tag)
                    assert not checked["flagged"]
                    steps = [s for s in read(tag, OLD) if s.get("phase") == "measured"]
                    assert len(steps) == 10 and [s["inputs"] for s in steps] == inputs(n)[2:]
                    assert all(s["result"]["audit_tied"] == int(candidate == "701") for s in steps)
                    data.append(
                        (
                            sum(s["wall_s"] for s in steps),
                            sum(s["result"]["audit_worker_s"] for s in steps),
                            max(s["result"]["audit_allocated"] for s in steps) / MIB,
                            checked["device_minus_reserved_mib"],
                        )
                    )
                    label = "excluded-1-" + tag if (OLD / ("excluded-1-" + tag + ".jsonl")).exists() else tag
                    trial = [s for s in read(label, OLD) if s.get("phase") == "measured"]
                    assert len(trial) == 10 and [s["inputs"] for s in trial] == inputs(n)[2:]
                    initial.append(sum(s["wall_s"] for s in trial))
                off, on = data
                pairs.append(data)
                first.append(initial)
                if n == 4096:
                    details.append(
                        f"| #{candidate} | {run} | {off[0]:.2f} | {on[0]:.2f} | {off[0] - on[0]:+.2f} | {off[1] - on[1]:+.2f} | {off[3]:.0f} / {on[3]:.0f} |"
                    )

            def pooled(rows):
                a, b = zip(*rows, strict=True)
                return 100 * (sum(a) / sum(b) - 1)

            wall = [(a[0], b[0]) for a, b in pairs]
            worker = [(a[1], b[1]) for a, b in pairs]
            if n == 4096:
                for periods in (slice(0, 2), slice(2, 6)):
                    group = wall[periods]
                    periods_4096.append(
                        f"| #{candidate} | {periods.start + 1}–{periods.stop} | {10 * len(group)} | "
                        f"{sum(a > b for a, b in group)}/{len(group)} | {pooled(group):+.2f} | "
                        f"{pooled(worker[periods]):+.2f} |"
                    )
            change = [100 * (a / b - 1) for a, b in wall]
            saved = [a[2] - b[2] for a, b in pairs]
            omit = [pooled(wall[:i] + wall[i + 1 :]) for i in range(6)]
            print(
                f"| {n} | #{candidate} | {min(saved):.2f} to {max(saved):.2f} | {stats.median(change):+.2f} | {sum(x > 0 for x in change)}/6 | {pooled(wall):+.2f} | {min(omit):+.2f} to {max(omit):+.2f} | {pooled(worker):+.2f} | {pooled(first):+.2f} |"
            )
    print(
        "\nEach paired change compares 10-step throughput within one round. Pooled changes use all 60 measured steps per path. The omission range drops a different complete pair each time. It is a sensitivity check, not a confidence interval. The last column uses the six original attempts before applying the device-memory screen."
    )
    section(
        "All six archived pairs at 4096 tokens",
        "CCE | Round | Off wall s | On wall s | Wall s saved | Worker s saved | Device minus reserved MiB off / on",
    )
    print(*details, sep="\n")
    print(
        "\nTimes sum ten synchronized updates per path. Device minus reserved compares two peaks within the measured window. They need not occur at the same time."
    )
    section(
        "Earlier and later 4096 token rounds",
        "CCE | Rounds | Updates per state | Wins | Pooled % | Pooled worker %",
    )
    print(*periods_4096, sep="\n")
    print(
        "\nThe two periods follow a change in the [recorded laptop telemetry](../evidence/sensitivity.md). "
        "Round medians across all six paths were 45.3 W and 922 MHz for rounds 1–2, "
        "then 64.6 W and 1522–1582 MHz for rounds 3–6. Telemetry medians use readings at or above 90% device "
        "utilization. This post-hoc partition keeps every accepted step and both time intervals. "
        "The order, external load and clocks were not controlled independently."
    )


def sensitivity_figure():
    """Show how different reductions of the same archive affect the 4096-token decision."""
    from figures import COLORS, MUTED, Figure

    def pair(stem, candidate):
        rows = []
        for name in (candidate + "off", candidate):
            tag = stem.replace("sft-base-", f"sft-{name}-")
            steps = [s for s in read(tag, OLD) if s.get("phase") == "measured"]
            assert len(steps) == 10
            rows.append((sum(s["wall_s"] for s in steps), max(s["result"]["audit_allocated"] for s in steps)))
        return rows[0][0], rows[1][0], (rows[0][1] - rows[1][1]) / MIB

    def pooled(rows):
        return 100 * (sum(a for a, _, _ in rows) / sum(b for _, b, _ in rows) - 1)

    labels = (
        ("Paired median", "Six accepted pairs"),
        ("Pooled throughput", "All 60 measured steps per path"),
        ("Omit round 2", "Five accepted pairs, pooled"),
        ("First attempts", "Before the load screen, pooled"),
        ("All attempts", "Including all retries, pooled"),
    )
    f = Figure(
        566,
        "4096 tokens per update on Qwen3-0.6B",
        "Throughput change when enabling CCE, relative to the same commit with CCE off. Higher is faster.",
    )
    f.box(26, 189, 1048, 72, "#edf3f8", 5)
    center, unit = 684, 29
    for tick in (-10, -5, 0, 5, 10):
        x = center + tick * unit
        f.text(x, 109, f"{tick:+}%" if tick else "0%", 14, MUTED, "middle")
        f.box(x, 118, 1, 367, "#72899b" if not tick else "#d9e1e8")
    for i, (title, note) in enumerate(labels):
        y = 151 + 74 * i
        f.text(40, y - 2, title, 18, bold=True)
        f.text(40, y + 20, note, 15, MUTED)

    rounds = [f"sft-base-4096-{r}" for r in range(1, 7)]
    initial = ["excluded-1-" + t if (OLD / f"excluded-1-{t}.jsonl").exists() else t for t in rounds]
    every = sorted(p.stem for p in OLD.glob("*sft-base-4096-*.jsonl"))
    savings = set()
    for j, candidate in enumerate(("701", "707")):
        archive = {s: pair(s, candidate) for s in every}
        kept = [archive[s] for s in rounds]
        savings.update(f"{m:,.2f}" for _, _, m in archive.values())
        changes = (
            stats.median(100 * (a / b - 1) for a, b, _ in kept),
            pooled(kept),
            pooled(kept[:1] + kept[2:]),
            pooled([archive[s] for s in initial]),
            pooled(list(archive.values())),
        )
        color = COLORS[candidate]
        f.box(813 + 126 * j, 30, 18, 14, color, 2)
        f.text(839 + 126 * j, 43, "#" + candidate, 17, color, bold=True)
        for i, value in enumerate(changes):
            assert abs(value) < 10
            end = center + unit * value
            y = 140 + i * 74 + j * 23
            f.box(min(center, end), y - 8, abs(end - center), 16, color, 2)
            f.text(
                end + (7 if value > 0 else -7),
                y + 5,
                f"{value:+.2f}%",
                15,
                color,
                "start" if value > 0 else "end",
                True,
            )
    (saving,) = savings
    f.box(38, 501, 1024, 1, "#d9e1e8")
    f.text(
        38,
        526,
        f"Peak allocation fell by {saving} MiB in each of the {len(every)} pairs per candidate, rounded to 0.01 MiB.",
        16,
        bold=True,
    )
    f.text(
        38,
        550,
        "The shaded row pools all accepted pairs. Omitting a pair or including retries tests sensitivity to load.",
        15,
        MUTED,
    )
    print(*f.rows, "</g>", "</svg>", sep="\n")


def main():
    global RAW
    assert __debug__, "Run without -O"
    parser = argparse.ArgumentParser(description=__doc__)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--results", type=Path, help="Check a fresh run using the pinned GPU and commits")
    outputs.add_argument(
        "--figure", action="store_true", help="Plot sensitivity to timing choices in the original archive"
    )
    args = parser.parse_args()
    if args.figure:
        sensitivity_figure()
        return
    if args.results is not None:
        RAW = args.results.resolve(strict=True)
        print("# Supplemental measurements from a local GPU run")
        print(
            "\nThe same-commit CCE comparisons, the original candidate controls and the original held-out and GRPO controls still use the first archive."
        )
    else:
        print("# Supplemental measurements")
    trajectories()
    budget()
    original_pairs()
    original_attempts()
    joint()
    repetitions()
    propagation()
    single_sites()
    timing()
    first_attempts()
    dense_repeats()
    uninstrumented()
    heldout()
    policy()
    policy(secondary=True)
    rollout_alignment()
    projections()
    if args.results is None:
        cpu()


if __name__ == "__main__":
    main()
