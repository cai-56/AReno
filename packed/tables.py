"""Regenerate the decision tables from JSON Lines using only the standard library."""

from __future__ import annotations

import argparse
import math
import statistics
from pathlib import Path

from metrics import MIB, RAW, gradient, margin, paired, probe, rates, read, split_zeros, timing
from run import CORE, LAYOUTS, PATHS

TITLE = (
    "# Same-update measurements for AReno #588\n\n"
    "Original trials pin #701 to 5b1d129 and #707 to 503e0af. "
    "See the [separate 35b20f3 cross-check](crosscheck.md) for the update to #707."
)
LABEL = {
    "base": "original",
    "revised": "#737",
    "701": "#701 on",
    "701off": "#701 off",
    "707": "#707 on",
    "707off": "#707 off",
    "double": "FP64 reduction",
}
GROUP = {"m1": "1 × 4", "m2": "2 × 2", "m4": "4 × 1", "long": "single 4096", "uneven": "uneven"}
PACKS = ("m1", "m2", "m4")
SEEDS = (588, 589, 590)


def table(*columns):
    line(*columns)
    line(*("----" for _ in columns))


def line(*values):
    print("| " + " | ".join(map(str, values)) + " |")


def interval(values):
    fmt = [f"{x:.3f}" if 0 < abs(x) < 0.005 else f"{x:.2f}" for x in (min(values), max(values))]
    return fmt[0] if fmt[0] == fmt[1] else " to ".join(fmt)


def link(tag, *parts):
    return f"[{tag}](raw/{'-'.join(map(str, parts))}.jsonl)"


def headline(name, intro):
    print(f"\n## {name}\n\n{intro}\n")


def margins(raw):
    headline(
        "When the reference also rounds",
        "Each path receives 126 projections per dtype. Each projection has one row, one nonzero "
        "product and upstream −1/64. All vocabulary columns contribute to the denominator. "
        "The issue thresholds apply to the materialized FP32 normalization. "
        "The independent closed form can distinguish agreement with that reference from accuracy.",
    )
    table(
        "Path",
        "Dtype",
        "Logp misses",
        "Gradient misses",
        "Worst dX",
        "Worst dW",
        "Largest absolute dW error",
        "Closer dW to closed form among misses",
    )
    by_path = {}
    for path in CORE:
        values = [margin(v) for v in read(raw, "margin", path)]
        by_path[path] = values
        for kind, dtype in (("FP32", "float32"), ("BF16", "bfloat16")):
            rows = [v for v in values if v["dtype"] == dtype]
            bad = [v for v in rows if not v["grad_ok"]]
            closer = sum(v["got_ideal"] < v["ref_ideal"] - 1e-10 for v in bad)
            line(
                link(LABEL[path], "margin", path),
                kind,
                sum(not v["logp_ok"] for v in rows),
                f"{len(bad)}/{len(rows)}",
                f"{max(v['dx_error'] for v in rows):.4%}",
                f"{max(v['dw_error'] for v in rows):.4%}",
                f"{max(v['dw'][1] for v in rows):.3g}",
                f"{closer}/{len(bad)}" if bad else "–",
            )
    print(
        "\nA miss means dX or dW exceeded the relative L2 limit. The last column compares "
        "both dW tensors with the mathematical derivative, counting an improvement only when "
        "the relative error drops by more than 1e-10. Maxima need not occur on the same input."
    )
    headline(
        "Two examples with opposite interpretations",
        "These two examples were selected after the sweep. Both reproduced with the original PR audit "
        "on a different hidden channel. Target entries are scalar dW values. Errors use the full dW tensor.",
    )
    table("Dtype", "V / target / gap", "Path", "Target", "vs PyTorch", "Absolute vs PyTorch", "vs closed form")
    for kind, dtype, v, col, gap in (
        ("FP32", "float32", 32768, 32767, 20),
        ("BF16", "bfloat16", 151936, 8192, 25),
    ):
        key = f"{v} / {col} / {gap}"
        for path in CORE:
            (s,) = (r for r in by_path[path] if (r["dtype"], r["width"], r["column"], r["gap"]) == (dtype, v, col, gap))
            if path == "base":
                line(kind, key, "Exact formula", f"{s['target'][2]:.8g}", "–", "–", "0")
                line(kind, key, "PyTorch", f"{s['target'][0]:.8g}", "0", "0", f"{s['ref_ideal']:.5%}")
            line(
                kind,
                key,
                link(LABEL[path], "spot", path),
                f"{s['target'][1]:.8g}",
                f"{s['dw_error']:.5%}",
                f"{s['dw'][1]:.4g}",
                f"{s['got_ideal']:.5%}",
            )
    print(
        "\nThe exact derivative is invariant to the location of the target. At V = 32768 and gap 20, "
        "the PyTorch target changes between columns 0 and 32767. At V = 151936 and gap 25, "
        "#701 changes between columns 0 and 8192. Agreement depends on the reduction order."
    )


def accuracy(raw):
    headline(
        "First update from identical weights",
        "Each row summarizes three fresh initializations of the same batch, seeds 588–590. "
        "The reference is a separate materialized projection with FP32 log-softmax in the same layout. "
        "Loss uses the two native Trainer scalars. Values are maxima over seeds. "
        "The count covers 392 pre-clip parameter gradients per seed, "
        "including zero reference tensors. Single 4096 has one 64-token response. Uneven has four "
        "sequences and 121 nonuniformly spaced supervised targets. The other rows have 4 × 64 targets. "
        "The FP64 reduction is a sensitivity control only. It changes log-softmax precision on the same BF16 logits.",
    )
    table(
        "Pack × calls",
        "Path",
        "Max Δloss",
        "Max Δlogp",
        "Max global L2",
        "Worst tensor",
        "Absolute / reference L2 for worst",
        "Over 2%",
        "Worst seed",
    )
    for layout in LAYOUTS:
        for path in (*CORE, "double"):
            rows = [probe(raw, layout, path, seed) for seed in SEEDS]
            gold = {seed: read(raw, "audit", layout, "oracle", seed)[1]["loss"] for seed in SEEDS}
            s = max(rows, key=lambda r: r["worst"])
            seed = s["seed"]
            line(
                GROUP[layout],
                link(LABEL[path], "audit", layout, path, seed),
                f"{max(abs(r['loss'] - gold[r['seed']]) for r in rows):.3g}",
                f"{max(r['max_logp'] for r in rows):.3g}",
                f"{max(r['global_error'] for r in rows):.3%}",
                f"{s['worst']:.3%}",
                f"{s['local_absolute']:.4g} / {s['local_norm']:.4g}" if s["worst"] else "–",
                f"{sum(r['over'] for r in rows)}/1176",
                seed if s["worst"] else "–",
            )
    print(
        "\nThe next table identifies the largest within-tensor relative error over all layouts and "
        "initializations for each path. A zero error has no worst parameter."
    )
    print()
    table("Path", "Pack × calls", "Seed", "Parameter", "Absolute error", "Reference norm", "Relative error")
    for path in (*CORE, "double"):
        s = max((probe(raw, k, path, seed) for k in LAYOUTS for seed in SEEDS), key=lambda r: r["worst"])
        name = read(raw, "audit", s["layout"], "oracle", s["seed"])[1]["names"][s["index"]]
        if s["worst"]:
            line(
                LABEL[path],
                GROUP[s["layout"]],
                s["seed"],
                f"`{name}`",
                f"{s['local_absolute']:.8g}",
                f"{s['local_norm']:.8g}",
                f"{s['worst']:.4%}",
            )
        else:
            line(LABEL[path], "–", "–", "–", "0", "–", "0")
    headline(
        "Sensitivity to packing and normalization",
        "The first comparison changes only how the same four rows are grouped in the dense FP32 reference. "
        "The other columns hold the layout fixed and replace only log-softmax with FP64. "
        "The projection is still BF16, the SFT loss takes FP32 scores, and the model backward is unchanged. "
        "Entries are maximum global relative L2 gradient differences over three initializations.",
    )
    table(
        "Pack × calls",
        "PyTorch vs 1 × 4",
        "FP64 vs FP32",
        "Original vs FP64",
        "#737 vs FP64",
        "#701 vs FP64",
        "#707 vs FP64",
    )
    for layout in LAYOUTS:

        def worst(path, use_double=False, layout=layout):
            trials = [probe(raw, layout, path, seed) for seed in SEEDS]
            data = [gradient(r["double"]["norms"]) for r in trials] if use_double else trials
            return f"{max(r['global_error'] for r in data):.3%}"

        line(
            GROUP[layout], worst("oracle") if layout in PACKS else "–", worst("double"), *(worst(p, True) for p in CORE)
        )
    headline(
        "A lower bound from BF16 storage",
        "A single pass produced a pre-clip gradient exactly representable in BF16. "
        "The sums of multiple microbatches can have additional bits. "
        "For each accumulated gradient, compare rounding it to nearest BF16 with using the actual one-pass gradient. "
        "Both relative distances divide by the norm of the accumulated gradient. "
        "The last column is a lower bound on squared discrepancy, not an estimate of its cause.",
    )
    table("Seed", "Source vs 4 × 1", "Max Δlogp", "Non-BF16 / nonzero", "Minimum L2", "Observed L2", "Min² / obs²")
    for seed in SEEDS:
        for r in read(raw, "rounding", seed):
            line(
                link(seed, "rounding", seed),
                GROUP[r["source"]],
                f"{r['max_logp']:.3g}",
                f"{r['not_bf16'] / r['active']:.2%}",
                f"{math.sqrt(r['floor2'] / r['norm2']):.4%}",
                f"{math.sqrt(r['actual2'] / r['norm2']):.4%}",
                f"{r['floor2'] / r['actual2']:.2%}" if r["actual2"] else "–",
            )
    headline(
        "The switches at initialization",
        "Same seed 588. The off paths are measured separately and compared with the original gradient digest. "
        "No off run is substituted for another implementation.",
    )
    table("Pack × calls", "Off path", "Same logps as original", "Same gradients", "Global vs oracle", "Worst vs oracle")
    for layout in LAYOUTS:
        a = probe(raw, layout, "base", 588)["stamp"]
        for path in ("701off", "707off"):
            r = probe(raw, layout, path, 588)
            line(
                GROUP[layout],
                link(LABEL[path], "audit", layout, path, 588),
                a["scores"] == r["stamp"]["scores"],
                a["gradients"] == r["stamp"]["gradients"],
                f"{r['global_error']:.3%}",
                f"{r['worst']:.3%}",
            )


def diagnosis(raw):
    headline(
        "Two logits on CPU",
        "Fixed BF16 logits [0, −5.53125], target index 0. Change just the incoming gradient. "
        "The relative error is over both logit-gradient entries. These CPU rows do not test CCE.",
    )
    table("Path", "dL / dlogp", "Absolute Δlogp", "Target reference", "Target observed", "Relative L2")
    for path in ("base", "revised"):
        for r in read(raw, "two", path):
            ref = r["reference"]
            line(
                link(LABEL[path], "two", path),
                f"−1/{r['denominator']}",
                f"{abs(r['logp'] - r['ref_logp']):.3g}",
                f"{ref[0]:.7g}",
                f"{r['actual'][0]:.7g}",
                f"{math.dist(ref, r['actual']) / math.hypot(*ref):.3%}",
            )
    headline(
        "Changing the gradient scale on the same 121 tokens",
        "Post-hoc GPU diagnostic using the original scorer. Each column applies −1/k to the same active rows. "
        "Counts are zero target gradients where the materialized counterpart was nonzero. "
        "Only k = 121 is the native update. The other values are controlled rescalings.",
    )
    controls = [read(raw, "cause", seed)[0] for seed in SEEDS]
    table("Seed", *(f"k = {x['k']}" for x in controls[0]["trials"]))
    line("Midpoint / abs(g)", *(f"{split_zeros(x['k'], [])[0]:.5%}" for x in controls[0]["trials"]))
    for s in controls:
        line(link(s["seed"], "cause", s["seed"]), *(f"{x['lost']}/{x['ref_nonzero']}" for x in s["trials"]))
    print(
        "\nAt the native scale, break down squared target error before propagating through the model. "
        "A lost entry has zero output and a nonzero reference. Surviving errors include every other mismatch. "
        "These percentages apply only at the logits.\n"
    )
    table("Seed", "Lost", "Other errors", "Exact", "Lost ΔL2", "Other ΔL2", "Lost share of squared target error")
    for s in controls:
        values = s["details"]
        paired_values = list(zip(values["actual"], values["expected"], strict=True))
        lost = [b for a, b in paired_values if not a and b]
        other = [a - b for a, b in paired_values if a and a != b]
        total = math.hypot(*lost, *other)
        line(
            s["seed"],
            len(lost),
            len(other),
            len(paired_values) - len(lost) - len(other),
            f"{math.hypot(*lost):.6g}",
            f"{math.hypot(*other):.6g}",
            f"{(math.hypot(*lost) / total) ** 2:.3%}" if total else "–",
        )
    print(
        "\nOn the retained model graph at k = 121, replace entries of the original logit gradient with "
        "the FP32 reference or compute just the target residual in FP32 using the original logp. "
        "The two middle norms cover all 121 active rows. The final columns compare all 392 LoRA gradients "
        "to the same reference. The optimizer always used an independent native backward.\n"
    )
    table("Seed", "Changed entries", "Target ΔL2", "Other ΔL2", "LoRA ΔL2", "Global L2", "Worst tensor", "Over 2%")
    for s in controls:
        for key, label in (
            ("base", "None"),
            ("erased", "Erased targets only"),
            ("targets", "All targets"),
            ("others", "All non-targets"),
            ("residual", "FP32 residual only"),
        ):
            item = s["results"][key]
            stat = gradient(item["norms"])
            line(
                s["seed"],
                label,
                f"{item['target']:.4g}",
                f"{item['other']:.4g}",
                f"{stat['absolute']:.4g}",
                f"{stat['global_error']:.3%}",
                f"{stat['worst']:.3%}",
                stat["over"],
            )


def training(raw):
    trials = {(layout, path): [timing(raw, layout, path, r) for r in range(1, 7)] for layout in PACKS for path in PATHS}
    headline(
        "Four examples per optimizer update",
        "Each row uses 6 processes, each with 2 warmups and 10 measured public Trainer calls. "
        "Every call updates once on the same ordered batch of four 1024-token rows, 256 active targets. "
        "Pack × calls means rows per pack × scorer calls within that single optimizer update. "
        "Peaks are maxima over the 60 measured updates, in MiB. The worker includes all backward calls, "
        "accumulation and the optimizer. Wall time is the outer Trainer call. Token rates pool all measured wall time.",
    )
    table(
        "Pack × calls",
        "Path",
        "Allocated",
        "Reserved",
        "Wall ms",
        "Worker ms",
        "All tokens/s",
        "Active targets/s",
        "Flagged / 6",
    )
    for layout in PACKS:
        for path in PATHS:
            runs = trials[layout, path]
            rate = rates(runs)
            worker = 100 * sum(s["worker"] for s in runs) / len(runs)
            line(
                GROUP[layout],
                LABEL[path],
                f"{rate['allocated']:.2f}",
                f"{rate['reserved']:.2f}",
                f"{rate['step_ms']:.2f}",
                f"{worker:.2f}",
                f"{rate['tps']:.2f}",
                f"{rate['tps'] / 16:.2f}",
                rate["flagged"],
            )
    headline(
        "Switch effects within each commit",
        "Positive savings mean the second path allocated less. Positive rate changes mean the second path ran faster. "
        "Medians use six paired throughput changes. Pooled uses total time. Leave-one-out drops each round in turn. "
        "The sensitivity column uses pairs with both trials below the load threshold. "
        "All trials remain in the main results.",
    )
    table(
        "Pack × calls",
        "First → second",
        "MiB saved",
        "Wins / 6",
        "Median %",
        "Pooled %",
        "Leave-one-out %",
        "Screened median % (pairs)",
    )
    for layout in PACKS:
        for first, second in (
            ("701off", "701"),
            ("707off", "707"),
            ("base", "revised"),
            ("base", "701off"),
            ("base", "707off"),
        ):
            row = paired(trials[layout, first], trials[layout, second])
            line(
                GROUP[layout],
                f"{LABEL[first]} → {LABEL[second]}",
                interval(row["savings"]),
                row["wins"],
                f"{row['median']:+.2f}",
                f"{row['pooled']:+.2f}",
                interval(row["omit"]),
                f"{row['clean']:+.2f} ({row['count']})" if row["count"] else "– (0)",
            )
    headline(
        "Reversing the run order",
        "Each even round repeats the immediately preceding round in reverse order. "
        "Within each two-round block, take the geometric mean of the two on/off throughput ratios and subtract one. "
        "Positive values favor enabling CCE. The last columns cover the measured windows "
        "across all twelve processes in that row. Large sampling gaps can hide device activity. "
        "No additional trial is dropped.",
    )
    table("Pack × calls", "Peer", "Rounds 1–2", "3–4", "5–6", "Longest trace gap (s)", "Slowest measured step (s)")
    for layout in PACKS:
        for p in ("701", "707"):
            a, b = trials[layout, p + "off"], trials[layout, p]
            changes = [x["wall"] / y["wall"] for x, y in zip(a, b, strict=True)]
            blocks = [math.sqrt(changes[j] * changes[j + 1]) - 1 for j in (0, 2, 4)]
            longest = max(t["gap_s"] for t in a + b)
            slowest = max(step["wall_s"] for t in a + b for step in t["steps"][2:])
            line(GROUP[layout], "#" + p, *(f"{d:+.2%}" for d in blocks), f"{longest:.2f}", f"{slowest:.2f}")
    headline(
        "How much could the measured speed vary?",
        "The original and #707 off run the same dense scorer with separate head storage. "
        "These are different checkouts. This descriptive check compares them on the same layout and batch sequence. "
        "Matching scalars count exact SFT loss and gradient norm pairs, including warmups. "
        "Rate changes use #707 off relative to the original, per round. "
        "The last two columns show the range of trial medians from device samples during the timed calls "
        "on just these two routes. Neither a causal correction nor a reason to exclude a run follows from these readings.",
    )
    table(
        "Pack × calls", "Equal scalar pairs", "Equal alloc peaks", "Min to max rate change %", "Power W", "SM clock MHz"
    )
    for layout in PACKS:
        same = peaks = 0
        changes = []
        signal = {3: [], 5: []}
        for a, b in zip(trials[layout, "base"], trials[layout, "707off"], strict=True):
            same += sum(
                (x["loss"], x["grad_norm"]) == (y["loss"], y["grad_norm"])
                for x, y in zip(a["steps"], b["steps"], strict=True)
            )
            peaks += a["allocated"] == b["allocated"]
            changes.append(100 * (a["wall"] / b["wall"] - 1))
            for run in (a, b):
                trace = read(raw, "benchmark", layout, run["path"], run["repeat"])[-1]
                for i, vals in signal.items():
                    samples = [
                        s[i] for s in trace["samples"] if run["start"] <= s[0] <= run["stop"] and s[i] is not None
                    ]
                    if samples:
                        vals.append(statistics.median(samples))
        line(
            GROUP[layout],
            f"{same}/72",
            f"{peaks}/6",
            interval(changes),
            *(interval(items) if len(items) == 12 else "–" for items in signal.values()),
        )
    headline(
        "Grouping as an alternative",
        "Each row compares an accumulated choice with a full pack. These comparisons change grouping. "
        "Comparisons across commits can also include weight sharing, so they describe choices available to a user "
        "and cannot isolate a kernel.",
    )
    table("First", "Second", "MiB saved", "Wins / 6", "Median %", "Pooled %", "Leave-one-out %")
    for small in ("m1", "m2"):
        for first, second in (
            ("revised", "revised"),
            ("revised", "701"),
            ("revised", "707"),
            ("701off", "701"),
            ("707off", "707"),
        ):
            row = paired(trials[small, first], trials["m4", second])
            line(
                f"{GROUP[small]} {LABEL[first]}",
                f"4 × 1 {LABEL[second]}",
                interval(row["savings"]),
                row["wins"],
                f"{row['median']:+.2f}",
                f"{row['pooled']:+.2f}",
                interval(row["omit"]),
            )
    headline(
        "Repeated scalar traces",
        "All six fresh processes for a given path and layout have the same seed and input order. "
        "Count distinct ordered sequences of (SFT loss, pre-clip gradient norm) from steps 1–12, "
        "including the warmups. First split is the earliest step with different recorded pairs. "
        "Spreads are largest within-step ranges across repeats. This diagnoses repeatability of the "
        "reported training scalars. It does not test equality of every parameter or generalization. "
        "The last column counts complete traces matching the same route and layout under the 6 GiB worker cap. "
        "A dash means the capped run did not finish.",
    )
    table(
        "Pack × calls",
        "Path",
        "Distinct / 6",
        "First split",
        "Max loss spread",
        "Max norm spread",
        "First pair matches audit / 6",
        "Matches capped trace / 6",
    )
    for layout in PACKS:
        for path in PATHS:
            rows = trials[layout, path]
            traces = [tuple((s["loss"], s["grad_norm"]) for s in r["steps"]) for r in rows]
            anchor = read(raw, "audit", layout, path, 588)[1]
            matches = sum(t[0] == (anchor["loss"], anchor["grad_norm"]) for t in traces)
            by_step = list(zip(*traces, strict=True))
            split = next((i for i, values in enumerate(by_step, 1) if len(set(values)) > 1), "–")
            spread = [
                max(max(v[j] for v in values) - min(v[j] for v in values) for values in by_step) for j in range(2)
            ]
            _, *pressure = read(raw, "budget", layout, path, 588)
            capped = "–" if pressure[-1]["oom"] else traces.count(tuple((s["loss"], s["grad_norm"]) for s in pressure))
            line(GROUP[layout], LABEL[path], len(set(traces)), split, *(f"{x:.5g}" for x in spread), matches, capped)
    headline(
        "Every paired CCE result",
        "Each percentage links to the enabled trial. Each off time links to its own control. Times sum ten "
        "updates in seconds. A star marks a pair that did not pass the device load screen.",
    )
    table("Pack × calls", "Peer", "Round", "Off s", "On s", "Rate change", "Allocated saved MiB", "Reserved saved MiB")
    for layout in PACKS:
        for p in ("701", "707"):
            for a, b in zip(trials[layout, p + "off"], trials[layout, p], strict=True):
                i = a["repeat"]
                change = f"{a['wall'] / b['wall'] - 1:+.2%}"
                star = " ★" if a["flagged"] or b["flagged"] else ""
                line(
                    GROUP[layout],
                    "#" + p,
                    i,
                    link(f"{a['wall']:.4f}", "benchmark", layout, p + "off", i),
                    f"{b['wall']:.4f}",
                    link(change, "benchmark", layout, p, i) + star,
                    f"{a['allocated'] - b['allocated']:.2f}",
                    f"{a['reserved'] - b['reserved']:.2f}",
                )


def budget(raw):
    headline(
        "A separate 6 GiB worker budget",
        "The native PyTorch allocator is capped in a fresh worker on a 12 GB card. These are not speed runs. "
        "A successful trial completed twelve updates. On failure the last row gives the peak through the failed "
        "allocation attempt. A worker must catch a CUDA allocator OOM for the trial to count as a failure.",
    )
    table("Pack × calls", "Path", "Updates", "First OOM", "Peak allocated MiB", "Peak reserved MiB")
    for layout in PACKS:
        for p in PATHS:
            _, *steps = read(raw, "budget", layout, p, 588)
            line(
                GROUP[layout],
                link(LABEL[p], "budget", layout, p, 588),
                sum(not s["oom"] for s in steps),
                steps[-1]["step"] if steps[-1]["oom"] else "–",
                f"{max(s['allocated'] for s in steps) / MIB:.2f}",
                f"{max(s['reserved'] for s in steps) / MIB:.2f}",
            )

    headline(
        "Adapter interchange",
        "Three completed pressure runs also save adapters. Each reader is a separate, uncapped Trainer. "
        "Greedy comparisons use the same-checkout reader as the anchor for each writer. "
        "Logp here is the rollout token log probability. It does not replace a native GRPO metric. "
        "Each reader made one update using a fresh optimizer. The last two columns check whether it changed the "
        "loaded tensors and whether the updated digest matched the same-checkout control.",
    )
    routes = ("revised", "701", "707")
    table(
        "Writer",
        "Reader",
        "Load matched",
        "Same greedy tokens",
        "Max greedy Δlogp",
        "Probe loss",
        "Grad norm",
        "Changed",
        "Same after step",
    )
    for writer in routes:
        layout = "m1" if writer == "revised" else "m4"
        source = read(raw, "budget", layout, writer, 588)[-1]
        if source["oom"]:
            continue
        (anchor,) = read(raw, "port", writer, writer)
        for reader in routes:
            (r,) = read(raw, "port", writer, reader)
            same = anchor["greedy"] == r["greedy"]
            error = max(abs(x - y) for x, y in zip(anchor["logp"], r["logp"], strict=True)) if same else None
            line(
                LABEL[writer],
                link(LABEL[reader], "port", writer, reader),
                source["saved"] == r["loaded"],
                same,
                f"{error:.4g}" if same else "–",
                f"{r['loss']:.7f}",
                f"{r['grad_norm']:.7f}",
                r["updated"] != r["loaded"],
                r["updated"] == anchor["updated"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=RAW)
    parser.add_argument("--only", choices=("margin", "audit", "timing", "budget", "extra"))
    opts = parser.parse_args()
    print(TITLE)
    for name, fn in (
        ("timing", training),
        ("budget", budget),
        ("audit", accuracy),
        ("extra", diagnosis),
        ("margin", margins),
    ):
        if not opts.only or name == opts.only:
            fn(opts.raw)
