"""Audit numerical thresholds and show how hardware screening affects the timing result."""

import argparse
import math
from pathlib import Path
from statistics import mean, median

from screen import screen
from summarize import MIB, SFT_PATHS, measurements, paired, read

PAIRS = (("fixed", "base"), ("701", "701off"), ("707", "707off"))


def gradients(raw, rounds):
    print("# Thresholds, repeatability and hardware interference\n")
    print("## How can one parameter exceed 2% when the concatenated gradient passes?\n")
    print(
        "The global ratio divides the L2 norm of the concatenated error by that of the concatenated reference. "
        "Its square is a weighted average of squared relative errors, with weights proportional to the squared "
        "reference norms. The worst tensor is a separate test.\n"
    )
    print(
        "| path | highest relative error, parameter | ref L2 | abs L2 | 2% of ref | rel % | share of squared error % |"
    )
    print("|---|---|---|---|---|---|---|")
    rows = {row["path"]: row for row in read(raw / "calibration.jsonl")}
    assert len(rows) == len(SFT_PATHS)
    for name in SFT_PATHS:
        row = rows[name]
        norm, ratio = row["worst_ref_norm"], row["max_per_param"]
        absolute = norm * ratio
        share = 100 * (absolute / row["grad_abs_l2"]) ** 2
        assert math.isclose(row["grad_abs_l2"] / row["reference_grad_l2"], row["grad_rel_l2"], rel_tol=1e-12)
        assert 0 <= share <= 100.000001
        failures = row["above_two_percent"]
        assert all(v > 0.02 for v in failures.values())
        assert (ratio > 0.02) == bool(failures)
        if failures:
            assert failures[row["worst_key"]] == ratio == max(failures.values())
        print(
            f"| {name} | {row['worst_key']} | {norm:.7g} | {absolute:.7g} | {0.02 * norm:.7g} | "
            f"{100 * ratio:.5f} | {share:.5f} |"
        )
    f = rows["fixed"]
    over = (f["max_per_param"] - 0.02) * f["worst_ref_norm"]
    print(
        "\nAbsolute error is derived from the recorded relative L2 and reference norm. "
        f"The largest relative error in the fix exceeds its local budget by {over:.6g} L2 units. "
        "That parameter was not among the original three violations. Its small share of total squared error "
        "explains why both observations can hold. It does not waive a per-tensor threshold.\n"
    )
    print("### Reproduction check on the first update\n")
    print(
        "Seed 588, one BF16 1024-token sequence, 64 supervised targets, rank-8 LoRA. The independent capture uses "
        "the original projection followed by FP32 log_softmax and gather. It compares 392 FP32 accumulated LoRA "
        "gradients before clipping. Use the calibrate command in [PROTOCOL.md](PROTOCOL.md) to recapture them. "
        "These tensors are temporary. The archive keeps the scalar errors, names and reference norms.\n"
    )
    oracle = read(raw / "check-oracle.jsonl")[1]
    print(f"SHA-256 of the input token IDs at step 1 is {oracle['inputs']}.\n")
    print("| path | matched input IDs | loss max delta | grad norm max delta |")
    print("|---|---|---|---|")
    for name in SFT_PATHS:
        capture = read(raw / f"check-{name}.jsonl")[1]
        trials = [read(raw / f"sft-{name}-1024-{i}.jsonl")[1] for i in range(1, rounds + 1)]
        assert capture["inputs"] == oracle["inputs"] and capture["step"] == 1
        assert all(t["step"] == 1 and t["inputs"] == capture["inputs"] for t in trials)
        loss, norm = [
            max(abs(t["result"][key] - capture["result"][key]) for t in trials) for key in ("sft_loss", "grad_norm")
        ]
        print(f"| {name} | {rounds}/{rounds} | {loss:.6g} | {norm:.6g} |")
    print(
        "\nThe table compares the untimed capture with the first update of every accepted timing round. "
        "Loss and norm agreement is a scalar cross-check. It cannot demonstrate per-element identity. "
        "The full per-parameter comparison is one instrumented update per path.\n"
    )


def rate(rows, length):
    steps = measurements(rows)
    assert all(s["tokens"] == length for s in steps)
    return length / mean(s["wall_s"] for s in steps)


def controls(raw, rounds):
    print("\n## What changes with both CCE switches off?\n")
    print(
        "The original, 701off and 707off call the same dense scoring route. These comparisons include all twelve "
        "updates per trial. The counts require both the SFT loss and the pre-clip gradient norm to match the original "
        "at the same step. Throughput retains the usual ten measured updates. A speed difference with 707off, "
        "which also has separate embedding and head storage, gives a useful indication of timing variation "
        "without a change in scoring algorithm. It is not a measurement of CCE.\n"
    )
    print("| ctx | path | scalar matches | base minus path peak MiB [min, max] | paired gain vs base % [min, max] |")
    print("|---|---|---|---|---|")
    repeat = []
    influence = []
    for ctx in (256, 1024, 4096):
        rates, peaks, scalar = {}, {}, {}
        for name in SFT_PATHS:
            trials = [read(raw / f"sft-{name}-{ctx}-{i}.jsonl") for i in range(1, rounds + 1)]
            rates[name] = [rate(rows, ctx) for rows in trials]
            peaks[name] = [max(r["result"]["audit_allocated"] for r in measurements(rows)) / MIB for rows in trials]
            scalar[name] = [
                tuple((s["result"]["sft_loss"], s["result"]["grad_norm"]) for s in rows if "step" in s)
                for rows in trials
            ]
            if name in ("701off", "707off"):
                matches = sum(
                    a == b
                    for trial, base in zip(scalar[name], scalar["base"], strict=True)
                    for a, b in zip(trial, base, strict=True)
                )
                savings = [a - b for a, b in zip(peaks["base"], peaks[name], strict=True)]
                print(
                    f"| {ctx} | {name} | {matches}/{rounds * 12} | [{min(savings):.2f}, {max(savings):.2f}] | "
                    f"{paired(rates[name], rates['base'])} |"
                )
            curves = list(zip(*scalar[name], strict=True))
            spreads = [[max(values) - min(values) for values in zip(*column, strict=True)] for column in curves]
            first = next((i for i, spread in enumerate(spreads, 1) if any(spread)), "—")
            max_loss, max_norm = (max(xs) for xs in zip(*spreads, strict=True))
            repeat.append(
                f"| {ctx} | {name} | {len(set(scalar[name]))} | {first} | {spreads[0][0]:.5g} | "
                f"{spreads[0][1]:.5g} | {max_loss:.5g} | {max_norm:.5g} |"
            )
        for name, control in PAIRS:
            changes = [100 * (a / b - 1) for a, b in zip(rates[name], rates[control], strict=True)]
            savings = [a - b for a, b in zip(peaks[control], peaks[name], strict=True)]
            omit = [median(changes[:i] + changes[i + 1 :]) for i in range(rounds)] if rounds > 1 else changes
            influence.append(
                f"| {ctx} | {name} vs {control} | [{min(savings):.3f}, {max(savings):.3f}] | "
                f"{median(changes):+.2f} | [{min(omit):+.2f}, {max(omit):+.2f}] |"
            )
    controls = ("base", "701off", "707off")
    digests = [read(raw / f"sft-{name}-1024-1.jsonl")[-1] for name in controls]
    assert all(row["phase"] == "restart" for row in digests)
    print(
        "\nAt 1024 tokens, seed 588 and round 1, the three dense controls have the following adapter digests. "
        "The hashes cover tensor names and contents. The updated adapter has taken one step on the held-out batch.\n"
    )
    print("| path | initial | saved | reloaded | updated |")
    print("|---|---|---|---|---|")
    for name, row in zip(controls, digests, strict=True):
        print(
            f"| {name} | "
            + " | ".join(f"`{row[key][:12]}`" for key in ("initial", "saved", "loaded", "updated"))
            + " |"
        )
    print("\n### Variation at a fixed seed\n")
    print(
        "Each curve consists of twelve pairs of scalar loss and gradient norm. The first differing step compares "
        "all accepted repeats of the same path and context, at seed 588 with identical input hashes. The spans "
        "are maximum minus minimum across repeats at a fixed step. The last two columns take the maximum such span "
        "over steps. Scalar equality cannot establish elementwise identity. "
        "The [pinned #707 implementation](https://github.com/inclusionAI/AReno/blob/503e0afb18a58924ba5dbc5990056af4ae367c66/areno/accel/cce.py#L85-L100) "
        "documents order variation with FP32 atomic reductions. These traces alone cannot establish a cause.\n"
    )
    print(
        "| ctx | path | distinct curves | first difference | step 1 loss span | step 1 norm span | max loss span | max norm span |"
    )
    print("|---|---|---|---|---|---|---|---|")
    print("\n".join(repeat))
    print("\n### Dependence on any one round\n")
    print(
        "For each comparison, compute per-round changes, omit each whole paired round in turn and recompute the median. "
        "The interval spans these medians. It is a sensitivity check, not a confidence interval. "
        "Positive memory savings mean the path used less peak allocated memory than its control.\n"
    )
    print("| ctx | comparison | paired savings MiB [min, max] | median gain % | gain % omitting one round [min, max] |")
    print("|---|---|---|---|---|")
    print("\n".join(influence))


def sensitivity(raw, rounds):
    print("## Would the conclusion change without the device-memory screen?\n")
    print(
        "Each path is paired with its own control in the same round. Percentages are input throughput changes. "
        "First uses all originally scheduled trials, including flags. Accepted uses the first full six-path "
        "block passing the memory screen. The range spans rounds. A sign change is a reason for caution.\n"
    )
    print("| ctx | comparison | first % [min, max] | accepted % [min, max] | sign changed |")
    print("|---|---|---|---|---|")
    detail = []
    for length in (256, 1024, 4096):
        for path, control in PAIRS:
            series = {name: [] for name in (path, control)}
            initial = {name: [] for name in (path, control)}
            comparison = f"{path} vs {control}"
            for r in range(1, rounds + 1):
                for name in series:
                    filename = f"sft-{name}-{length}-{r}.jsonl"
                    attempt = raw / f"excluded-1-{filename}"
                    canonical = raw / filename
                    series[name].append(rate(read(canonical), length))
                    initial[name].append(rate(read(attempt if attempt.exists() else canonical), length))
            first = [100 * (a / b - 1) for a, b in zip(initial[path], initial[control], strict=True)]
            accepted = [100 * (a / b - 1) for a, b in zip(series[path], series[control], strict=True)]
            sign = "yes" if median(first) * median(accepted) < 0 else "no"
            print(
                f"| {length} | {comparison} | {paired(initial[path], initial[control])} | "
                f"{paired(series[path], series[control])} | {sign} |"
            )
            detail.append(f"| {length} | {comparison} | " + " | ".join(f"{v:+.2f}" for v in accepted) + " |")
    print("\n### Accepted pairs by round, throughput change in percent\n")
    print("| ctx | comparison | " + " | ".join(f"round {i}" for i in range(1, rounds + 1)) + " |")
    print("|" + "---|" * (rounds + 2))
    print("\n".join(detail))
    print("\n### Interference flags and retained slow steps\n")
    print(
        "The measured window runs from the start of step 3 through the end of step 12. Every flagged attempt "
        "triggers replacement of its complete block. Device usage covers all activity on this GPU. The cause "
        "of a large gap cannot be identified from these samples alone. Even one sample over the 1536 MiB margin is enough to flag a trial.\n"
    )
    print(
        "| flagged trial | over limit / sampled | max device minus reserved MiB | raw input tok/s | slowest step (s) |"
    )
    print("|---|---|---|---|---|")
    for f in sorted(raw.glob("excluded-*-sft-*.jsonl")):
        info = screen(raw, f.stem)
        if info["flagged"]:
            trial = measurements(read(f))
            start = trial[0]["start_time"]
            end = trial[-1]["start_time"] + trial[-1]["wall_s"]
            peak = max(step["result"]["audit_reserved"] for step in trial) / MIB
            samples = [
                r["mib"]
                for r in read(f.with_suffix(".monitor"))
                if start <= r["time"] <= end and r.get("mib") is not None
            ]
            exceeded = sum(v > peak + 1536 for v in samples)
            assert info["samples"] == len(samples) and (not samples or exceeded)
            throughput = sum(s["tokens"] for s in trial) / sum(s["wall_s"] for s in trial)
            longest = max(s["wall_s"] for s in trial)
            print(
                f"| {f.name} | {exceeded}/{info['samples']} | {info['device_minus_reserved_mib']} | {throughput:.1f} | {longest:.3f} |"
            )
    print("\n### Sensitivity across every complete attempt\n")
    print(
        "This additional reduction includes the original schedule and every repeated block, even retries that failed the "
        "hardware screen. Each change uses a matched control from that attempt. A block that ran more often gets extra weight "
        "in this descriptive view. The main results weight each scheduled round once.\n"
    )
    print("| ctx | comparison | attempts | median gain % [min, max] |")
    print("|---|---|---|---|")
    for length in (256, 1024, 4096):
        for name, control in PAIRS:
            values, controls = [], []
            for i in range(1, rounds + 1):
                tag = f"sft-{name}-{length}-{i}.jsonl"
                for f in [raw / tag, *sorted(raw.glob(f"excluded-*-{tag}"))]:
                    peer = f.with_name(f.name.removesuffix(tag) + f"sft-{control}-{length}-{i}.jsonl")
                    values.append(rate(read(f), length))
                    controls.append(rate(read(peer), length))
            print(f"| {length} | {name} vs {control} | {len(values)} | {paired(values, controls)} |")
    print("\nThe longest retained step at each context is shown to make long-tail latency visible.\n")
    print("| ctx | trial | step | public s | worker s | trial median public s | peak reserved MiB |")
    print("|---|---|---|---|---|---|---|")
    for length in (256, 1024, 4096):
        slowest = []
        for file in sorted(raw.glob(f"sft-*-{length}-*.jsonl")):
            steps = measurements(read(file))
            top = max(steps, key=lambda s: s["wall_s"])
            slowest.append((top["wall_s"], file.name, top, median(r["wall_s"] for r in steps)))
        wall, name, top, typical = max(slowest, key=lambda r: r[0])
        print(
            f"| {length} | {name} | {top['step']} | {wall:.4f} | {top['result']['audit_worker_s']:.4f} | "
            f"{typical:.4f} | {top['result']['audit_reserved'] / MIB:.0f} |"
        )


def laptop(raw, rounds):
    print("\n### Sustained device load at 4096 tokens\n")
    print(
        "The laptop can change power and frequency during a run. These are medians of whole-device samples at "
        "90% GPU utilization or above during the accepted 4096-token windows. The threshold selects readings only. "
        "All training steps remain in the timing tables. Each cell on the right is the median public step time in seconds.\n"
    )
    print("| round | samples | GPU W | SM MHz | peak °C | base | fixed | 701off | 701 | 707off | 707 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for i in range(1, rounds + 1):
        samples = []
        times = []
        for name in SFT_PATHS:
            tag = f"sft-{name}-4096-{i}"
            steps = measurements(read(raw / f"{tag}.jsonl"))
            lo, hi = steps[0]["start_time"], steps[-1]["start_time"] + steps[-1]["wall_s"]
            times.append(median(step["wall_s"] for step in steps))
            samples.extend(
                r for r in read(raw / f"{tag}.monitor") if lo <= r["time"] <= hi and (r.get("util") or 0) >= 90
            )

        def stat(key, reduce=median):
            values = [r[key] for r in samples if r.get(key) is not None]
            return f"{reduce(values):.1f}" if values else "—"

        print(
            f"| {i} | {len(samples)} | {stat('watts')} | {stat('mhz')} | {stat('temp', max)} | "
            + " | ".join(f"{v:.3f}" for v in times)
            + " |"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    gradients(args.raw, args.rounds)
    sensitivity(args.raw, args.rounds)
    controls(args.raw, args.rounds)
    laptop(args.raw, args.rounds)
