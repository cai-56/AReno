"""Verify and reduce the raw comparisons with the Python standard library."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

HERE = Path(__file__).resolve().parent
PATHS = ("base", "fixed", "701", "707")
SFT_PATHS = ("base", "fixed", "701off", "701", "707off", "707")
MIB = 2**20


def read(file):
    return [json.loads(line) for line in file.read_text(encoding="utf-8").splitlines()]


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def heads(directory):
    print("## Projection and backward, 4096 tokens and 1024 hidden units\n")
    print(
        "| path | dtype | V | logp max | loss abs | dX abs / rel L2 | dW abs / rel L2 | alloc / reserved MiB | extra MiB | median ms |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    result = {}
    environment = set()
    for path in PATHS:
        meta, *rows = read(directory / f"head-{path}.jsonl")
        assert len(rows) == 18 and meta["seed"] == 588
        environment.add((meta["torch"], meta["gpu"], meta["cuda"]))
        result[path] = rows
        assert len({(str(r["case"]), r["dtype"]) for r in rows}) == 18
        for r in rows:
            if not isinstance(r["case"], list):
                continue
            if path == "base":
                ref = r["baseline"]
                print(
                    f"| log_softmax | {r['dtype'][6:]} | {r['case'][2]} | — | — | — | — | "
                    f"{ref['allocated'] / MIB:.2f} / {ref['reserved'] / MIB:.2f} | {ref['extra'] / MIB:.2f} | {median(ref['ms']):.3f} |"
                )
            m = r["candidate"]
            assert len(m["ms"]) == 10 and m["allocated"] <= m["reserved"] and min(m["ms"]) > 0
            if path in ("701", "707"):
                dense_bytes = 4096 * r["case"][2] * (4 if r["dtype"] == "torch.float32" else 2)
                assert r["memory_passed"] == (m["extra"] < min(dense_bytes, r["baseline"]["extra"]))
            print(
                f"| {path} | {r['dtype'][6:]} | {r['case'][2]} | {r['logp_max_abs']:.3g} | {r['loss_max_abs']:.3g} | "
                f"{r['dx_abs_l2']:.3g} / {r['dx_rel_l2']:.3g} | {r['dw_abs_l2']:.3g} / {r['dw_rel_l2']:.3g} | {m['allocated'] / MIB:.2f} / {m['reserved'] / MIB:.2f} | "
                f"{m['extra'] / MIB:.2f} | {median(m['ms']):.3f} |"
            )
    assert len(environment) == 1
    print("\n### Untimed dispatcher trace\n")
    print("Largest observed CUDA output, including views. Each materialized control must expose a full-size output.\n")
    print("| path | dtype | V | largest shape | MiB | operations returning ≥ N × V elements |")
    print("|---|---|---|---|---|---|")
    for path in PATHS:
        frames = read(directory / f"shapes-{path}.jsonl")
        assert len(frames) == 8
        for ref, row in zip(frames[::2], frames[1::2], strict=True):
            assert ref["at_least_dense"] and row["observed"]
            ops = row["at_least_dense"]
            assert bool(ops) == (path in ("base", "fixed"))
            large = row["largest"]
            print(
                f"| {path} | {row['dtype'][6:]} | {row['vocab']} | {large['shape']} | {large['bytes'] / MIB:.1f} | {', '.join(ops) or 'none'} |"
            )

    for rows in zip(*result.values(), strict=True):
        assert len({(str(r["case"]), r["dtype"], r["reference_loss"]) for r in rows}) == 1
    print("\n### Checks outside tolerance\n")
    for path in PATHS:
        numerical = [f"{r['case']} ({r['dtype'][6:]})" for r in result[path] if not r["passed"]]
        memory = [f"{r['case']} ({r['dtype'][6:]})" for r in result[path] if not r.get("memory_passed", True)]
        print(
            f"- {path} has {len(numerical)} numerical failures out of 18"
            + (" including " + ", ".join(numerical) if numerical else "")
            + "."
        )
        if path in ("701", "707"):
            print(
                f"  Its tiled memory check has {len(memory)} failures out of four"
                + (" including " + ", ".join(memory) if memory else "")
                + "."
            )
    print("\n### High-confidence stress test\n")
    print(
        "The failure count covers six offsets and seven gaps per dtype. "
        "The remaining columns use offset 32 and gap 12. "
        "The last two columns use the scalar FP64 reference.\n"
    )
    print(
        "| path | dtype | failed / 42 | logp abs | dX abs / rel L2 | dW abs / rel L2 | target grad | dW rel vs analytic | reference dW rel vs analytic |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    sweeps = {}
    for path in PATHS:
        sweep = read(directory / f"sweep-{path}.jsonl")
        assert len(sweep) == len({(r["dtype"], r["gap"], r["offset"]) for r in sweep}) == 84
        sweeps[path] = sweep
        for dtype in ("torch.float32", "torch.bfloat16"):
            cases = [r for r in sweep if r["dtype"] == dtype]
            assert len(cases) == 42
            r = next(r for r in cases if r["offset"] == 32 and r["gap"] == 12)
            c, ref = r["candidate_vs_analytic"], r["reference_vs_analytic"]
            print(
                f"| {path} | {dtype[6:]} | {sum(not r['passed'] for r in cases)} | {r['logp_max_abs']:.3g} | "
                f"{r['dx_abs_l2']:.3g} / {r['dx_rel_l2']:.3g} | {r['dw_abs_l2']:.3g} / {r['dw_rel_l2']:.3g} | "
                f"{c['target_grad']:.5g} | {c['dw_rel_l2']:.3g} | {ref['dw_rel_l2']:.3g} |"
            )
    assert all(r["passed"] for r in result["fixed"] + sweeps["fixed"])
    print("\n### Same FP32 margin, different offsets\n")
    print("Gap 12, upstream 1. The norm columns show how small the reference gradients are.\n")
    print("| path | offset | logp abs | dX ref L2 | dX abs / rel L2 | dW ref L2 | dW abs / rel L2 |")
    print("|---|---|---|---|---|---|---|")
    for offset in (0, 32):
        for path in PATHS:
            r = next(
                row
                for row in sweeps[path]
                if row["dtype"] == "torch.float32" and row["offset"] == offset and row["gap"] == 12
            )
            print(
                f"| {path} | {offset} | {r['logp_max_abs']:.3g} | {r['dx_ref_l2']:.5g} | "
                f"{r['dx_abs_l2']:.5g} / {r['dx_rel_l2']:.5g} | {r['dw_ref_l2']:.5g} | "
                f"{r['dw_abs_l2']:.5g} / {r['dw_rel_l2']:.5g} |"
            )
    if (directory / "repro707.jsonl").exists():
        rows = read(directory / "repro707.jsonl")
        assert len(rows) == len({(r["dtype"], r["vocab"], r["hidden"], r["shift"]) for r in rows}) == 12
        assert all(r["runs"] == 10 for r in rows)
        print(
            f"\nIndependent #707 rerun, 10 calls per input. "
            f"{sum(r['identical'] for r in rows)} of 12 configurations gave identical error metrics on all calls."
        )
    if (directory / "shards.jsonl").exists():
        shards = read(directory / "shards.jsonl")
        assert len(shards) == len({(r["rank"], r["width"], r["mode"], r["dtype"]) for r in shards}) == 16
        print(
            "\nTwo local CPU ranks with Gloo, fixed dense scorer only. Across 16 rank results, "
            f"max logp error was {max(r['logp_max_abs'] for r in shards):.3g} and "
            f"max shard gradient relative L2 was {max(r['grad_rel_l2'] for r in shards):.3g}."
        )


def pilot(directory):
    """The first run remained on disk before the clean checkout replay."""
    print("\n### Initial and final output-head runs\n")
    print(
        "The primary run used fresh archives of the pinned commits. The initial development run is also retained. "
        "Each cell below gives the initial and final values in that order. The synthetic timing column uses BF16, "
        "4096 by 1024 inputs and a trainable head of 65536 rows. The replay uses the frozen Qwen3 output head. "
        "Times are medians of ten synchronized calls. We did not select the faster run.\n"
    )
    print(
        "| path | standard failures / 18 | stress failures / 84 | synthetic extra MiB | synthetic ms | replay dX rel L2 | replay ms |"
    )
    print("|---|---|---|---|---|---|---|")
    for path in PATHS:
        pairs = []
        identifiers = set()
        for prefix in ("pilot-", ""):
            meta, *rows = read(directory / f"{prefix}head-{path}.jsonl")
            stress = read(directory / f"{prefix}sweep-{path}.jsonl")
            replay, packed = read(directory / f"{prefix}replay-{path}.jsonl")
            assert len(rows) == 18 and len(stress) == 84
            assert (
                replay["layout"] == "sft" and packed["layout"] == "packed" and replay["path"] == packed["path"] == path
            )
            identifiers.add(
                (
                    meta["torch"],
                    meta["cuda"],
                    meta["gpu"],
                    meta["seed"],
                    meta["scorer"],
                    tuple((str(r["case"]), r["dtype"], r["reference_loss"]) for r in rows),
                    tuple((r["gap"], r["offset"], r["dtype"]) for r in stress),
                    replay["reference_loss"],
                )
            )
            m = next(
                r["candidate"] for r in rows if r["case"] == [4096, 1024, 65536] and r["dtype"] == "torch.bfloat16"
            )
            pairs.append(
                [
                    str(sum(not r["passed"] for r in rows)),
                    str(sum(not r["passed"] for r in stress)),
                    f"{m['extra'] / MIB:.2f}",
                    f"{median(m['ms']):.2f}",
                    f"{replay['dx_rel_l2']:.4g}",
                    f"{median(replay['candidate']['ms']):.2f}",
                ]
            )
        assert len(identifiers) == 1
        print(f"| {path} | " + " | ".join(f"{first} / {last}" for first, last in zip(*pairs, strict=True)) + " |")


def measurements(rows):
    steps = [r for r in rows if "step" in r]
    assert [r["step"] for r in steps] == list(range(1, 13))
    assert [r["phase"] for r in steps] == ["warmup"] * 2 + ["measured"] * 10
    assert all(r["result"]["audit_step"] == r["step"] and r["wall_s"] > 0 for r in steps)
    route = {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}.get(
        rows[0]["path"], "packed_next_token_logprobs"
    )
    assert rows[0]["route"] == route and all(r["result"]["audit_worker_s"] > 0 for r in steps)
    assert rows[0]["data_sha256"] == sha(HERE / (rows[0]["algo"] + ".jsonl"))
    for r in steps:
        result = r["result"]
        assert result["audit_resident"] <= result["audit_allocated"] <= result["audit_reserved"]
        assert math.isfinite(result["grad_norm"])
    return steps[2:]


def restart(rows):
    r = rows[-1]
    assert r["phase"] == "restart" and r["loaded"] == r["saved"]
    assert r["saved"] not in (r["initial"], r["updated"])
    assert r["greedy_tokens"] and r["reload_logp_max_abs"] <= 1e-5
    assert r["heldout_sha256"] == sha(HERE / "heldout.jsonl")
    assert r["result"]["audit_step"] == 1 and r["result"]["grad_norm"] > 0
    assert r["result"]["sft_target_tokens"] == 512
    return r


def paired(rates, control, digits=1):
    changes = [100 * (rate / ref - 1) for rate, ref in zip(rates, control, strict=True)]
    return f"{median(changes):+.{digits}f} [{min(changes):+.{digits}f}, {max(changes):+.{digits}f}]"


def supervised(directory, rounds):
    print("\n## Public Trainer SFT\n")
    print(
        f"{rounds} rounds per cell. Each uses two warmup updates and ten measured updates. "
        "The peaks are maxima across all measured steps. Throughput divides all input tokens by total measured time. "
        "Paired gains use the median and range of within-round throughput ratios.\n"
    )
    print(
        "| ctx | path | tied | alloc / reserved MiB | median ms | input tok/s | target tok/s | paired gain % vs base [min, max] |"
    )
    print("|---|---|---|---|---|---|---|---|")
    initial = set()
    matched = []
    worker = []
    stability = []
    for length in (256, 1024, 4096):
        streams = set()
        rates = {}
        peaks = {}
        worker_rates = {}
        pooled = {}
        typical = {}
        curves = {}
        for path in SFT_PATHS:
            trials = []
            curves[path] = []
            for n in range(1, rounds + 1):
                tag = f"sft-{path}-{length}-{n}"
                rows = read(directory / f"{tag}.jsonl")
                assert rows[0]["path"] == path and rows[0]["seed"] == 588 and rows[0]["context"] == length
                streams.add(tuple(r["inputs"] for r in rows if "step" in r))
                if length == 1024 and n == 1:
                    initial.add(restart(rows)["initial"])
                steps = measurements(rows)
                assert all(r["tokens"] == length and r["result"]["sft_target_tokens"] == 64 for r in steps)
                trials.append(steps)
                curve = [r["result"]["sft_loss"] for r in rows if "step" in r]
                assert len(curve) == 12 and all(math.isfinite(x) for x in curve)
                curves[path].append(curve)
            deltas = [
                [abs(x - y) for x, y in zip(curve, control, strict=True)]
                for curve, control in zip(curves[path], curves["base"], strict=True)
            ]
            spread = max(max(values) - min(values) for values in zip(*curves[path], strict=True))
            stability.append(
                f"| {length} | {path} | {max(v[0] for v in deltas):.3g} | {max(map(max, deltas)):.4g} | "
                f"{mean(v[-1] for v in curves[path]):.6f} | {spread:.4g} |"
            )
            flat = sum(trials, [])
            tied = {r["result"]["audit_tied"] for r in flat}
            assert len(tied) == 1
            peak, reserved = [
                max(r["result"][key] for r in flat) / MIB for key in ("audit_allocated", "audit_reserved")
            ]
            times = [r["wall_s"] for r in flat]
            pooled[path] = length / mean(times)
            rates[path] = [length / mean(r["wall_s"] for r in trial) for trial in trials]
            typical[path] = [length / median(r["wall_s"] for r in trial) for trial in trials]
            peaks[path] = peak
            worker_times = [r["result"]["audit_worker_s"] for r in flat]
            worker_rates[path] = [length / mean(r["result"]["audit_worker_s"] for r in trial) for trial in trials]
            reference = path + "off" if path in ("701", "707") else "base"
            worker.append(
                f"| {length} | {path} | {median(worker_times) * 1000:.2f} | {length / mean(worker_times):.1f} | "
                f"{median((a - b) * 1000 for a, b in zip(times, worker_times, strict=True)):.2f} | {reference} | "
                f"{paired(worker_rates[path], worker_rates[reference])} |"
            )
            change = paired(rates[path], rates["base"])
            print(
                f"| {length} | {path} | {int(tied.pop())} | {peak:.2f} / {reserved:.2f} | {median(times) * 1000:.2f} | "
                f"{length / mean(times):.1f} | {64 / mean(times):.1f} | {change} |"
            )
        assert len(streams) == 1
        for path in ("701", "707"):
            off = path + "off"
            wins = sum(a > b for a, b in zip(rates[path], rates[off], strict=True))
            matched.append(
                f"| {length} | {path} | {peaks['base'] - peaks[off]:.2f} | {peaks[off] - peaks[path]:.2f} | {peaks['base'] - peaks[path]:.2f} | {paired(rates[path], rates[off])} | "
                f"{wins}/{rounds} | {100 * (pooled[path] / pooled[off] - 1):+.1f} | {paired(typical[path], typical[off])} |"
            )
    assert len(initial) == 1
    print("\n### Matched controls\n")
    print(
        "Positive differences in peak allocated memory mean a reduction. Only the off-to-on comparison holds the candidate checkout fixed. "
        "Wins count rounds with higher total throughput. Pooled gain compares the two input token rates above, counting "
        "all elapsed time across rounds. Longer trials have more influence on the pooled result. "
        "The last column repeats the comparison with median step times "
        "within each trial to show sensitivity to slow steps. No individual step is discarded.\n"
    )
    print(
        "| ctx | PR | base minus off MiB | off minus on MiB | base minus on MiB | paired gain % vs off [min, max] | wins | pooled gain % | gain % via median step |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    print("\n".join(matched))
    print("\n### Synchronized worker timings\n")
    print(
        "The worker timer includes the optimizer update. The gap is the per-step public wall time minus worker time. "
        "It also includes parent-side setup and logging. The control column specifies the paired denominator.\n"
    )
    print("| ctx | path | median ms | input tok/s | median gap ms | control | paired gain % [min, max] |")
    print("|---|---|---|---|---|---|---|")
    print("\n".join(worker))
    print("\n### Paired training losses\n")
    print(
        "All 12 training examples, including warmups. First-step losses precede any update. Subsequent differences "
        "also include changes to the adapters. Repeat spread is the largest within-step range for the same seed, path and length. "
        "Held-out losses are reported separately.\n"
    )
    print("| ctx | path | max step 1 abs vs base | max any step abs vs base | step 12 mean | max repeat spread |")
    print("|---|---|---|---|---|---|")
    print("\n".join(stability))


def calibration(directory):
    print("\n## Qwen3 first SFT update and frozen-head replay\n")
    rows = read(directory / "calibration.jsonl")
    assert {r["path"] for r in rows} == set(SFT_PATHS)
    print(
        "| path | gradients | nonzero | logp max | loss abs | all LoRA grad abs / rel L2 | worst tensor rel L2 | tensors >2% | global pass |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    streams = set()
    for path in ("oracle", *SFT_PATHS):
        trace = read(directory / f"check-{path}.jsonl")
        assert trace[0]["data_sha256"] == sha(HERE / "sft.jsonl")
        assert trace[0]["path"] == path and trace[0]["seed"] == 588 and trace[0]["context"] == 1024
        streams.add(trace[1]["inputs"])
        if path == "oracle":
            oracle = trace[1]["result"]
        else:
            r = next(r for r in rows if r["path"] == path)
            assert math.isclose(r["reference_loss"], oracle["sft_loss"], abs_tol=2e-6)
            assert math.isclose(r["reference_grad_l2"], oracle["grad_norm"], rel_tol=1e-5)
            assert math.isclose(r["loss_error"], abs(trace[1]["result"]["sft_loss"] - oracle["sft_loss"]), abs_tol=2e-6)
            print(
                f"| {path} | {r['grad_count']} | {r['nonzero']} | {r['logp_max_abs']:.3g} | {r['loss_error']:.3g} | {r['grad_abs_l2']:.3g} / {r['grad_rel_l2']:.3g} | {r['max_per_param']:.4g} | {len(r['above_two_percent'])} | {r['global_passed']} |"
            )
    assert len(streams) == 1
    print(
        "\nGlobal pass applies the 2% limit to the concatenated gradient. The separate tensor count applies it to each nonzero parameter individually."
    )
    print(f"\nOracle SFT loss {oracle['sft_loss']:.8f}. Reference LoRA gradient norm {oracle['grad_norm']:.8f}.")
    print(
        "\nThe SFT replay uses actual hidden states, weights and upstream. The second replay repacks those states with synthetic boundaries and signed gradients.\n"
    )
    print(
        "| path | layout | actions | logp max | active logp max | loss abs | dX abs / rel L2 | extra MiB | median ms | passed |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    refs = {}
    for path in PATHS:
        for r in read(directory / f"replay-{path}.jsonl"):
            layout = r["layout"]
            assert r["path"] == path and r["actions"] == sum(r["lengths"]) - len(r["lengths"])
            assert refs.setdefault(layout, r["reference_loss"]) == r["reference_loss"]
            m = r["candidate"]
            extra = f"{m['extra'] / MIB:.2f}" if m else "—"
            ms = f"{median(m['ms']):.2f}" if m else "—"
            print(
                f"| {path} | {layout} | {r['actions']} | {r['logp_max_abs']:.3g} | {r['active_logp_max_abs']:.3g} | {r['loss_max_abs']:.3g} | {r['dx_abs_l2']:.3g} / {r['dx_rel_l2']:.3g} | {extra} | {ms} | {r['passed']} |"
            )

    print("\n### Which supervised positions lost a target derivative?\n")
    print(
        "One frozen Qwen3 head, 64 nonzero upstream entries. The high-confidence group has reference logp > −0.001. "
        "A lost derivative is a nonzero BF16 reference target-logit gradient returned as zero by a dense path. "
        "Tiled heads expose only dX here. The group error is a ratio of concatenated norms.\n"
    )
    print("| path | group | count | lost target derivatives | dX ref L2 | dX abs L2 | dX rel L2 | max row rel L2 |")
    print("|---|---|---|---|---|---|---|---|")
    reference = set()
    for path in PATHS:
        report = read(directory / f"replay-{path}.jsonl")[0]
        rows = report["supervised_positions"]
        assert len(rows) == 64 and [r["position"] for r in rows] == list(range(959, 1023))
        reference.add(tuple((r["reference_logp"], r["reference_dz_target"], r["dx_ref_l2"]) for r in rows))
        assert all(r["dx_ref_l2"] > 0 for r in rows)
        for name, sample in (
            ("all", rows),
            ("high", [r for r in rows if r["reference_logp"] > -1e-3]),
            ("other", [r for r in rows if r["reference_logp"] <= -1e-3]),
        ):
            if not sample:
                continue
            ref = math.hypot(*(r["dx_ref_l2"] for r in sample))
            err = math.hypot(*(r["dx_abs_l2"] for r in sample))
            worst = max(r["dx_abs_l2"] / r["dx_ref_l2"] for r in sample)
            if name == "all":
                assert math.isclose(err / ref, report["dx_rel_l2"], rel_tol=1e-5)
            if path in ("base", "fixed"):
                lost = sum(r["reference_dz_target"] != 0 and r["dz_target"] == 0 for r in sample)
            else:
                lost = "—"
            print(
                f"| {path} | {name} | {len(sample)} | {lost} | {ref:.4g} | {err:.4g} | {err / ref:.4g} | {worst:.4g} |"
            )
    assert len(reference) == 1


def validation(directory):
    print("\n## Adapter round trip and held-out SFT loss\n")
    print(
        "Each restarted trainer scores the same eight 256-token examples, 64 targets per row, before its first update. Initial, saved, loaded and updated adapter digests are recorded in each restart row.\n"
    )
    losses = {}
    initial = {seed: set() for seed in (588, 589, 590)}
    inputs = set()
    print("| path | seed 588 | seed 589 | seed 590 | mean | median paired change % [min, max] | max reload logp abs |")
    print("|---|---|---|---|---|---|---|")
    for path in PATHS:
        values, errors = [], []
        for seed in initial:
            tag = f"sft-{path}-1024-1" if seed == 588 else f"heldout-{path}-{seed}"
            rows = read(directory / f"{tag}.jsonl")
            assert rows[0]["seed"] == seed and rows[0]["path"] == path and rows[0]["context"] == 1024
            measurements(rows)
            inputs.add(tuple(r["inputs"] for r in rows if "step" in r))
            r = restart(rows)
            initial[seed].add(r["initial"])
            errors.append(r["reload_logp_max_abs"])
            values.append(r["result"]["sft_loss"])
        losses[path] = values
        print(
            f"| {path} | "
            + " | ".join(f"{v:.6f}" for v in values)
            + f" | {mean(values):.6f} | {paired(values, losses['base'], digits=3)} | {max(errors):.4g} |"
        )
    assert len(inputs) == 1 and all(len(v) == 1 for v in initial.values())
    assert len(set.union(*initial.values())) == 3


def policy(directory, rounds):
    print("\n## Native GRPO diagnostics\n")
    print(
        "The logp columns use the actual TensorBoard tag `train/logp_abs_diff_mean` from updates 3–12. The reward curve uses `rollout/rewards_mean` from all 12 updates, averaged over seeds. The final window covers updates 9–12.\n"
    )
    print("| path | native mean | native max | steps with nonzero grad / total | last four | change vs base |")
    print("|---|---|---|---|---|---|")
    tails = {}
    curves = {}
    seed_rows = []
    for path in PATHS:
        diffs, rewards = [], []
        nonzero = 0
        for seed in range(588, 588 + rounds):
            rows = read(directory / f"grpo-{path}-{seed}.jsonl")
            assert rows[0]["seed"] == seed and rows[0]["path"] == path
            steps = measurements(rows)
            series = {r["tag"]: r["values"] for r in rows if "tag" in r}
            diff = series["train/logp_abs_diff_mean"]
            curve = series["rollout/rewards_mean"]
            assert len(diff) == len(curve) == 12
            assert [t for t, _ in diff] == [t for t, _ in curve] == list(range(12))
            assert all(0 <= r <= 1 for _, r in curve) and all(math.isfinite(d) and d >= 0 for _, d in diff)
            previous = nonzero
            for r, (_, v) in zip(steps, diff[2:], strict=True):
                assert math.isclose(v, r["result"]["logp_abs_diff_mean"], rel_tol=1e-6, abs_tol=1e-10)
            for r, (_, v) in zip([r for r in rows if "step" in r], curve, strict=True):
                assert v == mean(r["rewards"])
                nonzero += int(r["result"]["grad_norm"] > 0)
            diffs.extend(v for _, v in diff[2:])
            rewards.append([v for _, v in curve])
            seed_rows.append(
                f"| {path} | {seed} | {mean(v for _, v in diff[2:]):.5g} | {nonzero - previous} | "
                f"{mean(v for _, v in curve[-4:]):.4f} |"
            )
        average = [mean(step) for step in zip(*rewards, strict=True)]
        curves[path] = average
        tails[path] = mean(average[-4:])
        print(
            f"| {path} | {mean(diffs):.5g} | {max(diffs):.5g} | {nonzero} / {rounds * 12} | {tails[path]:.4f} | {tails[path] - tails['base']:+.4f} |"
        )

    print("\n### Reward curves by update\n")
    print("| update | " + " | ".join(PATHS) + " |")
    print("|---|" + "---:|" * len(PATHS))
    for index, scores in enumerate(zip(*curves.values(), strict=True), 1):
        print(f"| {index} | " + " | ".join(f"{score:.4f}" for score in scores) + " |")

    print("\n### Per-seed checks\n")
    print("| path | seed | native mean | steps with nonzero grad / 12 | last four reward |")
    print("|---|---|---|---|---|")
    print("\n".join(seed_rows))


def telemetry(directory):
    print("\n## Hardware samples during measured SFT updates\n")
    print(
        "Samples are approximate. GPU readings include other device activity. Process-tree RSS can count shared pages more than once. Neither substitutes for the worker allocator peaks.\n"
    )
    excluded = list(directory.glob("excluded-*-sft-*.jsonl"))
    print(f"The archive contains {len(excluded) // 6} six-path attempts excluded by the memory screen.\n")
    print("| ctx | samples | max tree RSS MiB | GPU temp range °C | median SM MHz | median GPU watts |")
    print("|---|---|---|---|---|---|")
    for length in (256, 1024, 4096):
        samples = []
        for file in directory.glob(f"sft-*-{length}-*.monitor"):
            steps = measurements(read(file.with_suffix(".jsonl")))
            samples.extend(
                r
                for r in read(file)
                if steps[0]["start_time"] <= r["time"] <= steps[-1]["start_time"] + steps[-1]["wall_s"]
            )

        def metric(key):
            return [r[key] for r in samples if r.get(key) is not None]

        temp = metric("temp")
        if samples:
            print(
                f"| {length} | {len(samples)} | {max(metric('tree_rss')) / MIB:.0f} | {min(temp):.1f}–{max(temp):.1f} | {median(metric('mhz')):.0f} | {median(metric('watts')):.1f} |"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "stage", nargs="?", default="all", choices=["head", "calibrate", "sft", "heldout", "grpo", "hardware", "all"]
    )
    parser.add_argument("--rounds", type=int)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O to validate raw results")
    if args.stage in ("head", "all"):
        heads(args.directory)
        if (args.directory / "pilot-head-base.jsonl").exists():
            pilot(args.directory)
    if args.stage in ("calibrate", "all"):
        calibration(args.directory)
    if args.stage in ("sft", "all"):
        supervised(args.directory, args.rounds or 6)
    if args.stage in ("heldout", "all"):
        validation(args.directory)
    if args.stage in ("grpo", "all"):
        policy(args.directory, args.rounds or 4)
    if args.stage in ("hardware", "all"):
        telemetry(args.directory)
