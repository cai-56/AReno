"""One public Trainer process per route, layout, seed and mode."""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from pathlib import Path

import bench_trainer as bench
import torch
from numeric import Capture, check_oracle, fingerprint, inspect

ROUTES = {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}
BUDGET = 6 * 2**30


def examples():
    """Extend the original deterministic SFT generator without cycling rows."""
    rng = random.Random(588)

    def line():
        x, y = rng.randrange(100, 999), rng.randrange(100, 999)
        return f"{x} + {y} = {x + y}\n"

    rows = []
    for _ in range(48):
        a, b = rng.randrange(123, 999), rng.randrange(123, 999)
        tail = f"14 + 27 = 41\n238 + 345 = 583\n135 + 682 = 817\n{a} + {b} ="
        prompt = "".join(line() for _ in range(360)) + tail
        response = f" {a + b}\n" + "".join(line() for _ in range(6))
        rows.append(dict(prompt=prompt, response=response))
    old = Path(bench.__file__).with_name("sft.jsonl").read_text().splitlines()
    assert rows[:12] == list(map(json.loads, old))
    assert len({r["prompt"] for r in rows}) == len(rows)
    return rows


def inputs(tokenizer, rows, layout):
    lengths = {"long": [4096], "uneven": [511, 1001, 1047, 1537]}.get(layout, [1024] * 4)
    counts = [1, 7, 49, 64] if layout == "uneven" else [64] * len(lengths)
    batch, active = [], []
    for row, size, count in zip(rows[: len(lengths)], lengths, counts, strict=True):
        (seq,) = bench.sft_batch(tokenizer, row, size)
        indices = [size - 1] if count == 1 else [size - 64 + i * 63 // (count - 1) for i in range(count)]
        if layout == "uneven":
            mask = [False] * size
            for token in indices:
                mask[token] = True
            seq.loss_mask = mask
        batch.append(seq)
        active.append([i - 1 for i in indices])
    return batch, active


def describe(batch, active, mini):
    packs, sites = [], []
    for start in range(0, len(batch), mini):
        rows = [s.tokens for s in batch[start : start + mini]]
        ends = [0, *itertools.accumulate(map(len, rows))]
        ids = [k + ends[i] - i for i, row in enumerate(active[start : start + mini]) for k in row]
        shift = sum(len(s.tokens) - 1 for s in batch[:start])
        sites.extend(x + shift for x in ids)
        packs.append(dict(tokens=fingerprint(sum(rows, [])), ends=ends, active=ids))
    assert len(set(sites)) == len(sites)
    return dict(packs=packs, active=sites, total=len(sites))


def observe():
    from areno.engine import training
    from areno.engine.worker import ArenoWorker

    config = json.loads(os.environ["PACKED_PROBE"])
    route, mode = config["route"], config["mode"]
    original = getattr(training, route)
    train = ArenoWorker.train
    count, npacks = 0, len(config["packs"])
    capture = None
    if mode == "audit":
        capture = Capture(config, original)
        accumulate = training.TrainingManager._accumulate_main_gradients

        def snapshot(manager):
            accumulate(manager)
            capture.snapshot(manager)

        training.TrainingManager._accumulate_main_gradients = snapshot
    status = Path(config["status"])
    if mode == "budget":
        init = ArenoWorker.__init__

        def limited(worker, config):
            total = torch.cuda.get_device_properties(0).total_memory
            assert total >= 8 * 2**30 and torch.cuda.memory.get_allocator_backend() == "native"
            torch.cuda.memory.set_per_process_memory_fraction(BUDGET / total, device=0)
            fraction = torch.cuda.memory.get_per_process_memory_fraction(0)
            assert abs(total * fraction - BUDGET) < 1024
            status.write_text(json.dumps(dict(total=total, fraction=fraction, budget=BUDGET)))
            init(worker, config)

        ArenoWorker.__init__ = limited

    def score(*args, **kwargs):
        nonlocal count
        count += 1
        return (capture.score if capture else original)(*args, **kwargs)

    def wrapped(worker, payload):
        nonlocal count
        count = 0
        assert len(payload.data_packs_by_dp) == npacks and payload.gradient_accumulation_steps == npacks
        dev = worker.device
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        begin = time.perf_counter()
        try:
            stats = train(worker, payload)
        except torch.cuda.OutOfMemoryError:
            if mode == "budget":
                record = json.loads(status.read_text())
                record.update(
                    oom=True,
                    calls=count,
                    num_ooms=torch.cuda.memory_stats(dev)["num_ooms"],
                    allocated=torch.cuda.max_memory_allocated(dev),
                    reserved=torch.cuda.max_memory_reserved(dev),
                    free=torch.cuda.mem_get_info(dev)[0],
                )
                status.write_text(json.dumps(record))
            raise
        torch.cuda.synchronize(dev)
        elapsed = time.perf_counter() - begin
        assert count == len(stats) == npacks
        assert [s["stepped"] for s in stats] == [False] * (npacks - 1) + [True]
        assert [int(s["metrics"]["sft_target_tokens"]) for s in stats] == [len(p["active"]) for p in config["packs"]]
        last = stats[-1]
        last["metrics"].update(
            audit_calls=count,
            audit_step=last["global_step"],
            audit_worker_s=elapsed,
            audit_allocated=torch.cuda.max_memory_allocated(dev),
            audit_reserved=torch.cuda.max_memory_reserved(dev),
            audit_tied=int(worker.model.lm_head.weight.data_ptr() == worker.model.embed_tokens.weight.data_ptr()),
        )
        return stats

    setattr(training, route, score)
    ArenoWorker.train = wrapped


def main(args):
    mode = args.mode
    if mode == "validate":
        bench.emit(**check_oracle())
        return
    data = examples()
    route = ROUTES.get(args.path, "packed_next_token_logprobs")
    layout = args.layout
    mini = {"m1": 1, "m2": 2, "m4": 4, "long": 1, "uneven": 4}[layout]
    count = 1 if layout == "long" else 4
    packs = count // mini
    status = args.tmp / "status.json"
    capture = args.tmp / "grad.safetensors"
    # Parents and spawned workers use the same offline tokenizer. Build the
    # supervision description before init so the worker can verify each pack.
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    batch, active = inputs(tok, data, layout)
    spec = describe(batch, active, mini)
    config = dict(path=args.path, route=route, mode=mode, capture=str(capture), status=str(status), **spec)
    os.environ["PACKED_PROBE"] = json.dumps(config)
    trainer = bench.create_trainer(args, args.tmp / "events")
    try:
        local = trainer.get_tokenizer()
        start = dict(
            path=args.path,
            route=route,
            layout=layout,
            seed=args.seed,
            mode=mode,
            mini_bs=mini,
            packs=packs,
            targets=spec["total"],
            mask=fingerprint(spec["active"]),
            data=fingerprint(data),
            torch=torch.__version__,
        )
        if mode == "budget":
            start.update(json.loads(status.read_text()))
        bench.emit(**start)
        for i in range(1 if mode == "audit" else 12):
            batch, active = inputs(local, data[i * 4 :], layout)
            desc = describe(batch, active, mini)
            assert desc["active"] == spec["active"] and (i or desc == spec)
            assert sum(len(s.tokens) for s in batch) == 4096
            common = dict(step=i + 1, inputs=fingerprint([s.tokens for s in batch]))
            wall = time.time()
            begin = time.perf_counter()
            try:
                metrics = trainer.train(batch, bench.sft_loss_fn, mini_bs=mini, gradient_accumulation_steps=packs)
            except Exception:
                if mode != "budget":
                    raise
                oom = json.loads(status.read_text())
                if not oom.get("oom") or not oom["num_ooms"]:
                    raise
                bench.emit(**common, **oom)
                return
            dt = time.perf_counter() - begin
            assert metrics["audit_calls"] == packs and metrics["audit_step"] == i + 1
            assert metrics["sft_target_tokens"] * packs == spec["total"] and metrics["grad_norm"] > 0
            assert math.isfinite(metrics["grad_norm"]) and metrics["adapter_version"] == i + 1
            row = dict(
                **common,
                loss=metrics["sft_loss"],
                grad_norm=metrics["grad_norm"],
                version=int(metrics["adapter_version"]),
                calls=int(metrics["audit_calls"]),
                tied=int(metrics["audit_tied"]),
            )
            if mode == "audit":
                row.update(inspect(args.folder, capture, args.path, layout, args.seed, row["loss"], spec["active"]))
            else:
                row.update(allocated=int(metrics["audit_allocated"]), reserved=int(metrics["audit_reserved"]))
                if mode == "benchmark":
                    row.update(start=wall, wall_s=dt, worker_s=metrics["audit_worker_s"])
                else:
                    assert row["reserved"] <= BUDGET
                    row["oom"] = False
                    producers = {("m1", "revised"), ("m4", "701"), ("m4", "707")}
                    if i == 11 and (layout, args.path) in producers:
                        saved = args.folder / f"adapter-{args.path}"
                        assert not saved.exists()
                        row["saved"] = bench.checkpoint(trainer, saved)
            bench.emit(**row)
    finally:
        trainer.close()


if __name__ == "__mp_main__" and "PACKED_PROBE" in os.environ:
    observe()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("validate", "audit", "benchmark", "budget"))
    parser.add_argument("--model")
    parser.add_argument("--path")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--layout")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--tmp", type=Path)
    main(parser.parse_args())
