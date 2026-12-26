"""A deliberate allocator constraint on a larger card, separate from speed trials."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path

import bench_trainer as bench
import torch

BUDGET = 6 * 2**30
ROUTES = {"701": "packed_cce_logprobs", "707": "packed_cut_logprobs"}


def bound_worker():
    from areno.engine import training
    from areno.engine.worker import ArenoWorker

    bench.observe_worker()
    route = os.environ["AUDIT_SCORER"]
    log = Path(os.environ["RECHECK_BUDGET"])
    init = ArenoWorker.__init__
    train = ArenoWorker.train
    score = getattr(training, route)
    calls = 0

    def record(**row):
        with log.open("a") as f:
            print(json.dumps(row, allow_nan=False), file=f)

    def limited(worker, config):
        total = torch.cuda.get_device_properties(0).total_memory
        assert total >= 8 * 2**30 and torch.cuda.memory.get_allocator_backend() == "native"
        torch.cuda.memory.set_per_process_memory_fraction(BUDGET / total, device=0)
        fraction = torch.cuda.memory.get_per_process_memory_fraction(0)
        assert abs(total * fraction - BUDGET) < 1024
        record(total=total, fraction=fraction, budget=BUDGET, starting_reserved=torch.cuda.memory_reserved(0))
        init(worker, config)

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return score(*args, **kwargs)

    def observed(worker, payload):
        nonlocal calls
        calls = 0
        try:
            result = train(worker, payload)
        except torch.cuda.OutOfMemoryError:
            record(
                oom=True,
                calls=calls,
                num_ooms=torch.cuda.memory_stats(0)["num_ooms"],
                allocated=torch.cuda.max_memory_allocated(0),
                reserved=torch.cuda.max_memory_reserved(0),
                free=torch.cuda.mem_get_info(0)[0],
            )
            raise
        assert calls == 1 and torch.cuda.max_memory_reserved(0) <= BUDGET
        return result

    ArenoWorker.__init__ = limited
    ArenoWorker.train = observed
    setattr(training, route, counted)


async def run(args):
    status = args.folder / "worker.jsonl"
    route = ROUTES.get(args.path, "packed_next_token_logprobs")
    os.environ.update(ARENO_CCE=str(int(args.path == "701")), AUDIT_SCORER=route, RECHECK_BUDGET=str(status))
    data = Path(bench.__file__).with_name("sft.jsonl")
    samples = [json.loads(line) for line in data.read_text().splitlines()]
    assert len(samples) == 12
    trainer = bench.create_trainer(args, args.folder / "events")
    try:
        (setup,) = map(json.loads, status.read_text().splitlines())
        assert setup["starting_reserved"] <= BUDGET
        bench.emit(
            path=args.path,
            route=route,
            seed=args.seed,
            context=4096,
            data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            **setup,
        )
        tok = trainer.get_tokenizer()
        for step, sample in enumerate(samples, 1):
            batch = bench.sft_batch(tok, sample, 4096)
            inputs = hashlib.sha256(json.dumps([batch[0].tokens]).encode()).hexdigest()
            try:
                metrics = trainer.train(batch, bench.sft_loss_fn, mini_bs=1)
            except Exception:
                # The coordinator receives a wrapped worker error. Count an OOM
                # only if the worker itself caught that exact exception type.
                history = list(map(json.loads, status.read_text().splitlines()))
                if len(history) != 2 or not history[-1].get("oom"):
                    raise
                bench.emit(step=step, inputs=inputs, **history[-1])
                return
            assert metrics["audit_step"] == step and metrics["grad_norm"] > 0 and metrics["sft_target_tokens"] == 64
            bench.emit(
                step=step,
                inputs=inputs,
                oom=False,
                calls=1,
                allocated=int(metrics["audit_allocated"]),
                reserved=int(metrics["audit_reserved"]),
                tied=int(metrics["audit_tied"]),
                sft_loss=metrics["sft_loss"],
                grad_norm=metrics["grad_norm"],
            )
    finally:
        trainer.close()


if __name__ == "__mp_main__" and "RECHECK_BUDGET" in os.environ:
    bound_worker()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", choices=["701off", "701", "707off", "707"], required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=588)
    asyncio.run(run(parser.parse_args()))
