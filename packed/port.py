"""Load one of three LoRA adapters in a different public Trainer process."""

import argparse
import asyncio
import json
import math
import os
from pathlib import Path

import bench_trainer as bench
from numeric import fingerprint
from update import ROUTES


async def run(args):
    route = ROUTES.get(args.path, "packed_next_token_logprobs")
    os.environ["AUDIT_SCORER"] = route
    trainer = bench.create_trainer(args, args.tmp / "events", str(args.saved))
    try:
        tok = trainer.get_tokenizer()
        loaded = bench.checkpoint(trainer, args.tmp / "readback")
        ids = tok.encode("Tell me a fact about rivers.", add_special_tokens=False)
        response = (await bench.rollout(trainer, ids, seed=args.seed, greedy=True))[0]
        assert 1 <= len(response.resp_tokens) == len(response.resp_logprobs) <= 8
        assert all(math.isfinite(x) for x in response.resp_logprobs)
        data = Path(bench.__file__).with_name("heldout.jsonl")
        batch = [bench.sft_batch(tok, json.loads(s), 256)[0] for s in data.read_text().splitlines()]
        assert len(batch) == 8
        metrics = trainer.train(batch, bench.sft_loss_fn, mini_bs=8)
        assert metrics["audit_step"] == 1 and metrics["sft_target_tokens"] == 512
        assert math.isfinite(metrics["sft_loss"]) and metrics["grad_norm"] > 0
        changed = bench.checkpoint(trainer, args.tmp / "after")
        bench.emit(
            writer=args.writer,
            reader=args.path,
            route=route,
            seed=args.seed,
            loaded=loaded,
            prompt=fingerprint(ids),
            greedy=fingerprint(response.resp_tokens),
            logp=response.resp_logprobs,
            inputs=fingerprint([s.tokens for s in batch]),
            loss=metrics["sft_loss"],
            grad_norm=metrics["grad_norm"],
            step=int(metrics["audit_step"]),
            tied=int(metrics["audit_tied"]),
            updated=changed,
        )
    finally:
        trainer.close()


if __name__ == "__mp_main__" and "AUDIT_SCORER" in os.environ:
    bench.observe_worker()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--writer", required=True)
    parser.add_argument("--path", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tmp", type=Path, required=True)
    parser.add_argument("--saved", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=588)
    asyncio.run(run(parser.parse_args()))
