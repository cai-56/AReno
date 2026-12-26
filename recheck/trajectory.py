"""Untimed paired SFT updates. Use the original public harness on PYTHONPATH."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import tempfile
from pathlib import Path

import bench_trainer as bench
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def digest(tensors):
    h = hashlib.sha256()
    for key, tensor in sorted(tensors.items()):
        h.update(key.encode())
        h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def capture_worker():
    """Observe each update after FP32 accumulation and before clipping."""
    from areno.engine import training

    scorer = training.packed_next_token_logprobs
    accumulate = training.TrainingManager._accumulate_main_gradients
    dest = Path(os.environ["RECHECK_CAPTURE"])
    oracle = os.environ["RECHECK_MODE"] == "oracle"
    selected = None
    step = 0

    def score(logits, tokens, cu):
        nonlocal selected
        assert selected is None and cu.numel() == 2
        assert logits.shape == (1, 1024, 151936) and logits.dtype == torch.bfloat16
        if oracle:
            labels = tokens.reshape(-1)[1:]
            values = logits[0, :-1].float().log_softmax(-1).gather(1, labels[:, None]).flatten()
        else:
            values = scorer(logits, tokens, cu)
        assert values.shape == (1023,) and values.dtype == torch.float32
        selected = values.detach().cpu().contiguous()
        return values

    def snapshot(manager):
        nonlocal selected, step
        accumulate(manager)
        step += 1
        assert selected is not None
        params = dict(manager.worker.adapter_registry.named_parameters())
        assert len(params) == 392
        grads = {k: p.main_grad.detach().cpu().contiguous() for k, p in params.items()}
        assert all(g.dtype == torch.float32 for g in grads.values())
        weights = {k: p.detach().cpu() for k, p in params.items()}
        stamp = {"before": digest(weights), "gradients": digest(grads), "logp": digest({"logp": selected})}
        save_file({**grads, "logp": selected}, dest / f"{step}.safetensors", metadata=stamp)
        selected = None

    training.packed_next_token_logprobs = score
    training.TrainingManager._accumulate_main_gradients = snapshot


def load(path):
    with safe_open(path, framework="pt", device="cpu") as file:
        stamp = file.metadata()
    tensors = load_file(path)
    values = tensors.pop("logp")
    assert stamp["logp"] == digest({"logp": values}) and stamp["gradients"] == digest(tensors)
    assert len(tensors) == 392 and torch.isfinite(values).all()
    return stamp, values, tensors


def compare(test, reference):
    stamp, logp, grads = load(test)
    target, ref_logp, ref = load(reference)
    assert grads.keys() == ref.keys()
    # Keep even the zero-reference tensors. Each tuple is [reference L2, error L2].
    pairs = []
    for name in sorted(ref):
        a, b = ref[name].double(), grads[name].double()
        assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        pairs.append([a.norm().item(), (a - b).norm().item()])
    return dict(
        stamp=stamp,
        same_weights=stamp["before"] == target["before"],
        ref_loss=-ref_logp[-64:].mean().item(),
        selected_loss=-logp[-64:].mean().item(),
        logp_max_abs=(logp - ref_logp).abs().max().item(),
        logp_close=torch.allclose(logp, ref_logp, atol=1e-2, rtol=1e-2),
        norms=pairs,
    )


async def run(args):
    data = Path(bench.__file__).with_name("sft.jsonl")
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    assert len(rows) == 12
    folder = args.folder / args.path
    folder.mkdir(parents=True, exist_ok=False)
    os.environ.update(ARENO_CCE="0", RECHECK_CAPTURE=str(folder), RECHECK_MODE=args.path)
    steps = 12 if args.path in ("oracle", "revised") else 1
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        trainer = bench.create_trainer(args, Path(tmp) / "events")
        try:
            tok = trainer.get_tokenizer()
            initial = bench.checkpoint(trainer, Path(tmp) / "initial")
            bench.emit(
                path=args.path,
                seed=args.seed,
                initial=initial,
                data_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
            )
            for i, row in enumerate(rows[:steps], 1):
                batch = bench.sft_batch(tok, row, 1024)
                result = trainer.train(batch, bench.sft_loss_fn, mini_bs=1)
                assert result["sft_target_tokens"] == 64 and result["grad_norm"] > 0
                file = folder / f"{i}.safetensors"
                if args.path == "oracle":
                    stamp, _, tensors = load(file)
                    if i == 1:
                        bench.emit(names=sorted(tensors))
                    details = {"stamp": stamp}
                else:
                    details = compare(file, args.folder / "oracle" / file.name)
                    file.unlink()
                bench.emit(
                    step=i,
                    inputs=hashlib.sha256(json.dumps([batch[0].tokens]).encode()).hexdigest(),
                    sft_loss=result["sft_loss"],
                    grad_norm=result["grad_norm"],
                    **details,
                )
            final = bench.checkpoint(trainer, Path(tmp) / "final")
            assert final != initial
            bench.emit(saved=final)
        finally:
            trainer.close()


if __name__ == "__mp_main__" and "RECHECK_CAPTURE" in os.environ:
    capture_worker()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--path", choices=("oracle", "base", "prior", "revised"), required=True)
    asyncio.run(run(parser.parse_args()))
