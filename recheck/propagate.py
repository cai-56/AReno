"""Compare repeated VJPs on one fixed pre-update model graph, separate from throughput."""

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
from trajectory import digest


def raw_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def norm(t):
    return t.double().norm().item()


def diff(a, b):
    return (a.double() - b.double()).norm().item()


def save(file, **fields):
    with file.open("a") as out:
        print(json.dumps(fields, allow_nan=False), file=out)


def single_changes(path, samples, backward, ref_dx):
    """Test each observed single-coordinate change on two otherwise fixed backgrounds."""
    anchor = samples[0][1]
    variants = {}
    counts = []
    for call, (_, dx) in enumerate(samples, 1):
        at = (dx != anchor).flatten().nonzero().flatten().tolist()
        counts.append(len(at))
        for index in at:
            value = dx.flatten()[index].item()
            variants.setdefault((index, value), []).append(call)
    first_sha, first_grad = backward(anchor)
    save(
        path,
        score_sha=[s for s, _ in samples],
        dx_sha=[raw_sha(dx) for _, dx in samples],
        gradients=first_sha,
        changed_from_first=counts,
        variants=len(variants),
    )
    for (index, value), calls in list(variants.items())[:16]:
        old = anchor.flatten()[index].item()
        donor_sha, _ = backward(samples[calls[0] - 1][1])
        for background, dx in enumerate((anchor, ref_dx)):
            a = dx.contiguous().clone()
            b = dx.contiguous().clone()
            a.flatten()[index] = old
            b.flatten()[index] = value
            assert (a != b).sum().item() == 1
            left_sha, left = backward(a)
            right_sha, right = backward(b)
            repeat_sha, repeat = backward(b)
            control_sha, control = backward(a)
            assert control_sha == left_sha and repeat_sha == right_sha
            if background == 0:
                assert left_sha == first_sha and diff(left, first_grad) == 0
            save(
                path,
                calls=calls,
                background=background,
                position=index // 1024,
                feature=index % 1024,
                old_value=old,
                new_value=value,
                difference_l2=diff(a, b),
                donor_sha=donor_sha,
                left_sha=left_sha,
                right_sha=right_sha,
                control_sha=control_sha,
                repeat_sha=repeat_sha,
                control_delta=diff(left, control),
                repeat_delta=diff(right, repeat),
                grad_delta=diff(left, right),
            )


def probe(worker, score, x, tokens, cu, head, kwargs):
    """Only read the retained backbone. Do not use any of the VJPs for optimization."""
    path = Path(os.environ["PROPAGATION_LOG"])
    n = tokens.numel()
    assert cu.numel() == 2 and n in (256, 1024) and x.numel() == n * 1024
    assert x.requires_grad and x.dtype == torch.bfloat16 and not kwargs.get("logit_softcap")
    params = dict(sorted(worker.adapter_registry.named_parameters()))
    assert len(params) == 392 and all(p.requires_grad and p.grad is None for p in params.values())

    def fingerprint(attr):
        state = {k: v.detach().cpu() for k, p in params.items() if (v := getattr(p, attr, None)) is not None}
        return digest(state)

    def weights():
        return digest({k: p.detach().cpu() for k, p in params.items()})

    before, accumulated = weights(), fingerprint("main_grad")
    for p in params.values():
        buf = getattr(p, "main_grad", None)
        if buf is not None:
            assert buf.dtype == torch.float32 and torch.count_nonzero(buf) == 0
    g = torch.zeros(n - 1, dtype=torch.float32, device=x.device)
    g[-64:] = -1 / 64
    labels = tokens.reshape(-1)[1:]
    inputs = hashlib.sha256(json.dumps(tokens.reshape(1, n).tolist()).encode()).hexdigest()
    w = head.weight.detach()
    h = x.detach().requires_grad_()
    assert w.dtype == h.dtype and w.shape == (151936, 1024)
    ref = (h.reshape(n, 1024) @ w.T)[:-1].float().log_softmax(-1).gather(1, labels[:, None]).flatten()
    (ref_dx,) = torch.autograd.grad(ref, h, g)

    def backward(dx):
        parts = torch.autograd.grad(x, tuple(params.values()), dx, retain_graph=True)
        state = {}
        for (key, param), value in zip(params.items(), parts, strict=True):
            # Mirror the first FP32 accumulation, including signed zeros, in private copies.
            start = getattr(param, "main_grad", None)
            if start is not None:
                value = start.detach().clone().add_(value.float())
            state[key] = value.float().detach().cpu()
        flat = torch.cat([p.flatten() for p in state.values()])
        assert torch.isfinite(flat).all()
        return digest(state), flat

    ref_digest, ref_grad = backward(ref_dx)
    save(
        path,
        path="707",
        context=n,
        seed=588,
        inputs=inputs,
        before=before,
        weight_sha=raw_sha(w),
        hidden_sha=raw_sha(x),
        upstream_sha=raw_sha(g),
        ref_dx_sha=raw_sha(ref_dx),
        dx_ref_l2=norm(ref_dx),
        ref_grad_sha=ref_digest,
        reference_grad_l2=norm(ref_grad),
    )
    # Only the head is evaluated on a detached copy of the hidden-state graph.
    samples = []
    for _ in range(12):
        scores = score(h, tokens, cu, head, **kwargs)
        (dx,) = torch.autograd.grad(scores, h, g)
        samples.append((raw_sha(scores), dx.detach()))
    if os.environ["SINGLE_CHANGE"] == "1":
        single_changes(path, samples[2:], backward, ref_dx)
    else:
        anchor = samples[2][1]
        for i, (score_sha, dx) in enumerate(samples[2:], 1):
            grad_sha, grad = backward(dx)
            if i == 1:
                first = grad
            same_sha, same = backward(anchor)
            save(
                path,
                step=i,
                score_sha=score_sha,
                dx_sha=raw_sha(dx),
                gradients=grad_sha,
                control_sha=same_sha,
                changed_from_first=int((dx != anchor).sum()),
                difference_l2=diff(dx, anchor),
                dx_abs_l2=diff(dx, ref_dx),
                grad_abs_l2=diff(grad, ref_grad),
                grad_norm=norm(grad),
                grad_delta=diff(grad, first),
                control_delta=diff(same, first),
            )
    assert (
        weights() == before and fingerprint("main_grad") == accumulated and all(p.grad is None for p in params.values())
    )


def observe():
    from areno.engine import training

    old = training.TrainingManager._train_step
    original = training.packed_cut_logprobs

    def once(manager, *args, **kwargs):
        def measured(x, tokens, cu, head, **kw):
            probe(manager.worker, original, x, tokens, cu, head, kw)
            # The actual update computes its own scores and gradients.
            return original(x, tokens, cu, head, **kw)

        training.packed_cut_logprobs = measured
        try:
            return old(manager, *args, **kwargs)
        finally:
            training.packed_cut_logprobs = original

    training.TrainingManager._train_step = once


async def main(args):
    row = json.loads(Path(bench.__file__).with_name("sft.jsonl").read_text().splitlines()[0])
    with tempfile.TemporaryDirectory() as scratch:
        directory = Path(scratch)
        log = directory / "probe.jsonl"
        os.environ.update(PROPAGATION_LOG=str(log), ARENO_CCE="0", SINGLE_CHANGE=str(int(args.single)))
        trainer = bench.create_trainer(args, directory / "events")
        try:
            batch = bench.sft_batch(trainer.get_tokenizer(), row, args.context)
            result = trainer.train(batch, bench.sft_loss_fn, mini_bs=1)
            assert result["grad_norm"] > 0 and result["sft_target_tokens"] == 64
            info, *records = map(json.loads, log.read_text().splitlines())
            expected = 1 + 2 * min(records[0]["variants"], 16) if args.single else 10
            assert info["path"] == args.path and len(records) == expected
            bench.emit(**info)
            for record in records:
                bench.emit(**record)
        finally:
            trainer.close()


if __name__ == "__mp_main__" and "PROPAGATION_LOG" in os.environ:
    observe()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("context", type=int, choices=(256, 1024))
    parser.add_argument("--single", action="store_true", help="Swap one observed dX value at a time")
    parser.set_defaults(seed=588, path="707", model=os.environ["MODEL"])
    asyncio.run(main(parser.parse_args()))
