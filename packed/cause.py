"""Post-hoc probes of the original packed scorer on one retained graph per seed."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import bench_trainer as bench
import torch
import update
from numeric import digest, fingerprint

from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs


def stats(d, ref, labels):
    error = d.float() - ref.float()
    target = error.gather(1, labels)
    error.scatter_(1, labels, 0)
    return dict(
        target=target.double().norm().item(),
        other=error.double().norm().item(),
        target_count=int(target.count_nonzero()),
        other_count=int(error.count_nonzero()),
    )


def variants(x, y):
    """Use the real selected backward and an independent PyTorch backward."""
    z = x.detach().requires_grad_()
    scores = vocab_parallel_selected_logprobs(z, y)
    labels = y[:, None]
    reference = z.float().log_softmax(-1).gather(1, labels).flatten()
    p = scores.detach().exp()
    trials = []
    for k in (64, 120, 121, 122, 127, 128, 129, 256):
        g = torch.full_like(scores, -1 / k)
        a = torch.autograd.grad(scores, z, g, retain_graph=True)[0]
        b = torch.autograd.grad(reference, z, g, retain_graph=True)[0]
        src = a.gather(1, labels)
        dst = b.gather(1, labels)
        split = (-p * g).bfloat16() + g.bfloat16()
        assert torch.equal(src.flatten(), split)
        lost = (src == 0) & (dst != 0)
        trials.append(
            dict(
                k=k,
                lost=int(lost.sum()),
                zeros=(src == 0).flatten().nonzero().flatten().tolist(),
                ref_zeros=(dst == 0).flatten().nonzero().flatten().tolist(),
                ref_nonzero=int(dst.count_nonzero()),
                reference=b.double().norm().item(),
                **stats(a, b, labels),
            )
        )
        if k == 121:
            target = ((1 - p) * g).bfloat16().unsqueeze(1)
            cases = dict(
                oracle=b,
                base=a,
                erased=a.scatter(1, labels, torch.where(lost, dst, src)),
                targets=a.scatter(1, labels, dst),
                others=b.scatter(1, labels, src),
                residual=a.scatter(1, labels, target),
            )
            details = dict(
                probability=p.tolist(),
                logp=scores.detach().tolist(),
                ref_logp=reference.detach().tolist(),
                actual=src.flatten().tolist(),
                expected=dst.flatten().tolist(),
                residual=target.flatten().tolist(),
            )
    return trials, details, cases


def replay(worker, z, tokens, cu, spec):
    """Measure all interventions before running the original scorer on the live graph."""
    params = dict(sorted(worker.adapter_registry.named_parameters()))
    assert len(params) == 392 and all(p.requires_grad and p.grad is None for p in params.values())

    def state():
        weights = {k: p.detach().cpu() for k, p in params.items()}
        accum = {k: p.main_grad.cpu() for k, p in params.items() if getattr(p, "main_grad", None) is not None}
        assert all(t.count_nonzero() == 0 for t in accum.values())
        return digest(weights), digest(accum)

    initial = state()
    (pack,) = spec["packs"]
    ends = cu.tolist()
    assert ends == pack["ends"] and fingerprint(tokens.flatten().tolist()) == pack["tokens"]
    assert z.shape == (1, 4096, 151936) and z.requires_grad and z.dtype == torch.bfloat16
    valid = [i for i in range(4096) if i + 1 not in ends]
    positions = torch.tensor([valid[i] for i in pack["active"]], device=z.device)
    assert positions.numel() == 121 and pack["active"] == spec["active"]
    labels = tokens.reshape(-1)[positions + 1].long()
    trials, details, cases = variants(z.detach()[0, positions], labels)

    def backward(entries):
        dz = torch.zeros_like(z)
        dz[0, positions] = entries
        gradients = torch.autograd.grad(z, tuple(params.values()), dz, retain_graph=True)
        out = {}
        for (key, param), grad in zip(params.items(), gradients, strict=True):
            base = getattr(param, "main_grad", None)
            if base is not None:
                grad = base.detach().clone().add_(grad.float())
            out[key] = grad.float().detach().cpu()
        return out

    ref = backward(cases["oracle"])
    results = {}
    for name, dz in cases.items():
        value = ref if name == "oracle" else backward(dz)
        norms = []
        for key in ref:
            a, b = ref[key].double(), value[key].double()
            norms.append([a.norm().item(), (a - b).norm().item()])
        results[name] = dict(gradients=digest(value), norms=norms, **stats(dz, cases["oracle"], labels[:, None]))
    assert initial == state() and all(p.grad is None for p in params.values())
    active = cases["base"]

    def check_actual(dz):
        assert torch.equal(dz[0, positions], active)
        assert dz.count_nonzero() == active.count_nonzero()
        observed["checked"] = True

    observed = dict(before=initial[0], trials=trials, details=details, results=results)
    z.register_hook(check_actual)
    return observed


def observe():
    from areno.engine import training

    directory = Path(os.environ["CAUSE_DIR"])
    spec = json.loads((directory / "spec.json").read_text())
    train = training.TrainingManager._train_step
    accumulate = training.TrainingManager._accumulate_main_gradients
    original = training.packed_next_token_logprobs
    record = {}

    def step(manager, *args, **kwargs):
        def probe(z, tokens, cu):
            nonlocal record
            assert not record
            record = replay(manager.worker, z, tokens, cu, spec)
            scores = original(z, tokens, cu)
            record["scores"] = digest({"logp": scores.detach().cpu()})

            def upstream(g):
                expected = torch.zeros_like(g)
                expected[spec["active"]] = -1 / 121
                assert torch.equal(expected, g)
                record["upstream"] = digest({"vjp": g.cpu()})

            scores.register_hook(upstream)
            return scores

        training.packed_next_token_logprobs = probe
        try:
            return train(manager, *args, **kwargs)
        finally:
            training.packed_next_token_logprobs = original

    def snapshot(manager):
        accumulate(manager)
        params = dict(manager.worker.adapter_registry.named_parameters())
        actual = {k: p.main_grad.cpu() for k, p in params.items()}
        assert digest(actual) == record["results"]["base"]["gradients"]
        (directory / "result.json").write_text(json.dumps(record, allow_nan=False))

    training.TrainingManager._train_step = step
    training.TrainingManager._accumulate_main_gradients = snapshot


def main(args):
    from transformers import AutoTokenizer

    batch, indices = update.inputs(
        AutoTokenizer.from_pretrained(args.model, local_files_only=True), update.examples(), "uneven"
    )
    spec = update.describe(batch, indices, 4)
    (args.tmp / "spec.json").write_text(json.dumps(spec))
    os.environ["CAUSE_DIR"] = str(args.tmp)
    trainer = bench.create_trainer(args, args.tmp / "events")
    try:
        s = trainer.train(batch, bench.sft_loss_fn, mini_bs=4, gradient_accumulation_steps=1)
        record = json.loads((args.tmp / "result.json").read_text())
        assert record["checked"] and s["adapter_version"] == 1 and s["sft_target_tokens"] == 121
        inputs = fingerprint([r.tokens for r in batch])
        bench.emit(**record, seed=args.seed, inputs=inputs, loss=s["sft_loss"], grad_norm=s["grad_norm"])
    finally:
        trainer.close()


if __name__ == "__mp_main__" and "CAUSE_DIR" in os.environ:
    observe()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int)
    p.add_argument("model")
    p.add_argument("tmp", type=Path)
    p.set_defaults(path="base")
    main(p.parse_args())
