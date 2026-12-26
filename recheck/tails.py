"""Probe rounding of a long tail of small logits independently of a model."""

import argparse
import json
import math
import time

import torch

from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs as select

VOCABS = (8193, 16385, 32768, 65536, 151936)


def rows(device):
    gen = torch.Generator().manual_seed(588)
    for v in VOCABS:
        idx = torch.arange(12, device=device)
        labels = torch.tensor([0, 1, 8191, 8192, v // 2, v - 1] * 2, device=device)
        weights = torch.randn(12, generator=gen)
        weights[1::5] = 0
        for mode, g in [("binary", torch.tensor([1.0, -0.5, 0.25] * 4)), ("signed", weights)]:
            g = g.to(device)
            for dtype in (torch.float32, torch.bfloat16):
                z = torch.zeros(12, v, dtype=dtype, device=device)
                z[idx, labels] = (idx + 14).to(dtype)
                z.requires_grad_()
                ref = z.float().log_softmax(-1).gather(1, labels[:, None]).flatten()
                val = select(z, labels)
                a = torch.autograd.grad(ref, z, g)[0]
                b = torch.autograd.grad(val, z, g)[0]
                err = (b.double() - a.double()).norm(dim=1)
                norm = a.double().norm(dim=1)
                for j in range(12):
                    extra = (v - 1) * math.exp(-14 - j)
                    yield dict(
                        dtype=str(dtype),
                        width=v,
                        mode=mode,
                        column=int(labels[j]),
                        margin=14 + j,
                        upstream=float(g[j]),
                        analytic_logp=-math.log1p(extra),
                        analytic_target=float(g[j]) * extra / (1 + extra),
                        reference_logp=float(ref[j].detach()),
                        candidate_logp=float(val[j].detach()),
                        reference_target=float(a[j, labels[j]]),
                        candidate_target=float(b[j, labels[j]]),
                        absolute=float(err[j]),
                        reference_norm=float(norm[j]),
                    )


def workspace():
    # Additional forward-only footprint above already-live BF16 logits.
    torch.manual_seed(588)
    for n in (1, 8, 32, 256):
        z = torch.randn(n, 151936, dtype=torch.bfloat16, device="cuda")
        y = torch.randint(z.shape[1], (n,), device="cuda")
        before = z.clone()
        expected = z.float().log_softmax(-1).gather(1, y[:, None]).flatten()
        for _ in range(2):
            select(z, y)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        live = torch.cuda.memory_allocated()
        times = []
        for _ in range(10):
            start = time.perf_counter()
            result = select(z, y)
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            del result
        peak = torch.cuda.max_memory_allocated()
        val = select(z, y)
        assert torch.equal(z, before)
        yield dict(rows=n, width=151936, ms=times, extra=peak - live, max_abs=float((expected - val).abs().max()))
        del z, y, before, expected, val


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--workspace", action="store_true")
    args = parser.parse_args()
    source = workspace() if args.workspace else rows("cpu" if args.cpu else "cuda")
    for row in source:
        print(json.dumps(row, allow_nan=False))
