"""Tiny standalone probe for #707. Run from that checkout with PYTHONPATH=."""

import json

import torch
import torch.nn.functional as F

from areno.accel.cce import cut_logprobs
from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs


def probe(vocab, hidden, shift, dtype):
    x = torch.zeros(1, hidden, device="cuda", dtype=dtype)
    x[0, 0] = 1
    w = torch.zeros(vocab, hidden, device="cuda", dtype=dtype)
    w[:, 0] = shift - 32
    w[-2, 0], w[-1, 0] = shift - 12, shift
    x.requires_grad_()
    w.requires_grad_()
    y = torch.tensor([vocab - 1], device="cuda")
    ref = F.linear(x, w).float().log_softmax(-1)[:, -1]
    dx, dw = torch.autograd.grad(ref.sum(), (x, w))

    def errors(value):
        gx, gw = torch.autograd.grad(value.sum(), (x, w))
        result = {"logp_abs": (value - ref).abs().item(), "target_grad": gw[-1, 0].item()}
        for key, actual, expected in (("dx", gx, dx), ("dw", gw, dw)):
            absolute = (actual.double() - expected.double()).norm().item()
            result[key + "_abs_l2"] = absolute
            result[key + "_rel_l2"] = absolute / expected.double().norm().item()
        return result

    native = errors(vocab_parallel_selected_logprobs(F.linear(x, w), y))
    repeats = [errors(cut_logprobs(x, w, y)) for _ in range(10)]
    print(
        json.dumps(
            dict(
                vocab=vocab,
                hidden=hidden,
                shift=shift,
                dtype=str(dtype),
                logp=ref.item(),
                reference_target_grad=dw[-1, 0].item(),
                native=native,
                tiled=repeats[0],
                runs=len(repeats),
                identical=all(r == repeats[0] for r in repeats),
                max_dw_rel=max(r["dw_rel_l2"] for r in repeats),
            ),
            allow_nan=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    for dtype in (torch.float32, torch.bfloat16):
        for v, h in ((129, 1), (128, 1), (129, 1024)):
            for shift in (0, 32):
                probe(v, h, shift, dtype)
