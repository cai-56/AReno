"""One active output row, with exact real-arithmetic and materialized FP32 controls."""

import argparse
import json
import math

import torch
from torch.nn.functional import linear


def operator(path):
    if path == "701":
        from areno.accel.cce import linear_selected_logprobs

        return linear_selected_logprobs
    if path == "707":
        from areno.accel.cce import cut_logprobs

        return cut_logprobs
    from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs

    return lambda x, w, y: vocab_parallel_selected_logprobs(linear(x, w), y)


def trial(fn, dtype, width, gap, column):
    # The only nonzero product is exactly representable. Tiling the dot
    # product cannot change it. Make dX and the entire dW observable.
    x = torch.zeros(1, 64, dtype=dtype, device="cuda")
    w = torch.zeros(width, 64, dtype=dtype, device="cuda")
    x[0, 0] = 1
    w[column, 0] = gap
    label = torch.tensor([column], device="cuda")
    x.requires_grad_()
    w.requires_grad_()
    g = torch.tensor([-1 / 64], device="cuda")
    ref = linear(x, w).float().log_softmax(-1).gather(1, label[:, None]).flatten()
    got = fn(x, w, label)
    assert got.shape == ref.shape and got.dtype == ref.dtype == torch.float32
    expected = torch.autograd.grad(ref, (x, w), g)
    actual = torch.autograd.grad(got, (x, w), g)
    tail = (width - 1) * math.exp(-gap)
    dy = (-1 / 64) * tail / (1 + tail)
    result = dict(
        dtype=str(dtype).split(".")[-1],
        width=width,
        gap=gap,
        column=column,
        logp=[ref.item(), got.item(), -math.log1p(tail)],
        target=[expected[1][column, 0].item(), actual[1][column, 0].item(), dy],
    )
    # Retain complete tensor norms. An extremely small denominator can make
    # the usual relative metric misleading; the extra control is descriptive.
    for name, a, b in zip(("dx", "dw"), expected, actual, strict=True):
        assert a.shape == b.shape and a.dtype == b.dtype == dtype
        a, b = a.double(), b.double()
        exact = torch.zeros_like(a)
        if name == "dx":
            exact[0, 0] = dy * gap
        else:
            exact[:, 0] = -dy / (width - 1)
            exact[column, 0] = dy
        result[name] = [
            a.norm().item(),
            (b - a).norm().item(),
            exact.norm().item(),
            (a - exact).norm().item(),
            (b - exact).norm().item(),
        ]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", choices=("base", "revised", "701", "707"))
    path = p.parse_args().path
    fn = operator(path)
    torch.backends.cuda.matmul.allow_tf32 = False
    for dtype in (torch.float32, torch.bfloat16):
        for width in (32768, 65536, 151936):
            for column in (0, 8192, width - 1):
                for gap in range(12, 26):
                    row = trial(fn, dtype, width, gap, column)
                    print("AUDIT " + json.dumps(dict(path=path, **row), allow_nan=False))


if __name__ == "__main__":
    main()
