"""Revisit two selected controls with the PR's unmodified audit and a decimal reference."""

import argparse
import decimal
import json
import math

import torch
from margin import operator

from audit_projection import Case, compare


def exact(vocab, gap):
    with decimal.localcontext() as ctx:
        ctx.prec = 60
        e = decimal.Decimal(gap).exp()
        scale = e + vocab - 1
        target = (e / scale - 1) / 64
        return float((e / scale).ln()), float(target)


def spot(path, device, dtype, vocab, gap, label):
    # Construct a full [V,H] weight but put the only nonzero activation on
    # the *last* channel. This independently checks the first-channel sweep.
    x = torch.zeros(1, 64, device=device, dtype=dtype)
    w = torch.zeros(vocab, 64, device=device, dtype=dtype)
    x[0, -1] = 1
    w[label, -1] = gap
    case = Case(
        x.requires_grad_(),
        w.requires_grad_(),
        torch.tensor([label], device=device),
        torch.tensor([-1 / 64], device=device),
    )
    fn = operator(path)
    observed = case.evaluate(fn)
    ideal, target = exact(vocab, gap)
    row = compare(case, fn)
    assert math.isfinite(row["dw_abs_l2"])
    return dict(
        path=path,
        dtype=str(dtype).split(".")[-1],
        width=vocab,
        gap=gap,
        column=label,
        exact_logp=ideal,
        exact_target=target,
        actual_target=observed["dw"][label, -1].item(),
        **row,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", choices=("base", "revised", "701", "707"))
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    for dtype in (torch.float32, torch.bfloat16):
        for vocab, gap in ((32768, 20), (151936, 25)):
            for label in (0, 8192, vocab - 1):
                row = spot(args.path, "cuda", dtype, vocab, gap, label)
                print("AUDIT " + json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
