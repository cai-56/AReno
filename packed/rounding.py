"""Minimum error of a single BF16 gradient relative to a sum of microbatch gradients."""

import argparse
import json
import math
from pathlib import Path

import torch
from numeric import read


def compare(a, b):
    rounded = a.bfloat16().float()
    assert torch.equal(b, b.bfloat16().float())
    different = a != b
    lower = (a.double() - rounded.double()).square().sum().item()
    actual = (a.double() - b.double()).square().sum().item()
    assert 0 <= lower <= actual
    return dict(
        entries=a.numel(),
        active=int(a.count_nonzero()),
        not_bf16=int((a != rounded).sum()),
        different=int(different.sum()),
        nearest=int((b == rounded).sum()),
        norm2=a.double().square().sum().item(),
        floor2=lower,
        actual2=actual,
    )


def main(args):
    torch.set_num_threads(1)
    dest = args.out / f"rounding-{args.seed}.jsonl"
    if dest.exists():
        return
    meta, scores, packed = read(args.work / f"ref-m4-{args.seed}.safetensors")
    rows = []
    for layout in ("m1", "m2"):
        initial, values, accumulated = read(args.work / f"ref-{layout}-{args.seed}.safetensors")
        assert initial["before"] == meta["before"] and initial["upstream"] == meta["upstream"]
        assert packed.keys() == accumulated.keys()
        stats = [compare(accumulated[k], packed[k]) for k in sorted(packed)]
        totals = {key: math.fsum(s[key] for s in stats) for key in stats[0]}
        rows.append(
            dict(
                seed=args.seed,
                source=layout,
                grouped=meta["gradients"],
                accumulated=initial["gradients"],
                max_logp=(scores - values).abs().max().item(),
                **totals,
            )
        )
    with dest.open("x", encoding="utf-8", newline="\n") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int)
    main(p.parse_args())
