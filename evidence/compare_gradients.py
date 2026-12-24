"""Compare real first-update gradients before clipping. All tensors are read from safetensors on CPU."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    files = sorted(args.directory.glob("*.safetensors"))
    if len(files) < 2:
        raise SystemExit("Missing comparison files")
    ref = load_file(args.directory / "oracle.safetensors")
    failed = []
    for f in files:
        if f.stem == "oracle":
            continue
        tensors = load_file(f)
        if tensors.keys() != ref.keys():
            raise ValueError("Different trainable parameter sets")
        delta = 0.0
        denom = 0.0
        rel = {}
        for name, target in ref.items():
            value = tensors[name]
            if value.shape != target.shape or not torch.isfinite(value).all() or not torch.isfinite(target).all():
                raise ValueError(f"{f.stem}: incompatible or non-finite tensor {name}")
            if name == "logp":
                continue
            err = (value.double() - target.double()).square().sum().item()
            norm = target.double().square().sum().item()
            delta += err
            denom += norm
            if norm:
                rel[name] = (err / norm) ** 0.5
            elif err:
                raise ValueError(f"{f.stem}: nonzero gradient for {name}")
        values = tensors["logp"]
        expected = ref["logp"]
        grad_rel = (delta / denom) ** 0.5
        loss = -values[-64:].mean()
        ref_loss = -expected[-64:].mean()
        ok = (
            torch.allclose(values, expected, atol=1e-2, rtol=1e-2)
            and torch.allclose(loss, ref_loss, atol=1e-2, rtol=1e-2)
            and grad_rel <= 0.02
        )
        worst = max(rel, key=rel.get)
        outside = {k: v for k, v in rel.items() if v > 0.02}
        print(
            json.dumps(
                dict(
                    path=f.stem,
                    grad_count=len(ref) - 1,
                    nonzero=len(rel),
                    logp_max_abs=(values - expected).abs().max().item(),
                    loss_error=(loss - ref_loss).abs().item(),
                    reference_loss=ref_loss.item(),
                    grad_abs_l2=delta**0.5,
                    reference_grad_l2=denom**0.5,
                    grad_rel_l2=grad_rel,
                    max_per_param=rel[worst],
                    worst_key=worst,
                    worst_ref_norm=ref[worst].double().norm().item(),
                    above_two_percent=outside,
                    global_passed=ok,
                ),
                allow_nan=False,
            )
        )
        if not ok:
            failed.append(f.stem)
    if failed:
        raise SystemExit(f"Review failed calibrations: {failed}")


if __name__ == "__main__":
    main()
