"""Stress test, outside timed loops. Every projection is exact in either input dtype."""

import argparse
import importlib
import json
import math

import torch

from audit_projection import compare, confidence_case, materialized, native


def analytic(case, gap, score):
    # The common offset drops out. Use the 127 identical non-target rows
    # to compute a separate, scalar FP64 reference without a softmax.
    other, runner = math.exp(-32), math.exp(-gap)
    rest = 127 * other + runner
    denom = 1 + rest
    true_dx = (127 * 32 * other + gap * runner) / denom
    true_dw = torch.tensor([-other] * 127 + [-runner, rest], dtype=torch.float64) / denom
    observed = case.evaluate(score)
    delta = observed["dw"].flatten().cpu().double() - true_dw
    return dict(
        logp_abs=abs(observed["logp"].item() + math.log1p(rest)),
        dx_rel_l2=abs(observed["dx"].item() - true_dx) / true_dx,
        dw_rel_l2=(delta.norm() / true_dw.norm()).item(),
        target_grad=observed["dw"][-1].item(),
        true_target_grad=rest / denom,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiled")
    args = parser.parse_args()
    score = native
    if args.tiled:
        module, attr = args.tiled.split(":")
        score = getattr(importlib.import_module(module), attr)
    torch.set_float32_matmul_precision("highest")
    failures = 0
    for dtype in (torch.float32, torch.bfloat16):
        for gap in (4, 6, 8, 10, 12, 14, 16):
            for offset in (0, 4, 8, 16, 32, 64):
                case = confidence_case(offset, dtype, "cuda")
                with torch.no_grad():
                    case.weight[127] = offset - gap
                result = compare(case, score)
                result["reference_vs_analytic"] = analytic(case, gap, materialized)
                result["candidate_vs_analytic"] = analytic(case, gap, score)
                failures += int(not result["passed"])
                print(json.dumps({"offset": offset, "gap": gap, "dtype": str(dtype), **result}), flush=True)
    if failures:
        raise SystemExit(f"Outside tolerance on {failures} of 84 stress cases")


if __name__ == "__main__":
    main()
