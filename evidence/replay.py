"""Replay a real frozen Qwen3 head with the same hidden states and packed target layout."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from areno.engine.runtime import logprobs
from audit_projection import Case, compare, materialized, measure


def inspect_targets(path, case, tokens, cu, score, expected):
    """Separate untimed pass. Keep the projection shape and mask of the full update."""
    x, w, y, g = case.hidden, case.weight, case.labels, case.upstream
    active = g.nonzero().flatten()

    def dense(oracle):
        logits = F.linear(x[None], w)
        if oracle:
            v = logits[0, :-1].float().log_softmax(-1).gather(1, y[:, None]).flatten()
            torch.testing.assert_close(v, expected, atol=1e-5, rtol=1e-5)
        else:
            v = logprobs.packed_next_token_logprobs(logits, tokens, cu)
        dx, dz = torch.autograd.grad(v, (x, logits), g)
        return dx, dz[0, active, y[active]].cpu().tolist()

    ref, true_target = dense(True)
    if path in ("base", "fixed"):
        dx, target = dense(False)
    else:
        dx = case.evaluate(score)["dx"]
        # Tiled implementations never expose the full logits gradient.
        target = [None] * len(active)
    assert dx[-1].count_nonzero() == 0
    err = (dx[active].double() - ref[active].double()).norm(dim=1).cpu().tolist()
    norm = ref[active].double().norm(dim=1).cpu().tolist()
    return [
        dict(
            position=i,
            reference_logp=p,
            dx_abs_l2=e,
            dx_ref_l2=n,
            reference_dz_target=tr,
            dz_target=t,
        )
        for i, p, e, n, tr, t in zip(
            active.tolist(), expected[active].tolist(), err, norm, true_target, target, strict=True
        )
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", choices=("base", "fixed", "701", "707"))
    parser.add_argument("example", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    example = load_file(args.example, device="cuda:0")
    x = example["hidden"].requires_grad_()
    tokens = example["tokens"].reshape(1, -1).long()
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as f:
        w = f.get_tensor("model.embed_tokens.weight").cuda()
    assert x.shape == (1024, 1024) and w.shape == (151936, 1024)
    assert x.dtype == w.dtype == torch.bfloat16
    torch.manual_seed(588)
    for tag, lengths in (("sft", [1024]), ("packed", [1, 2, 257, 1, 32, 731])):
        # Establish targets directly from Python row boundaries, independently
        # of either implementation's mask or searchsorted position mapping.
        ends = [0]
        positions = []
        for length in lengths:
            positions.extend(range(ends[-1], ends[-1] + length - 1))
            ends.append(ends[-1] + length)
        assert ends[-1] == x.size(0)
        cu = torch.tensor(ends, dtype=torch.int32, device=x.device)
        indices = torch.tensor(positions, device=x.device)
        labels = tokens[0, indices + 1]

        def reference(hidden, weight, y):
            return materialized(hidden[indices], weight, y)

        def score(hidden, weight, y):
            if args.path == "701":
                return logprobs.packed_cce_logprobs(hidden[None], tokens, cu, weight)
            if args.path == "707":
                return logprobs.packed_cut_logprobs(
                    hidden[None], tokens, cu, SimpleNamespace(weight=weight, vocab_start=0)
                )
            return logprobs.packed_next_token_logprobs(F.linear(hidden[None], weight), tokens, cu)

        if tag == "sft":
            g = example["upstream"]
            assert (g[:-64] == 0).all() and (g[-64:] == -1 / 64).all()
            torch.testing.assert_close(reference(x, w, labels), example["logp"], atol=1e-5, rtol=1e-5)
        else:
            g = torch.randn(labels.numel(), device=x.device)
            g[::5] = 0
        case = Case(x, w, labels, g)
        result = compare(case, score, reference=reference)
        with torch.no_grad():
            scores = score(x, w, labels)
            ref = reference(x, w, labels)
            targets = g != 0
            max_abs = (scores[targets] - ref[targets]).abs().max().item()
            confident = ref > -1e-3
            confidence_count = int(confident.sum())
            confident_error = (scores[confident] - ref[confident]).abs().max().item() if confidence_count else None
        del ref, scores, confident, targets
        profile = measure(case, score) if tag == "sft" else None
        targets = inspect_targets(args.path, case, tokens, cu, score, example["logp"]) if tag == "sft" else []
        print(
            json.dumps(
                dict(
                    path=args.path,
                    layout=tag,
                    lengths=lengths,
                    actions=len(positions),
                    active_logp_max_abs=max_abs,
                    confident_count=confidence_count,
                    confident_max_abs=confident_error,
                    candidate=profile,
                    **result,
                    supervised_positions=targets,
                ),
                allow_nan=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
