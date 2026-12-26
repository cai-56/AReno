"""Diagnose one masked, frozen-head VJP without changing any training updates."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from areno.engine.runtime.logprobs import _selected_logprobs_components, packed_next_token_logprobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("example", type=Path)
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    data = load_file(args.example, device="cuda:0")
    with safe_open(args.model / "model.safetensors", framework="pt", device="cpu") as f:
        w = f.get_tensor("model.embed_tokens.weight").cuda()
    x = data["hidden"].detach().requires_grad_()
    g = data["upstream"]
    tokens = data["tokens"].reshape(1, -1).long()
    y = tokens[0, 1:]
    assert x.shape == (1024, 1024) and w.shape == (151936, 1024)
    assert (g[:-64] == 0).all() and (g[-64:] == -1 / 64).all()
    z = torch.nn.functional.linear(x[None], w)
    ref = z[0, :-1].float().log_softmax(-1).gather(1, y[:, None]).flatten()
    torch.testing.assert_close(ref, data["logp"], atol=1e-5, rtol=1e-5)
    cu = torch.tensor([0, 1024], device="cuda", dtype=torch.int32)
    actual = packed_next_token_logprobs(z, tokens, cu)
    dx0, dz0 = torch.autograd.grad(ref, (x, z), g, retain_graph=True)
    dx, dz = torch.autograd.grad(actual, (x, z), g, retain_graph=True)
    i = g.nonzero().flatten()
    j = y[i]
    # A counterfactual gradient at the same projection. Only replace the 64
    # target entries, leaving every non-target derivative untouched.
    replaced = dz.clone()
    replaced[0, i, j] = dz0[0, i, j]
    dx1 = torch.autograd.grad(z, x, replaced)[0]
    with torch.no_grad():
        scores, maximum, denom, _, _ = _selected_logprobs_components(z[0, i], j, 0, None, 1)
        assert torch.equal(scores, actual[i])
        independent = -z[0, i].float().log_softmax(-1).amax(-1)
        fixed_prob = (z[0, i, j].float() - maximum - independent).exp()
        predicted = ((1 - fixed_prob) * g[i]).to(z.dtype)
        out = dict(
            positions=len(i),
            changed_denominators=int((denom != independent).sum()),
            max_denom_delta=float((denom - independent).abs().max()),
            changed_logit_grads=int((dz != dz0).sum()),
            changed_targets=int((dz[0, i, j] != dz0[0, i, j]).sum()),
            wrong_targets_with_ref_denom=int((predicted != dz0[0, i, j]).sum()),
            dz_abs=float((dz[0, i].double() - dz0[0, i].double()).norm()),
            dz_after=float((replaced[0, i].double() - dz0[0, i].double()).norm()),
            dx_abs=float((dx.double() - dx0.double()).norm()),
            dx_after=float((dx1.double() - dx0.double()).norm()),
            dx_reference=float(dx0.double().norm()),
        )
    print(json.dumps(out, allow_nan=False))


if __name__ == "__main__":
    main()
