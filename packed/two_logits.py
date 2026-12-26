"""Two BF16 logits on CPU. Change dLoss/dlogp without changing the inputs."""

import json

import torch

from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs


def check():
    z = torch.tensor([[0, -5.53125]] * 2, dtype=torch.bfloat16, requires_grad=True)
    y = torch.zeros(2, dtype=torch.long)
    upstream = torch.tensor([-1 / 128, -1 / 121])
    native = z.float().log_softmax(-1)[:, 0]
    route = vocab_parallel_selected_logprobs(z, y)
    expected = torch.autograd.grad(native, z, upstream)[0]
    got = torch.autograd.grad(route, z, upstream)[0]
    assert native[0] == native[1] and route[0] == route[1]
    assert (expected[:, 0] < 0).all()
    for i, denom in enumerate((128, 121)):
        row = dict(
            denominator=denom,
            reference=expected[i].tolist(),
            actual=got[i].tolist(),
            logp=route[i].item(),
            ref_logp=native[i].item(),
        )
        print("AUDIT", json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    check()
