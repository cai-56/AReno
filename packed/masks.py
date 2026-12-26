"""CPU-only check of grouped SFT examples, response masks and the upstream VJP."""

import json
import sys

import torch
from transformers import AutoTokenizer
from update import describe, examples, fingerprint, inputs

from areno.api.backend.cuda.losses import sft_loss_fn
from areno.api.backend.cuda.training import annotate_sft_token_mean_packs, make_train_pack, sft_target_token_count
from areno.engine.runtime.train_step import _pack_train_data


def check(batch, active, mini):
    spec = describe(batch, active, mini)
    groups = [batch[i : i + mini] for i in range(0, len(batch), mini)]
    counts = [sft_target_token_count(g) for g in groups]
    packs = [make_train_pack(g) for g in groups]
    annotate_sft_token_mean_packs(packs, counts, gradient_accumulation_steps=len(groups))
    assert sum(counts) == spec["total"]
    gradients = []
    for pack, desc in zip(packs, spec["packs"], strict=True):
        p = _pack_train_data(pack)
        assert p["train_cu_seqlens"].tolist() == desc["ends"]
        assert fingerprint(p["input_ids"].flatten().tolist()) == desc["tokens"]
        mask = p["packed_response_mask"]
        assert mask.nonzero().flatten().tolist() == desc["active"]
        scores = torch.linspace(-2, 0, len(mask), requires_grad=True)
        loss, stats = sft_loss_fn(p, scores)
        assert stats["sft_target_tokens"].item() == len(desc["active"])
        gradients.append(torch.autograd.grad(loss / len(groups), scores)[0])
    grad = torch.cat(gradients)
    expected = torch.zeros_like(grad)
    expected[spec["active"]] = -1.0 / spec["total"]
    assert torch.equal(grad, expected)
    return dict(
        inputs=fingerprint([s.tokens for s in batch]),
        mask=fingerprint(spec["active"]),
        count=len(grad),
        targets=spec["total"],
    )


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1], local_files_only=True)
    data = examples()
    for step in range(12):
        rows = data[4 * step :]
        checks = [check(*inputs(tok, rows, f"m{k}"), k) for k in (1, 2, 4)]
        assert checks[0] == checks[1] == checks[2]
        print(json.dumps(dict(layout="grouped", step=step + 1, **checks[0])))
    for layout in ("long", "uneven"):
        row = check(*inputs(tok, data, layout), 1 if layout == "long" else 4)
        print(json.dumps(dict(layout=layout, step=1, **row)))


if __name__ == "__main__":
    main()
