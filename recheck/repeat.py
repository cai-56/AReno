"""Repeat real frozen-head VJPs with the input, weights and upstream gradient fixed."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import matrix


def profile(name, folder):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file

    from areno.engine.runtime import logprobs as op

    def digest(t):
        return hashlib.sha256(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()

    with safe_open(Path(os.environ["MODEL"]) / "model.safetensors", framework="pt", device="cpu") as f:
        weight = f.get_tensor("model.embed_tokens.weight").cuda()
    for n in (256, 1024):
        state = load_file(folder / f"{n}.safetensors", device="cuda:0")
        x = state["hidden"].detach().requires_grad_()
        tokens = state["tokens"].reshape(1, -1).long()
        g = state["upstream"]
        cu = torch.tensor([0, n], device="cuda", dtype=torch.int32)
        assert x.shape == (n, 1024) and tokens.shape == (1, n)
        assert (g[:-64] == 0).all() and (g[-64:] == -1 / 64).all()
        inputs = hashlib.sha256(json.dumps(tokens.tolist()).encode()).hexdigest()
        saved = [
            s
            for s in (matrix.HERE / "raw" / f"sft-base-{n}-1.jsonl").read_text().splitlines()
            if json.loads(s).get("step") == 1
        ]
        assert len(saved) == 1 and inputs == json.loads(saved[0])["inputs"]
        reference = (x @ weight.T)[:-1].float().log_softmax(-1).gather(1, tokens[0, 1:, None]).flatten()
        torch.testing.assert_close(reference, state["logp"], rtol=1e-5, atol=1e-5)
        expected = torch.autograd.grad(reference, x, g)[0]
        scale = expected.double().norm().item()
        key = (digest(x), digest(g), digest(weight))

        def vjp():
            if name == "701":
                values = op.packed_cce_logprobs(x[None], tokens, cu, weight)
            elif name == "707":
                values = op.packed_cut_logprobs(x[None], tokens, cu, SimpleNamespace(weight=weight, vocab_start=0))
            else:
                values = op.packed_next_token_logprobs(x[None] @ weight.T, tokens, cu)
            dx = torch.autograd.grad(values, x, g)[0]
            assert dx[-1].count_nonzero() == 0 and dx[:-65].count_nonzero() == 0
            return values.detach(), dx

        for i in range(12):
            scores, dx = vjp()
            if i == 2:
                first = dx.clone()
            row = dict(
                path=name,
                context=n,
                inputs=inputs,
                hidden_sha=key[0],
                upstream_sha=key[1],
                weight_sha=key[2],
                step=i + 1,
                phase="warmup" if i < 2 else "measured",
                score_sha=digest(scores),
                dx_sha=digest(dx),
                ref_dx_sha=digest(expected),
                dx_ref_l2=scale,
                dx_abs_l2=(dx.double() - expected.double()).norm().item(),
                logp_max_abs=float((scores - reference.detach()).abs().max()),
                changed_from_first=int((dx != first).sum()) if i >= 2 else None,
                difference_l2=(dx.double() - first.double()).norm().item() if i >= 2 else None,
            )
            print("AUDIT " + json.dumps(row, allow_nan=False), flush=True)
        assert key == (digest(x), digest(g), digest(weight))


def launch():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for n in (256, 1024):
            filename = folder / f"{n}.safetensors"
            if n == 1024 and os.environ.get("EXAMPLE"):
                filename.symlink_to(Path(os.environ["EXAMPLE"]).resolve())
                continue
            matrix.wait_for_device()
            output = folder / str(n)
            output.mkdir()
            subprocess.run(
                [
                    "bash",
                    str(matrix.HERE / "record.sh"),
                    "step",
                    "oracle",
                    f"capture-{n}",
                    "--capture",
                    str(output / "oracle.safetensors"),
                    "--steps",
                    "1",
                    "--context",
                    str(n),
                ],
                env=dict(os.environ, OUT=str(output)),
                check=True,
            )
            filename.symlink_to(output / "replay" / "input.safetensors")
        for name in ("base", "revised", "701", "707"):
            matrix.wait_for_device()
            src = Path.cwd() / ("pr" + name if name.isdigit() else name)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), str(matrix.HERE)]))
            destination = matrix.OUT / f"repeat-{name}.jsonl"
            with destination.with_suffix(".txt").open("w") as log:
                p = subprocess.run(
                    [sys.executable, "-u", __file__, name, tmp], stdout=log, stderr=subprocess.STDOUT, env=env
                )
            lines = destination.with_suffix(".txt").read_text().splitlines()
            if p.returncode:
                print(*lines[-20:], sep="\n", file=sys.stderr)
                p.check_returncode()
            rows = [json.loads(line[6:]) for line in lines if line.startswith("AUDIT ")]
            assert len(rows) == 24
            with destination.open("x") as out:
                for row in rows:
                    print(json.dumps(row, allow_nan=False), file=out)
            for n in (256, 1024):
                cases = [r for r in rows if r["context"] == n and r["phase"] == "measured"]
                print(
                    name, n, len({r["dx_sha"] for r in cases}), max(r["changed_from_first"] for r in cases), flush=True
                )


if __name__ == "__main__":
    if len(sys.argv) == 1:
        launch()
    else:
        profile(sys.argv[1], Path(sys.argv[2]))
