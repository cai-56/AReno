"""Untimed oracle and comparison of first-update gradients before clipping."""

import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def fingerprint(value):
    return hashlib.sha256(json.dumps(value).encode()).hexdigest()


def dense(logits, tokens, ends, active, dtype):
    """Materialized native BF16 projection, native log-softmax and gather.

    Score the full vocabulary at every valid site. Only the supervised sites
    need an autograd graph. The caller independently checks the incoming VJP
    (including zeros) and the order of examples. No CCE or AReno scorer here.
    """
    assert logits.shape == (1, ends[-1], 151936) and logits.dtype == torch.bfloat16
    rows = torch.cat([torch.arange(a, b - 1, device=logits.device) for a, b in zip(ends[:-1], ends[1:], strict=True)])

    def score(idx):
        labels = tokens.reshape(-1).index_select(0, idx + 1)
        scores = logits[0].index_select(0, idx).to(dtype).log_softmax(-1)
        return scores.gather(1, labels[:, None]).flatten().float()

    with torch.no_grad():
        result = torch.cat([score(idx) for idx in rows.split(128)])
    sites = torch.tensor(active, device=logits.device)
    selected = score(rows.index_select(0, sites))
    assert torch.equal(result[sites], selected.detach())
    return result.index_copy(0, sites, selected)


def check_oracle():
    # Exercise every backward entry, including prompt and sequence boundaries,
    # against a single unchunked autograd graph with no masked-site shortcut.
    torch.manual_seed(588)
    z = torch.randn(1, 138, 151936, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    t = torch.randint(151936, (138,), device="cuda")
    ends = [0, 1, 13, 102, 138]
    positions = [i for i in range(138) if i + 1 not in ends]
    sites = [0, 3, 10, 11, 20, 98, 99, 100, 129, 133]
    for dtype in (torch.float32, torch.float64):
        expected = z[0].to(dtype).log_softmax(-1)[positions, t[[i + 1 for i in positions]]].float()
        got = dense(z, t, ends, sites, dtype)
        upstream = torch.zeros_like(expected)
        upstream[sites] = -1 / len(sites)
        assert torch.equal(expected, got)
        a = torch.autograd.grad(expected, z, upstream)[0]
        b = torch.autograd.grad(got, z, upstream)[0]
        assert torch.equal(a, b)
    return dict(rows=138, precisions=[32, 64], width=151936, sites=len(sites), max_score=0, max_gradient=0)


def digest(tensors):
    h = hashlib.sha256()
    for key, tensor in sorted(tensors.items()):
        h.update(key.encode())
        h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


class Capture:
    def __init__(self, config, original):
        self.config = config
        self.original = original
        self.values = []
        self.vjps = []

    def score(self, *args, **kwargs):
        pack = self.config["packs"][len(self.values)]
        tokens, cu = args[1:3]
        ends = cu.tolist()
        assert pack["ends"] == ends and fingerprint(tokens.flatten().tolist()) == pack["tokens"]
        if self.config["path"] in ("oracle", "double"):
            dtype = torch.float64 if self.config["path"] == "double" else torch.float32
            values = dense(args[0], tokens, ends, pack["active"], dtype)
        else:
            values = self.original(*args, **kwargs)
        assert values.shape == (ends[-1] - len(ends) + 1,) and values.dtype == torch.float32
        self.values.append(values.detach().cpu())
        values.register_hook(lambda g: self.vjps.append(g.detach().cpu()))
        return values

    def snapshot(self, manager):
        n = len(self.config["packs"])
        assert len(self.vjps) == len(self.values) <= n
        if len(self.values) != n:
            return
        selected = torch.cat(self.values)
        upstream = torch.cat(self.vjps)
        expected = torch.zeros_like(selected)
        expected[self.config["active"]] = -1 / self.config["total"]
        assert torch.equal(expected, upstream)
        params = dict(manager.worker.adapter_registry.named_parameters())
        assert len(params) == 392
        weights = {k: p.detach().cpu() for k, p in params.items()}
        grads = {k: p.main_grad.detach().contiguous().cpu() for k, p in params.items()}
        assert all(g.dtype == torch.float32 for g in grads.values())
        stamp = dict(
            before=digest(weights),
            gradients=digest(grads),
            scores=digest({"logp": selected}),
            upstream=digest({"vjp": upstream}),
        )
        save_file({**grads, "logp": selected}, self.config["capture"], metadata=stamp)


def read(path):
    with safe_open(path, framework="pt", device="cpu") as file:
        stamp = file.metadata()
    tensors = load_file(path)
    values = tensors.pop("logp")
    assert len(tensors) == 392 and torch.isfinite(values).all()
    assert stamp["scores"] == digest({"logp": values}) and stamp["gradients"] == digest(tensors)
    return stamp, values, tensors


def compare(capture, oracle, native_loss, active):
    stamp, values, grads = read(capture)
    ref_stamp, ref_values, ref = read(oracle)
    assert stamp["before"] == ref_stamp["before"] and stamp["upstream"] == ref_stamp["upstream"]
    assert grads.keys() == ref.keys()
    norms = []
    for name in sorted(ref):
        a, b = ref[name].double(), grads[name].double()
        assert a.shape == b.shape and torch.isfinite(a).all() and torch.isfinite(b).all()
        norms.append([a.norm().item(), (b - a).norm().item()])
    selected = -values[active].mean().item()
    assert abs(selected - native_loss) <= 2e-6 * max(1, abs(selected))
    delta = (ref_values - values).abs()
    return dict(
        stamp=stamp,
        reference=ref_stamp,
        reference_loss=-ref_values[active].mean().item(),
        selected_loss=selected,
        max_logp=delta.max().item(),
        max_scaled=(delta / (0.01 + 0.01 * ref_values.abs())).max().item(),
        active_max=delta[active].max().item(),
        norms=norms,
    )


def inspect(folder, capture, path, layout, seed, loss, active):
    oracle = Path(folder) / f"ref-{layout}-{seed}.safetensors"
    if path != "oracle":
        result = compare(capture, oracle, loss, active)
        other = Path(folder) / f"double-{layout}-{seed}.safetensors"
        if path == "double":
            Path(capture).replace(other)
        else:
            result["double"] = compare(capture, other, loss, active)
            Path(capture).unlink()
        return result
    # Compare each larger pack against the m1 oracle only to separate the
    # effect of grouping. Each candidate still uses its own layout as reference.
    other = Path(folder) / f"ref-m1-{seed}.safetensors" if layout in {"m2", "m4"} else capture
    result = compare(capture, other, loss, active)
    result["names"] = sorted(read(capture)[2])
    Path(capture).replace(oracle)
    return result
