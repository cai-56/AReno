"""Optional CPU check of the native fallback with real Gloo collectives."""

import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from areno.engine.parallel.context import TPContext, set_tp_context
from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs


def exercise(rank, directory):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(Path(directory) / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    try:
        set_tp_context(TPContext(rank, 2, torch.device("cpu"), dist.group.WORLD, rank, 2))
        results = []
        for dtype in (torch.float32, torch.bfloat16):
            for width in (65, 8193):
                for mode in ("random", "confident"):
                    # Test off-shard clamping to both ends, including a masked row.
                    y = torch.tensor([0, width - 1, width, width * 2 - 1, 1, width + 1])
                    g = torch.tensor([1.0, -0.5, -1.0, 0.5, 0.0, -0.125])
                    torch.manual_seed(588)
                    full = torch.randn(len(y), width * 2, dtype=dtype)
                    if mode == "confident":
                        full.zero_()
                        full[torch.arange(len(y)), (y + width) % (2 * width)] = 20
                        full[torch.arange(len(y)), y] = 32
                    local = full.chunk(2, -1)[rank].clone().requires_grad_()
                    ref = full.requires_grad_().float().log_softmax(-1).gather(-1, y[:, None]).flatten()
                    expected = torch.autograd.grad(ref, full, g)[0].chunk(2, -1)[rank]
                    value = vocab_parallel_selected_logprobs(local, y)
                    actual = torch.autograd.grad(value, local, g)[0]
                    with torch.no_grad():
                        forward = vocab_parallel_selected_logprobs(local, y)
                    torch.testing.assert_close(forward, value, atol=0, rtol=0)
                    torch.testing.assert_close(value, ref, atol=1e-5, rtol=1e-5)
                    absolute = (actual.double() - expected.double()).norm().item()
                    relative = absolute / expected.double().norm().item()
                    assert relative <= (0.02 if dtype == torch.bfloat16 else 1e-4)
                    assert actual[4].count_nonzero().item() == 0
                    results.append(
                        dict(
                            rank=rank,
                            width=width,
                            mode=mode,
                            dtype=str(dtype),
                            logp_max_abs=(value - ref).abs().max().item(),
                            grad_abs_l2=absolute,
                            grad_rel_l2=relative,
                        )
                    )
        (Path(directory) / f"{rank}.json").write_text(json.dumps(results, allow_nan=False))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    with tempfile.TemporaryDirectory() as folder:
        mp.spawn(exercise, args=(folder,), nprocs=2)
        for i in range(2):
            for row in json.loads((Path(folder) / f"{i}.json").read_text()):
                print("AUDIT " + json.dumps(row, allow_nan=False))
