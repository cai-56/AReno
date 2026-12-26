"""Recheck #707 after its author addressed the reported FP32 reproducer."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path

import run

OLD = "503e0afb18a58924ba5dbc5990056af4ae367c66"
NEW = "35b20f31207a627170a88f9b364219823134ac23"
TILED = "areno.accel.cce:cut_logprobs"
SHIFT = {
    "base": ("base", False),
    "revised": ("revised", False),
    "oldoff": ("707off", False),
    "old": ("707", True),
    "newoff": ("patched", False),
    "new": ("patched", True),
    "joint": ("joint", False),
}
SWITCH = ("707off", "707")


def emit(**row):
    print("AUDIT", json.dumps(row, allow_nan=False), flush=True)


def shifts(route):
    import torch
    from torch.nn.functional import linear

    from areno.engine.runtime.logprobs import vocab_parallel_selected_logprobs

    tiled = SHIFT[route][1]
    if tiled:
        from areno.accel.cce import cut_logprobs

    torch.set_float32_matmul_precision("highest")
    for target, runner in ((128, 127), (0, 128)):
        y = torch.tensor([target], device="cuda")
        for shift in (0, 32, -32):
            x = torch.ones(1, 1, device="cuda", requires_grad=True)
            w = torch.full((129, 1), shift - 32.0, device="cuda")
            w[runner, 0], w[target, 0] = shift - 12.0, shift
            w.requires_grad_()
            ref = linear(x, w).float().log_softmax(-1)[:, target]
            dx, dw = torch.autograd.grad(ref.sum(), (x, w))
            for trial in range(1, 11):
                value = cut_logprobs(x, w, y) if tiled else vocab_parallel_selected_logprobs(linear(x, w), y)
                assert value.shape == ref.shape and value.dtype == ref.dtype == torch.float32
                gx, gw = torch.autograd.grad(value.sum(), (x, w))
                emit(
                    route=route,
                    shift=shift,
                    target=target,
                    runner=runner,
                    trial=trial,
                    logp=[ref.item(), value.item()],
                    target_dw=[dw[target, 0].item(), gw[target, 0].item()],
                    dw=[dw.double().norm().item(), (gw.double() - dw.double()).norm().item()],
                    dx=[dx.double().norm().item(), (gx.double() - dx.double()).norm().item()],
                )


def rerun(which):
    """Use the original comparison and fail if anything except a threshold miss interrupts it."""
    file = {
        "head": Path("revised/scripts/audit_projection.py"),
        "shapes": run.EVIDENCE / "shapes.py",
        "sweep": run.EVIDENCE / "sweep.py",
    }[which]
    stream, threshold_exit = io.StringIO(), None
    sys.argv = [str(file), "--tiled", TILED]
    with contextlib.redirect_stdout(stream):
        try:
            runpy.run_path(str(file), run_name="__main__")
        except SystemExit as e:
            threshold_exit = str(e.code)
    rows = [json.loads(line) for line in stream.getvalue().splitlines() if line.startswith("{")]
    assert len(rows) == {"head": 19, "shapes": 8, "sweep": 84}[which]
    failed = sum(not r.get("passed", True) or not r.get("memory_passed", True) for r in rows)
    if threshold_exit:
        assert failed and threshold_exit.startswith(("Failed checks:", "Outside tolerance on "))
    else:
        assert failed == 0
    for r in rows:
        emit(**r)


def checkout_tests(joint):
    import pytest
    import torch

    assert torch.cuda.is_available()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    results = []

    class Results:
        def pytest_runtest_logreport(self, report):
            if report.when == "call" or report.failed or report.skipped:
                results.append(dict(test=report.nodeid.split("::")[-1], outcome=report.outcome))

    checkout = "pr707joint" if joint else "pr707fix"
    os.chdir(checkout)
    tests = ["tests/test_cce.py", "tests/test_cce_cpu.py"]
    if joint:
        tests += ["tests/test_logprobs_cpu.py", "tests/test_projection_audit_cpu.py"]
    status = pytest.main(["-q", "-p", "no:cacheprovider", *tests], plugins=[Results()])
    assert status in (pytest.ExitCode.OK, pytest.ExitCode.TESTS_FAILED)
    assert results and (status == 0) == (not any(r["outcome"] == "failed" for r in results))
    for row in results:
        emit(**row)


def collect():
    here = Path(__file__).resolve().parent
    run.SOURCE.update(patched="pr707fix", joint="pr707joint")
    for folder in (run.OUT, run.JOBS):
        folder.mkdir(exist_ok=True, parents=True)
    for route, (src, _) in SHIFT.items():
        run.execute("peer-shift-" + route, src, [here / "peer.py", "shift", route])
    for name in ("tests", "head", "shapes", "sweep"):
        run.execute("peer-" + name, "patched", [here / "peer.py", name])
    for name in ("margin", "spot"):
        run.execute("peer-" + name, "patched", [here / (name + ".py"), "707"])
    run.execute("peer-joint-tests", "joint", [here / "peer.py", "joint-tests"])

    def worker(tag, source, mode, path):
        with tempfile.TemporaryDirectory(dir=run.JOBS) as tmp:
            audit = mode == "audit"
            args = [
                here / "update.py",
                mode,
                "--path",
                path,
                "--layout",
                "uneven" if audit else "m4",
                "--seed",
                "588",
                "--model",
                run.MODEL,
                "--folder",
                refs if audit else tmp,
                "--tmp",
                tmp,
            ]
            run.execute("peer-" + tag, source, args, timed=mode == "benchmark")

    # Obtain fresh references on the original tree. Retain only digests and errors.
    refs = run.JOBS / "peer-reference"
    refs.mkdir(exist_ok=True)
    for path in ("oracle", "double"):
        worker("audit-" + path, path, "audit", path)
    for source in ("patched", "joint"):
        for path in SWITCH:
            worker(f"audit-{source}-{path}", source, "audit", path)
    for prefix in ("ref", "double"):
        (refs / f"{prefix}-uneven-588.safetensors").unlink(missing_ok=True)
    refs.rmdir()

    for i in range(5):
        mode = "benchmark" if i else "budget"
        for path in SWITCH[::-1] if i in (2, 4) else SWITCH:
            worker(f"{mode}-{path}-{i}", "patched", mode, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        nargs="?",
        default="collect",
        choices=("collect", "shift", "tests", "joint-tests", "head", "shapes", "sweep"),
    )
    parser.add_argument("route", nargs="?")
    p = parser.parse_args()
    assert __debug__
    if p.mode == "collect":
        collect()
    elif p.mode == "shift":
        shifts(p.route)
    elif p.mode in ("tests", "joint-tests"):
        checkout_tests(p.mode == "joint-tests")
    else:
        rerun(p.mode)
