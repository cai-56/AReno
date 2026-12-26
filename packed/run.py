"""Run the comparisons in isolated workers from the directory containing the checkouts."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
EVIDENCE = Path(os.environ.get("EVIDENCE", HERE.parent / "evidence")).resolve()
OUT = Path(os.environ.get("OUT", "results")).resolve()
JOBS = Path(os.environ.get("JOBS", OUT / "work")).resolve()
MODEL = Path(os.environ.get("MODEL", "model")).resolve()
PATHS = ("base", "revised", "701off", "701", "707off", "707")
CORE = ("base", "revised", "701", "707")
LAYOUTS = ("long", "m1", "m2", "m4", "uneven")
SOURCE = {"oracle": "base", "double": "base", "701": "pr701", "701off": "pr701", "707": "pr707", "707off": "pr707"}


def sample():
    cmd = [
        "nvidia-smi",
        "--query-gpu=memory.used,utilization.gpu,power.draw,temperature.gpu,clocks.sm",
        "--format=csv,noheader,nounits",
        "-i",
        "0",
    ]
    try:
        raw = subprocess.check_output(cmd, text=True, timeout=8)
        values = []
        for item in raw.strip().split(","):
            try:
                values.append(float(item))
            except ValueError:
                values.append(None)
        if len(values) == 5 and all(x is not None for x in values[:2]):
            return [time.time(), *values]
    except (subprocess.SubprocessError, OSError):
        pass
    return None


def wait_for_idle(timing):
    # Require a clear start. During a trial, retain the entire telemetry trace.
    since = None
    last = 0
    limit = 1024 if timing else 2560
    while True:
        point = sample()
        now = time.monotonic()
        if point and point[1] <= limit and point[2] <= 15:
            since = now if since is None else since
            if now - since >= (10 if timing else 4):
                return point
        else:
            since = None
            if now - last > 120:
                print("Waiting for GPU", point, flush=True)
                last = now
        time.sleep(2)


def bench_order():
    # All group permutations, each immediately followed or preceded by its reverse.
    # Per layout use the six rotations of a first-order carryover balanced design.
    packs = ("m1", "m2", "m4")
    for block in range(3):
        first = []
        for j in range(3):
            idx = (block + j) % 3
            shift = block + 2 * idx
            first.extend((packs[idx], PATHS[(i + shift) % 6]) for i in (0, 1, 5, 2, 4, 3))
        for direction, order in enumerate((first, first[::-1])):
            for layout, path in order:
                yield 2 * block + direction + 1, layout, path


def environment(path):
    env = os.environ.copy()
    src = Path(SOURCE.get(path, path)).resolve()
    assert (src / "areno").is_dir()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        PYTHONHASHSEED="588",
        OMP_NUM_THREADS="4",
        MKL_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        NCCL_P2P_DISABLE="1",
        NCCL_IB_DISABLE="1",
        TORCH_ALLOW_TF32_CUBLAS_OVERRIDE="0",
        NVIDIA_TF32_OVERRIDE="0",
        PYTHONPATH=os.pathsep.join(map(str, (src, EVIDENCE, Path("revised/scripts").resolve()))),
        ARENO_CCE="1" if path == "701" else "0",
    )
    env.pop("ARENO_CHECK_TOKEN_IDS", None)
    return env


def execute(tag, path, args, *, timed=False):
    dest = OUT / (tag + ".jsonl")
    if dest.exists():
        print("Already recorded", tag, flush=True)
        return
    env = environment(path)
    point = wait_for_idle(timed)
    print(time.strftime("%FT%T%z"), tag, point[1:3], flush=True)
    log = JOBS / (tag + ".log")
    with log.open("w") as stream:
        with subprocess.Popen([sys.executable, "-u", *args], env=env, stdout=stream, stderr=subprocess.STDOUT) as proc:
            trace = []
            while proc.poll() is None:
                if timed and (s := sample()):
                    trace.append(s)
                try:
                    proc.wait(timeout=0.9)
                except subprocess.TimeoutExpired:
                    pass
    if proc.returncode:
        print(log.read_text(errors="replace")[-3000:], file=sys.stderr, flush=True)
        raise RuntimeError(f"Failed {tag}, see {log}")
    records = [json.loads(x[6:]) for x in log.read_text().splitlines() if x.startswith("AUDIT ")]
    assert records and all(isinstance(x, dict) for x in records)
    if timed:
        assert len([s for s in records if s.get("step")]) == 12
        records.append({"start": point, "samples": trace})
    with tempfile.NamedTemporaryFile(mode="w", dir=OUT, delete=False) as f:
        for row in records:
            print(json.dumps(row, allow_nan=False, separators=(",", ":")), file=f)
    Path(f.name).replace(dest)
    log.unlink()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("margin", "spot", "smoke", "audit", "benchmark", "budget", "port", "extra"))
    opts = p.parse_args()
    assert __debug__, "Run with assertions enabled"
    for d in (OUT, JOBS):
        d.mkdir(parents=True, exist_ok=True)
    if opts.phase == "spot":
        for path in CORE:
            execute(f"spot-{path}", path, [HERE / "spot.py", path])
        return
    if opts.phase == "margin":
        for path in CORE:
            execute(f"margin-{path}", path, [HERE / "margin.py", path])
        return

    if opts.phase == "extra":
        for path in ("base", "revised"):
            execute(f"two-{path}", path, [HERE / "two_logits.py"])
        for seed in (588, 589, 590):
            with tempfile.TemporaryDirectory(dir=JOBS) as tmp:
                execute(f"cause-{seed}", "base", [HERE / "cause.py", str(seed), MODEL, tmp])
        return

    if opts.phase == "port":
        for writer in ("revised", "701", "707"):
            layout = "m1" if writer == "revised" else "m4"
            src = OUT / f"budget-{layout}-{writer}-588.jsonl"
            final = json.loads(src.read_text().splitlines()[-1])
            if final.get("oom"):
                print("No completed adapter", writer, flush=True)
                continue
            assert "saved" in final
            for path in ("revised", "701", "707"):
                with tempfile.TemporaryDirectory(dir=JOBS) as tmp:
                    args = [
                        HERE / "port.py",
                        "--writer",
                        writer,
                        "--path",
                        path,
                        "--model",
                        MODEL,
                        "--saved",
                        JOBS / f"adapter-{writer}",
                        "--tmp",
                        tmp,
                    ]
                    execute(f"port-{writer}-{path}", path, args)
        return

    def update(mode, layout, path, seed=588, repeat=None):
        tag = "-".join([mode, layout, path, str(seed if repeat is None else repeat)])
        with tempfile.TemporaryDirectory(dir=JOBS) as tmp:
            args = [
                HERE / "update.py",
                mode,
                "--path",
                path,
                "--layout",
                layout,
                "--seed",
                str(seed),
                "--model",
                MODEL,
                "--folder",
                JOBS,
                "--tmp",
                tmp,
            ]
            execute(tag, path, args, timed=mode == "benchmark")

    if opts.phase in ("audit", "smoke"):
        execute("oracle-test", "base", [HERE / "update.py", "validate"])
        if opts.phase == "smoke":
            for layout, path in [
                ("m1", "oracle"),
                ("m1", "double"),
                ("m1", "revised"),
                ("m4", "oracle"),
                ("m4", "double"),
                ("m4", "701"),
                ("uneven", "oracle"),
                ("uneven", "double"),
                ("uneven", "707"),
            ]:
                update("audit", layout, path)
            return
        for seed in (588, 589, 590):
            for layout in LAYOUTS:
                paths = PATHS if seed == 588 else CORE
                for path in ("oracle", "double", *paths):
                    update("audit", layout, path, seed)
            subprocess.run([sys.executable, str(HERE / "rounding.py"), str(JOBS), str(OUT), str(seed)], check=True)
            # Delete only the transient snapshots created by this run.
            for layout in LAYOUTS:
                for prefix in ("ref", "double"):
                    (JOBS / f"{prefix}-{layout}-{seed}.safetensors").unlink(missing_ok=True)
    elif opts.phase == "benchmark":
        for repeat, layout, path in bench_order():
            update("benchmark", layout, path, repeat=repeat)
    elif opts.phase == "budget":
        for layout in ("m1", "m4"):
            for path in PATHS[1:]:
                update("budget", layout, path)
        # Complete the matrix with the original checkout and two rows per pack.
        for layout in ("m1", "m4"):
            update("budget", layout, "base")
        for path in PATHS:
            update("budget", "m2", path)


if __name__ == "__main__":
    main()
