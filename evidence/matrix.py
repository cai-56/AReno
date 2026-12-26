"""Run counterbalanced SFT rounds or the separate native GRPO diagnostic."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("OUT", HERE / "results"))
RL_ORDERS = [
    ("base", "fixed", "707", "701"),
    ("fixed", "701", "base", "707"),
    ("701", "707", "fixed", "base"),
    ("707", "base", "701", "fixed"),
]


# Six-period balanced order: each treatment precedes each other treatment once.
PATHS = ("base", "fixed", "701off", "701", "707off", "707")
ORDERS = [tuple(PATHS[(i + r) % 6] for i in (0, 1, 5, 2, 4, 3)) for r in range(6)]


def wait_for_device():
    """Optional idle check to avoid starting on top of another GPU job."""
    seconds = int(os.environ.get("IDLE_SECONDS", 0))
    if seconds <= 0:
        return
    start = None
    last_report = 0
    while True:
        sample = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                "0",
            ],
            text=True,
            timeout=15,
        )
        used, busy = map(int, sample.strip().split(","))
        now = time.monotonic()
        if used <= 1024 and busy <= 15:
            if start is None:
                start = now
            if now - start >= seconds:
                return
        else:
            start = None
            if now - last_report >= 120:
                print(time.strftime("%F %T"), f"Waiting for GPU 0 ({used} MiB, {busy}%)", flush=True)
                last_report = now
        time.sleep(2)


def measure(name, tag, options):
    # Avoid storing hardware identifiers, command lines, or unrelated process metadata.
    import psutil

    output = OUT / (tag + ".jsonl")
    if output.exists():
        records = list(map(json.loads, output.read_text().splitlines()))
        if len([r for r in records if r.get("phase") == "measured"]) == 10:
            return
        raise RuntimeError(f"Incomplete result: {tag}")
    wait_for_device()
    print(time.strftime("%F %T"), tag, flush=True)
    proc = subprocess.Popen(["bash", str(HERE / "record.sh"), "step", name, tag, *options])
    root = psutil.Process(proc.pid)
    with (OUT / (tag + ".monitor")).open("w") as stats:
        while proc.poll() is None:
            try:
                processes = [root, *root.children(recursive=True)]
                rss = 0
                cpu = 0
                for p in processes:
                    with p.oneshot():
                        rss += p.memory_info().rss
                        c = p.cpu_times()
                        cpu += c.user + c.system
                row = {"time": time.time(), "tree_rss": rss, "tree_cpu_s": cpu}
                sample = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,clocks.sm",
                        "--format=csv,noheader,nounits",
                        "-i",
                        "0",
                    ],
                    text=True,
                    capture_output=True,
                    timeout=5,
                )
                if sample.returncode == 0:
                    for field, value in zip(
                        ("util", "mib", "watts", "temp", "mhz"), sample.stdout.strip().split(","), strict=True
                    ):
                        try:
                            row[field] = float(value)
                        except ValueError:
                            row[field] = None
                print(json.dumps(row), file=stats, flush=True)
            except (psutil.Error, subprocess.TimeoutExpired):
                pass
            try:
                proc.wait(timeout=0.75)
            except subprocess.TimeoutExpired:
                pass
    if proc.returncode != 0:
        raise SystemExit(f"Failed run: {tag}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sft", "grpo", "heldout"])
    parser.add_argument("--rounds", type=int, nargs="+", choices=range(1, 7))
    parser.add_argument("--contexts", type=int, nargs="+", choices=[256, 1024, 4096], help="Rerun complete SFT blocks")
    args = parser.parse_args()
    if args.contexts and args.stage != "sft":
        parser.error("--contexts applies only to SFT")
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "heldout":
        # Seed 588 is already available from SFT round 1 at context 1024.
        for r in (2, 3):
            seed = 587 + r
            for name in RL_ORDERS[r - 1]:
                measure(name, f"heldout-{name}-{seed}", ["--context", "1024", "--seed", str(seed), "--resume"])
        return
    if args.stage == "grpo" and args.rounds and max(args.rounds) > len(RL_ORDERS):
        parser.error("GRPO has four rounds")
    orders = ORDERS if args.stage == "sft" else RL_ORDERS
    for r in args.rounds or range(1, len(orders) + 1):
        paths = orders[r - 1]
        if args.stage == "sft":
            for length in [256, 1024, 4096] if r % 2 else [4096, 1024, 256]:
                if args.contexts and length not in args.contexts:
                    continue
                for name in paths:
                    extra = ["--resume"] if r == 1 and length == 1024 else []
                    measure(name, f"sft-{name}-{length}-{r}", ["--context", str(length), *extra])
        else:
            for name in paths:
                seed = 587 + r
                measure(name, f"grpo-{name}-{seed}", ["--algo", "grpo", "--seed", str(seed)])


if __name__ == "__main__":
    main()
