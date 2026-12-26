"""Launch each numerical or allocator experiment in a separate process."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import matrix

HERE = Path(__file__).resolve().parent


def launch(script, name, tag, args):
    matrix.wait_for_device()
    print(time.strftime("%F %T"), tag, flush=True)
    folder = {"oracle": "base", "701": "pr701", "701off": "pr701", "707": "pr707", "707off": "pr707"}.get(name, name)
    command = [sys.executable, "-u", str(HERE / script), "--path", name, "--model", os.environ["MODEL"], *args]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(Path.cwd() / folder), str(matrix.HERE)]))
    text = matrix.OUT / f"{tag}.txt"
    result = matrix.OUT / f"{tag}.jsonl"
    if result.exists():
        raise RuntimeError(f"Use a fresh output directory for {tag}")
    with text.open("w") as logs:
        proc = subprocess.run(command, env=env, stdout=logs, stderr=subprocess.STDOUT)
    lines = text.read_text().splitlines()
    if proc.returncode:
        print(*lines[-35:], sep="\n", file=sys.stderr)
        proc.check_returncode()
    values = [json.loads(line[6:]) for line in lines if line.startswith("AUDIT ")]
    assert values and values[0]["path"] == name
    with result.open("x") as out:
        for value in values:
            print(json.dumps(value, allow_nan=False), file=out)
    return values


def trajectories():
    for seed in (588, 589, 590):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("oracle", "base", "prior", "revised"):
                tag = f"paired-{name}-{seed}"
                values = launch("trajectory.py", name, tag, ["--folder", tmp, "--seed", str(seed)])
                rows = [v for v in values if "step" in v]
                assert len(rows) == (12 if name in {"oracle", "revised"} else 1)
                if name != "oracle":
                    for row in rows:
                        pairs = row["norms"]
                        relative = (sum(b * b for a, b in pairs) / sum(a * a for a, b in pairs)) ** 0.5
                        outside = sum(b > 0.02 * a for a, b in pairs)
                        print(tag, row["step"], row["same_weights"], relative, outside, flush=True)


def budgets():
    for name in ("701off", "701", "707", "707off"):
        tag = f"budget-{name}"
        with tempfile.TemporaryDirectory() as tmp:
            rows = launch("budget.py", name, tag, ["--folder", tmp])
        print(tag, rows[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["trajectory", "budget"])
    args = parser.parse_args()
    if args.phase == "trajectory":
        trajectories()
    else:
        budgets()
