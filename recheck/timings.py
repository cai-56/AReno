"""Supplemental balanced runs using the exact published timing and screening code."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matrix
from screen import screen

ORDERS = [
    ("base", "prior", "revised"),
    ("prior", "revised", "base"),
    ("revised", "base", "prior"),
    ("revised", "prior", "base"),
    ("base", "revised", "prior"),
    ("prior", "base", "revised"),
]


def trial(path, tag, flags):
    # record.sh calls either version of the dense patch "fixed".
    os.environ["FIXED"] = str(Path.cwd() / path)
    matrix.measure("base" if path == "base" else "fixed", tag, flags)


def block(r, length):
    flags = ["--context", str(length)]
    if r == 1 and length == 1024:
        flags.append("--resume")
    order = ORDERS[r - 1]
    # A second batch is optional after a quiet period. No scored result
    # can trigger it, only four complete externally flagged blocks.
    limit = 8 if os.environ.get("RESUME_AFTER_LOAD") == "1" else 4
    for attempt in range(1, limit + 1):
        tags = [f"sft-{path}-{length}-{r}" for path in order]
        archived = [matrix.OUT / f"excluded-{attempt}-{tag}.jsonl" for tag in tags]
        if all(file.exists() for file in archived):
            assert any(screen(matrix.OUT, file.stem)["flagged"] for file in archived)
            continue
        assert not any(file.exists() for file in archived)
        if attempt >= 5 and not any((matrix.OUT / (tag + ".jsonl")).exists() for tag in tags):
            print(f"Require sustained idle before attempt {attempt} at {length}, round {r}", flush=True)
            idle = os.environ.get("IDLE_SECONDS", "0")
            try:
                os.environ["IDLE_SECONDS"] = str(max(120, int(idle)))
                matrix.wait_for_device()
            finally:
                os.environ["IDLE_SECONDS"] = idle
        for path, tag in zip(order, tags, strict=True):
            trial(path, tag, flags)
        reports = [screen(matrix.OUT, tag) for tag in tags]
        print(reports, flush=True)
        if not any(row["flagged"] for row in reports):
            return
        # Replace an entire matched block, never an individual slow run.
        for tag in tags:
            for suffix in (".jsonl", ".monitor", ".txt"):
                source = matrix.OUT / (tag + suffix)
                source.rename(source.with_name(f"excluded-{attempt}-" + source.name))
            events = matrix.OUT / "events" / tag
            events.rename(events.with_name(f"excluded-{attempt}-" + tag))
    raise RuntimeError(f"Repeated external memory pressure at {length} tokens, round {r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sft", "heldout", "grpo"])
    args = parser.parse_args()
    matrix.OUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "sft":
        for r in range(1, 7):
            lengths = [256, 1024, 4096] if r <= 3 else [4096]
            for length in lengths if r % 2 else reversed(lengths):
                block(r, length)
    elif args.stage == "heldout":
        for seed in (589, 590):
            trial("revised", f"heldout-revised-{seed}", ["--context", "1024", "--seed", str(seed), "--resume"])
    else:
        for seed in range(588, 592):
            trial("revised", f"grpo-revised-{seed}", ["--algo", "grpo", "--seed", str(seed)])
