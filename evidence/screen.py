"""Flag trial windows with substantial memory use outside the training allocator."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from summarize import MIB, SFT_PATHS, measurements, read


def screen(directory, tag):
    steps = measurements(read(directory / f"{tag}.jsonl"))
    start = steps[0]["start_time"]
    stop = steps[-1]["start_time"] + steps[-1]["wall_s"]
    rows = [r for r in read(directory / f"{tag}.monitor") if start <= r["time"] <= stop]
    peak = max(s["result"]["audit_reserved"] for s in steps) / MIB
    measured = [r["mib"] for r in rows if r.get("mib") is not None]
    excess = max(measured) - peak if measured else None
    return dict(
        tag=tag, samples=len(measured), device_minus_reserved_mib=excess, flagged=excess is None or excess > 1536
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    reports = []
    for file in sorted(args.directory.glob("sft-*.jsonl")):
        row = screen(args.directory, file.stem)
        reports.append(row)
        print(json.dumps(row, allow_nan=False))
    excluded = defaultdict(dict)
    for file in sorted(args.directory.glob("excluded-*-sft-*.jsonl")):
        row = screen(args.directory, file.stem)
        _, attempt, kind, name, length, run = file.stem.split("-")
        assert kind == "sft"
        excluded[(attempt, length, run)][name] = row["flagged"]
        print(json.dumps(row, allow_nan=False))
    for block, flags in excluded.items():
        if set(flags) != set(SFT_PATHS) or not any(flags.values()):
            raise SystemExit(f"Invalid exclusion: {block}")
    if not reports or any(row["flagged"] for row in reports):
        raise SystemExit("Review the flagged SFT windows")
