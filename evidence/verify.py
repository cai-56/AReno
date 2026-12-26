"""Rebuild and check the report offline. Requires Python 3.10+, no ML packages."""

import hashlib
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from matrix import ORDERS
from summarize import PATHS, SFT_PATHS, measurements, read, restart

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"


def run(entrypoint, *args, cwd=HERE):
    return subprocess.check_output(
        [sys.executable, "-E", "-B", "-S", "-X", "utf8", str(HERE / entrypoint), *map(str, args)],
        cwd=cwd,
        encoding="utf-8",
    )


def check_artifacts():
    manifest = (HERE / "SHA256SUMS").read_text().splitlines()
    listed = set()
    for record in manifest:
        digest, name = record.split("  ", 1)
        file = (HERE / name).resolve()
        assert file.is_relative_to(HERE) and name not in listed
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, f"Checksum failed: {name}"
        listed.add(name)
    required = {p.relative_to(HERE).as_posix() for p in RAW.iterdir() if p.is_file()}
    required.update(
        {"README.md", "tables.md", "sensitivity.md", "training.svg", "shifts.svg", "PROTOCOL.md", "verify.py"}
    )
    required.update(p.name for p in HERE.iterdir() if p.is_file() and p.name != "SHA256SUMS")
    assert required <= listed
    for doc in ("README.md", "PROTOCOL.md", "tables.md", "sensitivity.md"):
        content = (HERE / doc).read_text(encoding="utf-8")
        assert "{{" not in content
        for link in re.findall(r"\]\(([^) ]+)\)", content):
            if not link.startswith(("https://", "#")):
                path = (HERE / link.partition("#")[0]).resolve()
                assert path.is_relative_to(HERE) and path.exists(), (doc, link)
    print(f"Verified {len(listed)} checksums.")


def check_numerics():
    for path in PATHS:
        _, *main = read(RAW / f"head-{path}.jsonl")
        stress = read(RAW / f"sweep-{path}.jsonl")
        for row in main + stress:
            fp32 = row["dtype"] == "torch.float32"
            tol, grad_tol = (1e-5, 1e-4) if fp32 else (1e-2, 0.02)
            # In this archive the absolute value errors are already within atol.
            assert max(row["logp_max_abs"], row["loss_max_abs"]) <= tol
            passes = []
            for prefix in ("dx", "dw"):
                if prefix + "_ref_l2" not in row:
                    continue
                ref = row[prefix + "_ref_l2"]
                err = row[prefix + "_abs_l2"]
                ratio = row[prefix + "_rel_l2"]
                assert math.isfinite(err) and math.isfinite(ref) and min(err, ref) >= 0
                if ref:
                    assert math.isclose(err / ref, ratio, rel_tol=1e-10)
                else:
                    assert ratio is None
                passes.append(err <= ref * grad_tol)
            assert passes and all(passes) == row["passed"]
    weights = read(RAW / "weights.jsonl")
    assert len(weights) == 2 and weights[0]["sha256"] == weights[1]["sha256"]
    assert all(t["shape"] == [151936, 1024] and t["dtype"] == "BF16" for t in weights)
    print("Rechecked the numerical gates against the recorded norms and verified the two weight digests agree.")


def check_blocks(raw=RAW, rounds=6):
    """Ensure that a replacement never combines paths from different attempts."""
    expected = set()
    inputs = {}
    windows = []
    for no in range(1, rounds + 1):
        for ctx in (256, 1024, 4096):
            suffix = f"-{ctx}-{no}.jsonl"
            prev_end = 0.0
            attempts = {int(p.name.split("-")[1]) for p in raw.glob(f"excluded-*-sft-*{suffix}")}
            assert attempts == set(range(1, len(attempts) + 1))
            for prefix in [*(f"excluded-{a}-" for a in sorted(attempts)), ""]:
                for name in ORDERS[no - 1]:
                    file = raw / (prefix + "sft-" + name + suffix)
                    expected.add(file)
                    rows = read(file)
                    meta = rows[0]
                    assert (meta["path"], meta["algo"], meta["context"], meta["seed"]) == (name, "sft", ctx, 588)
                    measured = measurements(rows)
                    steps = [r for r in rows if "step" in r]
                    hashes = tuple(r["inputs"] for r in steps)
                    assert inputs.setdefault(ctx, hashes) == hashes
                    for s in steps:
                        result = s["result"]
                        assert s["tokens"] == ctx and result["sft_target_tokens"] == 64
                        assert result["audit_tied"] == int(name in ("701", "701off"))
                        assert result["grad_norm"] > 0 and result["adapter_version"] == s["step"]
                    if no == 1 and ctx == 1024:
                        restart(rows)
                    start = steps[0]["start_time"]
                    end = measured[-1]["start_time"] + measured[-1]["wall_s"]
                    assert prev_end < start < end, file
                    windows.append((start, end))
                    prev_end = end
    assert set(raw.glob("*sft-*.jsonl")) == expected
    assert set(raw.glob("*sft-*.monitor")) == {p.with_suffix(".monitor") for p in expected}
    windows.sort()
    assert all(first[1] < second[0] for first, second in zip(windows, windows[1:]))
    print(
        f"Checked input equality, storage, training steps and run order for {len(expected) // len(SFT_PATHS)} SFT blocks."
    )


def check_rewards():
    questions = read(HERE / "grpo.jsonl")
    files = list(RAW.glob("grpo-*.jsonl"))
    assert len(files) == 16 and len(questions) == 12
    for file in files:
        rows = [r for r in read(file) if "step" in r]
        for r, q in zip(rows, questions, strict=True):
            assert len(r["completions"]) == len(r["rewards"]) == 4
            for text, value in zip(r["completions"], r["rewards"], strict=True):
                match = re.match(r"\s*([0-9]+)", text)
                assert float(match is not None and int(match.group(1)) == q["answer"]) == value
    print("Verified reward labels from the stored first integers.")


def main():
    if not __debug__:
        raise RuntimeError("Do not use -O for verification")
    check_artifacts()
    check_numerics()
    check_blocks()
    check_rewards()
    run("screen.py", RAW)
    tables = run("summarize.py", RAW)
    assert tables == (HERE / "tables.md").read_text(encoding="utf-8")
    sensitivity = run("sensitivity.py", RAW)
    assert sensitivity == (HERE / "sensitivity.md").read_text(encoding="utf-8")
    columns = None
    for line in (tables + "\n" + sensitivity).splitlines():
        if line.startswith("|"):
            if columns is None:
                columns = line.count("|")
            assert columns == line.count("|"), line
        else:
            columns = None
    with tempfile.TemporaryDirectory() as tmp:
        run("data.py", cwd=tmp)
        run("figures.py", RAW, tmp)
        for name in ("sft.jsonl", "heldout.jsonl", "grpo.jsonl", "shifts.svg", "training.svg"):
            assert (Path(tmp) / name).read_bytes() == (HERE / name).read_bytes(), name
    print("Regenerated the input data, tables and figures. All checks matched the archive.")


if __name__ == "__main__":
    main()
