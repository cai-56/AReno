"""Check each candidate with the dense patch, without moving branches or changing the source index."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matrix

BASE = "25f5fedd01cddbe34651a5da005ee3da4511b691"
PATCH = "46471709393224988d59b121473656d7bcadc0e5"
CANDIDATES = {
    "701": ("5b1d129b984c0b15de91a52948b55071571ac716", "70187c180f23f86f6ac2d7a7a59e988a8b3e2596"),
    "707": ("503e0afb18a58924ba5dbc5990056af4ae367c66", "66f53d51750c9bd0be7edcce3150e5e9f97377cc"),
}
TESTS = {
    "701": ["tests/test_cce_gpu.py", "tests/test_cce_dispatch_cpu.py", "tests/test_qwen3_checkpoint_cpu.py"],
    "707": ["tests/test_cce.py", "tests/test_cce_cpu.py"],
}
COMMON = ["tests/test_logprobs_cpu.py", "tests/test_projection_audit_cpu.py"]


def combine(source, root):
    # Apply the six-file change to a private index. Store temporary Git objects
    # separately. Both tree IDs were also checked with git merge-tree.
    objects = root / "objects"
    objects.mkdir()
    src = ["git", "-C", str(source)]
    original = subprocess.check_output(
        [*src, "rev-parse", "--path-format=absolute", "--git-path", "objects"], text=True
    )
    env = dict(
        os.environ,
        GIT_INDEX_FILE=str(root / "index"),
        GIT_OBJECT_DIRECTORY=str(objects),
        GIT_ALTERNATE_OBJECT_DIRECTORIES=original.strip(),
    )

    def git(*args, data=None):
        return subprocess.check_output([*src, *args], env=env, input=data)

    patch = git("diff", "--no-ext-diff", "--binary", BASE, PATCH)
    changed = git("diff", "--name-only", BASE, PATCH).splitlines()
    assert len(changed) == 6
    for name, (commit, expected) in CANDIDATES.items():
        assert git("rev-parse", f"{commit}:areno/accel/csrc") == git("rev-parse", f"{BASE}:areno/accel/csrc")
        git("read-tree", commit)
        git("apply", "--cached", "-", data=patch)
        tree = git("write-tree").decode().strip()
        assert tree == expected and git("diff", "--name-only", commit, tree).splitlines() == changed
        print(f"#{name} + patch   {tree}", flush=True)
        dest = root / ("pr" + name)
        dest.mkdir()
        subprocess.run(["tar", "-xf", "-", "-C", str(dest)], input=git("archive", tree), check=True)


def check(root):
    (root / "base").symlink_to(Path.cwd() / "base", target_is_directory=True)
    for name in CANDIDATES:
        folder = "pr" + name
        (binary,) = Path(folder, "areno/accel").glob("_areno_accel*.so")
        shutil.copyfile(binary, root / folder / "areno/accel" / binary.name)
        matrix.wait_for_device()
        command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q", *COMMON, *TESTS[name]]
        log = matrix.OUT / f"joint-tests-{name}.log"
        with log.open("x") as output:
            subprocess.run(command, cwd=root / folder, stdout=output, stderr=subprocess.STDOUT, check=True)
        print(name, log.read_text().splitlines()[-1], flush=True)
    frozen = root / "gradients"
    frozen.mkdir()
    for name in ("oracle", "701off", "701", "707", "707off"):
        matrix.wait_for_device()
        tag = "joint-" + name
        assert not (matrix.OUT / (tag + ".jsonl")).exists()
        command = [
            "bash",
            str(matrix.HERE / "record.sh"),
            "step",
            name,
            tag,
            "--steps",
            "1",
            "--context",
            "1024",
            "--capture",
            str(frozen / (name + ".safetensors")),
        ]
        subprocess.run(command, cwd=root, check=True)
    with (matrix.OUT / "joint-calibration.jsonl").open("x") as out:
        subprocess.run([sys.executable, str(matrix.HERE / "compare_gradients.py"), str(frozen)], stdout=out, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local repository containing all five commits")
    parser.add_argument("--trees-only", action="store_true")
    args = parser.parse_args()
    assert __debug__ and matrix.OUT.is_absolute()
    with tempfile.TemporaryDirectory() as temp:
        combine(args.source.resolve(), Path(temp))
        if not args.trees_only:
            check(Path(temp))
