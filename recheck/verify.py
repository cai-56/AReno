"""Verify the published recheck and the original benchmark with Python 3.10+."""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def check():
    if not __debug__:
        raise RuntimeError("Do not disable assertions")
    expected = {}
    for line in (HERE / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        file = HERE / name
        assert file.resolve().is_relative_to(HERE) and name not in expected
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, name
        expected[name] = digest
    actual = {p.relative_to(HERE).as_posix() for p in HERE.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    assert actual == expected.keys() | {"SHA256SUMS"}
    subprocess.run([sys.executable, "-B", str(HERE.parent / "evidence" / "verify.py")], check=True)
    env = dict(os.environ, EVIDENCE=str(HERE.parent / "evidence"), PYTHONUTF8="1")
    rebuilt = subprocess.check_output([sys.executable, "-B", str(HERE / "report.py")], encoding="utf8", env=env)
    assert rebuilt == (HERE / "tables.md").read_text(encoding="utf8")
    figure = subprocess.check_output(
        [sys.executable, "-B", str(HERE / "report.py"), "--figure"], encoding="utf8", env=env
    )
    assert figure == (HERE / "sensitivity.svg").read_text(encoding="utf8")
    for paragraph in rebuilt.split("\n\n"):
        if paragraph.startswith("|"):
            assert len({line.count("|") for line in paragraph.splitlines()}) == 1
    print(f"Verified {len(expected)} supplemental files and regenerated all supplemental tables and the figure.")


if __name__ == "__main__":
    check()
