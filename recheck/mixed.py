"""A second, mixed arithmetic diagnostic using the unmodified original GRPO trainer."""

import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import matrix

# One of each question type in every four consecutive updates.
# The 48-token prefix, sampling parameters and reward do not change.
QUESTIONS = [
    [(3647, 5886), (873, 486), (127, 7), (24, 37)],
    [(7568, 2954), (614, 258), (368, 6), (63, 28)],
    [(4876, 5737), (751, 394), (249, 8), (32, 47)],
]
EXAMPLES = [
    ("+", [(14, 27), (86, 49), (135, 682)]),
    ("-", [(42, 17), (731, 482), (932, 658)]),
    ("*", [(927, 8), (145, 16), (126, 27)]),
    ("*", [(65, 28), (145, 16), (126, 27)]),
]


def dataset():
    records = []
    for group in QUESTIONS:
        for (a, b), (symbol, examples) in zip(group, EXAMPLES, strict=True):

            def answer(x, y):
                return {"+": x + y, "-": x - y, "*": x * y}[symbol]

            prefix = "".join(f"{x} {symbol} {y} = {answer(x, y)}\n" for x, y in examples)
            record = dict(prompt=prefix + f"{a} {symbol} {b} =", answer=answer(a, b))
            records.append(json.dumps(record) + "\n")
    return "".join(records).encode()


def main():
    with tempfile.TemporaryDirectory() as work:
        dest = Path(work)
        for name in ("record.sh", "bench_trainer.py"):
            shutil.copyfile(matrix.HERE / name, dest / name)
        (dest / "grpo.jsonl").write_bytes(dataset())
        print("Mixed dataset SHA-256", hashlib.sha256(dataset()).hexdigest(), flush=True)
        # Only the input file changes. Keep the original balanced order of four paths.
        matrix.HERE = dest
        os.environ["FIXED"] = str(Path.cwd() / "revised")
        for seed, order in enumerate(matrix.RL_ORDERS, 588):
            for name in order:
                tag = f"mixed-{'revised' if name == 'fixed' else name}-{seed}"
                matrix.measure(name, tag, ["--algo", "grpo", "--seed", str(seed)])


if __name__ == "__main__":
    main()
