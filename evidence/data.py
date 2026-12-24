"""Matched token budgets and deterministic arithmetic data for a systems benchmark."""

import json
import random
from pathlib import Path


def generate():
    rng = random.Random(588)
    seen = set()
    for algo in ("sft", "grpo", "heldout"):
        validation = algo == "heldout"
        if validation:
            rng.seed(1588)

        def pair(low):
            while True:
                a, b = rng.randrange(low, 999), rng.randrange(low, 999)
                key = tuple(sorted((a, b)))
                if not validation or key not in seen:
                    seen.add(key)
                    return a, b

        def line():
            x, y = pair(100)
            return f"{x} + {y} = {x + y}\n"

        with Path(algo + ".jsonl").open("w", encoding="utf-8", newline="\n") as out:
            for _ in range(8 if validation else 12):
                a, b = pair(123)
                prompt = f"14 + 27 = 41\n238 + 345 = 583\n135 + 682 = 817\n{a} + {b} ="
                if algo == "grpo":
                    sample = {"prompt": prompt, "answer": a + b}
                else:
                    sample = {
                        "prompt": "".join(line() for _ in range(25 if validation else 360)) + prompt,
                        "response": f" {a + b}\n" + "".join(line() for _ in range(6)),
                    }
                print(json.dumps(sample), file=out)


if __name__ == "__main__":
    generate()
