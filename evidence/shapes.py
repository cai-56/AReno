"""Independent, untimed operator-shape trace including the first invocation."""

import argparse
import importlib
import json

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from audit_projection import materialized, native, random_case


class Shapes(TorchDispatchMode):
    """Observe CUDA tensors returned by ATen, including views and existing storage."""

    def __init__(self, elements):
        super().__init__()
        self.elements = elements
        self.largest = {"bytes": 0}
        self.dense = set()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        for tensor in tree_leaves(result):
            if not isinstance(tensor, torch.Tensor) or not tensor.is_cuda:
                continue
            self.count += 1
            size = tensor.numel() * tensor.element_size()
            if size > self.largest["bytes"]:
                self.largest = dict(op=str(func), shape=list(tensor.shape), dtype=str(tensor.dtype), bytes=size)
            if tensor.numel() >= self.elements:
                self.dense.add(str(func))
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiled")
    args = parser.parse_args()
    score = native
    if args.tiled:
        module, attr = args.tiled.split(":")
        score = getattr(importlib.import_module(module), attr)
    torch.set_float32_matmul_precision("highest")
    for dtype in (torch.float32, torch.bfloat16):
        for v in (32768, 65536):
            torch.manual_seed(588)
            case = random_case((4096, 1024, v), dtype, "cuda")
            for name, fn in (("materialized", materialized), (args.tiled or "native", score)):
                trace = Shapes(4096 * v)
                with trace:
                    case.evaluate(fn)
                torch.cuda.synchronize()
                print(
                    json.dumps(
                        dict(
                            dtype=str(dtype),
                            vocab=v,
                            scorer=name,
                            observed=trace.count,
                            largest=trace.largest,
                            at_least_dense=sorted(trace.dense),
                        )
                    ),
                    flush=True,
                )
                if fn is materialized or fn is native:
                    assert trace.dense, "Missing dense positive control"
                else:
                    assert trace.count and not trace.dense, "Check potential dense tensor"
            del case


if __name__ == "__main__":
    main()
