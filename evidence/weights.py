"""Read the raw safetensors header and hash both weight ranges without loading the model."""

import hashlib
import json
import sys
from pathlib import Path

with Path(sys.argv[1]).open("rb") as stream:
    length = int.from_bytes(stream.read(8), "little")
    assert 0 < length < 100_000_000
    header = json.loads(stream.read(length))
    hashes = set()
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        tensor = header[name]
        start, end = tensor["data_offsets"]
        assert tensor["shape"] == [151936, 1024] and tensor["dtype"] == "BF16"
        assert end - start == 151936 * 1024 * 2
        stream.seek(8 + length + start)
        h = hashlib.sha256()
        for offset in range(start, end, 2**20):
            block = stream.read(min(end - offset, 2**20))
            assert block
            h.update(block)
        hashes.add(h.hexdigest())
        print(json.dumps({"name": name, **tensor, "sha256": h.hexdigest()}))
    assert len(hashes) == 1
