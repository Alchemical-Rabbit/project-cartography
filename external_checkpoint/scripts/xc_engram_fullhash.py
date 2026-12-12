"""Step 4b: full-table identity of the published BF16 Engram shard with our BF16 table, without downloading it.

The shard is a 192-byte GGUF header followed by the table. We hash (the shard's own header bytes,
range-read) + (our BF16 GGUF's per_layer_token_embd bytes, read locally) and compare with the
shard's LFS SHA-256 (the Hub's content address of the whole 40.96 GB file).
Output: results/engram_bf16_fullhash.json
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402

PATH = "ngram-hotswap/Qwen4-35B-A3B-ngramBF--16-00002-of-00002.gguf"


def main() -> None:
    hdr, prefix = X.small_header("davidau", PATH)
    t = hdr["tensors"][0]
    head = prefix[:hdr["data_start"]]
    bf, _ = X.local_header(X.STOCK_BF16)
    B = X.tensor_map(bf)["per_layer_token_embd.weight"]
    assert B["type"] == "BF16" and B["ne"] == t["ne"] and B["n_bytes"] == t["n_bytes"]
    lfs = X.lfs_index("davidau")[PATH]
    h = hashlib.sha256(head)
    t0 = time.time()
    with open(X.STOCK_BF16, "rb") as f:
        f.seek(B["abs_offset"])
        left = B["n_bytes"]
        while left:
            b = f.read(min(left, 64 << 20))
            h.update(b)
            left -= len(b)
    d = h.hexdigest()
    X.write_json("engram_bf16_fullhash.json", {
        "shard": PATH, "also_published_as": "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF ngram/Qwen4-35B-A3B-ngram-BF16.gguf",
        "shard_lfs_sha256": lfs["sha256"], "shard_size": lfs["size"],
        "sha256_of_shard_header_plus_our_bf16_table": d, "bytes_hashed": len(head) + B["n_bytes"],
        "identical": d == lfs["sha256"], "seconds": round(time.time() - t0, 1)}, __file__)
    print(d, lfs["sha256"], d == lfs["sha256"])


if __name__ == "__main__":
    main()
