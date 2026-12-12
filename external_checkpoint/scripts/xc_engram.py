"""Step 4: provenance and compatibility of the interchangeable ("hot-swap") Engram shards.

Shards (file 2 of 2, tensor per_layer_token_embd.weight, 128 x 160,003,584):
  stock IQ4_NL      local, = unsloth UD-Q4_K_M 00002 (LFS 419b9385...)
  DavidAU Q4_0      ngram-hotswap/...ngramQ--4_0  (= TBrill IQ4_XS 00002)
  DavidAU Q5_0      TBrill Q4_K_M 00002           (= Q5_K_M, Q6_K 00002, ngram-hotswap Q--5_0)
  Q8_0              ngram-hotswap/...Q--8_0       (= ISTA-DASLab ngram/...Q8_0, LFS 537fac73...)
  BF16              ngram-hotswap/...BF16--16     (= ISTA-DASLab ngram/...BF16, LFS 7acac59c...)

Checks: header compatibility with the runtime loader (name, shape >= hash rows, split keys, a
type the CPU get_rows supports), then 64 row windows (head starts, head ends, seeded interior,
padding) range-read and compared with our immutable BF16 table: byte equality for BF16, and
exact no-imatrix re-quantization (runtime ggml_quantize_chunk) for the quantized shards.
Output: results/engram_shards.json
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402
import census_common as CC  # noqa: E402

NAME = "per_layer_token_embd.weight"
DIM = 128
SHARDS = {
    "davidau_q4_0": ("davidau", "ngram-hotswap/Qwen4-35B-A3B-ngramQ--4_0-00002-of-00002.gguf"),
    "davidau_q5_0": ("davidau", "Qwen4-35B-A3B-TBrill-2.0-200x-Q4_K_M-00002-of-00002.gguf"),
    "q8_0_daslab_copy": ("davidau", "ngram-hotswap/Qwen4-35B-A3B-ngram-Q--8_0-00002-of-00002.gguf"),
    "bf16_daslab_copy": ("davidau", "ngram-hotswap/Qwen4-35B-A3B-ngramBF--16-00002-of-00002.gguf"),
}
GET_ROWS_TYPES = {"Q1_0", "Q2_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "MXFP4", "Q2_K", "Q3_K", "Q4_K",
                  "Q5_K", "Q6_K", "TQ1_0", "TQ2_0", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ1_M", "IQ4_NL",
                  "IQ4_XS", "IQ3_S", "IQ2_S", "F16", "BF16", "F32"}   # ggml-cpu/ops.cpp:5555 (f7c9e791)


def row_windows() -> list[tuple[str, int, int]]:
    w = []
    for h, (o, s) in enumerate(zip(CC.OFFSETS, CC.SIZES)):
        w.append((f"head{h}_start", int(o), 8))
        w.append((f"head{h}_end", int(o + s) - 8, 8))
    rng = np.random.default_rng(20261211)
    for i, r in enumerate(sorted(rng.integers(0, CC.HASH_ROWS - 16, size=28))):
        w.append((f"interior{i}", int(r), 16))
    w.append(("padding_first", CC.HASH_ROWS, 16))
    w.append(("padding_last", 160003584 - 16, 16))
    w.append(("row0", 0, 16))
    w.append(("last_hash_rows", CC.HASH_ROWS - 16, 16))
    return w


def main() -> None:
    bf, _ = X.local_header(X.STOCK_BF16)
    B = X.tensor_map(bf)[NAME]
    st, _ = X.local_header(X.STOCK_ENGRAM)
    S = X.tensor_map(st)[NAME]
    hdrs = {}
    for lab, (k, p) in SHARDS.items():
        hdrs[lab], _ = X.small_header(k, p)
    hdrs["stock_iq4_nl"] = st
    lfs = X.lfs_index("davidau")

    compat = {}
    for lab, h in hdrs.items():
        t = h["tensors"][0]
        compat[lab] = {
            "type": t["type"], "ne": t["ne"], "n_tensors": h["n_tensors"], "kv": h["kv"],
            "data_start": h["data_start"], "name_ok": t["name"] == NAME,
            "rows_cover_hash_range": t["ne"][1] >= CC.HASH_ROWS, "dim_ok": t["ne"][0] == DIM,
            "split_ok": h["kv"].get("split.no") == 1 and h["kv"].get("split.count") == 2
                        and h["kv"].get("split.tensors.count") == 912,
            "cpu_get_rows_supported": t["type"] in GET_ROWS_TYPES,
            "lazy_read_applies": t["n_bytes"] > 4 * 2**30,
            "bytes_per_row": t["n_bytes"] // t["ne"][1],
            "lfs_sha256": X.STOCK_ENGRAM_SHA256 if lab == "stock_iq4_nl" else lfs[SHARDS[lab][1]]["sha256"],
        }

    wins = row_windows()
    for lab, (k, p) in SHARDS.items():
        X._final_url(X.hf_url(k, p))

    def ref_rows(r0, n):
        return X.bf16_to_f32(X.local_bytes(X.STOCK_BF16, B["abs_offset"] + r0 * DIM * 2, n * DIM * 2)).reshape(n, DIM)

    def shard_rows(lab, r0, n):
        h = hdrs[lab]
        t = h["tensors"][0]
        rb = t["n_bytes"] // t["ne"][1]
        a = t["abs_offset"] + r0 * rb
        if lab == "stock_iq4_nl":
            return t["type"], X.local_bytes(X.STOCK_ENGRAM, a, n * rb), rb
        k, p = SHARDS[lab]
        return t["type"], X.fetch(k, p, (a, a + n * rb - 1)), rb

    def one(args):
        lab, (wname, r0, n) = args
        typ, raw, rb = shard_rows(lab, r0, n)
        ref = ref_rows(r0, n)
        bf_raw = X.local_bytes(X.STOCK_BF16, B["abs_offset"] + r0 * DIM * 2, n * DIM * 2)
        if typ == "BF16":
            exact = raw == bf_raw
            rows_exact = [raw[i * rb:(i + 1) * rb] == bf_raw[i * 256:(i + 1) * 256] for i in range(n)]
            dq = X.bf16_to_f32(raw).reshape(n, DIM)
        else:
            rq = X.ggml_requant(ref.reshape(-1), typ, DIM)
            exact = rq == raw if rq is not None else None
            rows_exact = [rq[i * rb:(i + 1) * rb] == raw[i * rb:(i + 1) * rb] for i in range(n)] if rq else []
            dq = X.dequant(raw, typ).reshape(n, DIM)
        nz = np.linalg.norm(ref, axis=1) > 0
        rel = (np.linalg.norm(dq - ref, axis=1)[nz] / np.linalg.norm(ref, axis=1)[nz]) if nz.any() else np.array([0.0])
        return {"shard": lab, "window": wname, "row0": r0, "n_rows": n, "type": typ, "exact": exact,
                "rows_exact_fraction": float(np.mean(rows_exact)) if rows_exact else None,
                "ref_all_zero_rows": int((~nz).sum()), "shard_all_zero_rows": int((np.abs(dq).sum(axis=1) == 0).sum()),
                "median_row_relerr": float(np.median(rel)), "max_row_relerr": float(np.max(rel))}

    jobs = [(lab, w) for lab in [*SHARDS, "stock_iq4_nl"] for w in wins]
    with ThreadPoolExecutor(12) as ex:
        recs = list(ex.map(one, jobs))

    summ = {}
    for lab in [*SHARDS, "stock_iq4_nl"]:
        rs = [r for r in recs if r["shard"] == lab]
        ex_ = [r["exact"] for r in rs if r["exact"] is not None]
        summ[lab] = {"type": rs[0]["type"], "windows": len(rs), "rows": sum(r["n_rows"] for r in rs),
                     "windows_exact": f"{sum(ex_)}/{len(ex_)}",
                     "min_rows_exact_fraction": min(r["rows_exact_fraction"] for r in rs if r["rows_exact_fraction"] is not None),
                     "median_row_relerr": float(np.median([r["median_row_relerr"] for r in rs])),
                     "padding_rows_zero_in_ref_and_shard": all(r["ref_all_zero_rows"] == r["n_rows"] == r["shard_all_zero_rows"]
                                                              for r in rs if r["window"].startswith("padding"))}
    X.write_json("engram_shards.json", {
        "reference": "local immutable BF16 GGUF Engram table (models/float), read-only",
        "hash_rows": CC.HASH_ROWS, "table_rows": 160003584,
        "loader_requirements": {
            "rows": "ne[1] >= max(offset+size) = 160,003,086 (qwen4exp.cpp:200-214)",
            "split_implicit": "loaded as file 2 of the main shard's split set, the shard must carry split.no == 1 and "
                              "follow the split file-name prefix (llama-model-loader.cpp:611-635, 687-696): rename or link",
            "split_explicit": "--ple/--shard FNAME (common/arg.cpp:3052) takes any PLE-only GGUF (1 tensor, "
                              "per_layer_token_embd.weight) from any path; it overrides the model's own table, a "
                              "PLE-only backbone split is then skipped (llama-model-loader.cpp:644-735). No renaming, "
                              "and a single-file model (our BF16 GGUF) can take an external table too",
            "types": "CPU get_rows (ggml-cpu/ops.cpp:5555) supports all five types; tables > 4 GiB are lazy-read from mmap",
        },
        "compatibility": compat, "summary": summ, "windows": recs}, __file__)
    for k, v in summ.items():
        print(k, v)
    for k, v in compat.items():
        print(k, {x: v[x] for x in ("type", "name_ok", "rows_cover_hash_range", "split_ok", "cpu_get_rows_supported",
                                    "bytes_per_row", "data_start")})


if __name__ == "__main__":
    main()
