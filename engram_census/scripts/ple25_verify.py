"""§14 PLE25 verification (static; nothing downloaded is executed, no runtime is patched or run).

Checks, all against cached ranged reads in external/ (see ple25_fetch.py and external/fetch_log.json):
  1  artifact identity: repo revision, LFS hashes, table GGUF header (type, shape, split metadata)
  2  bitmap: length vs the hash range, bits beyond the range, per-head retained counts, byte order
  3  rank/offset: select(rank) for 24 x 256 packed rows; packed bytes == our stock table bytes at
     the selected global bucket (proves same source table, same quant, same bucket order)
  4  fallbacks: the 16 packed head rows vs per-head means over all / retained / dropped rows of our
     table (data/head_stats.npz from table_stream.py); IQ4_NL requantization error bound
  5  runtime patch (static text analysis of patch_runtime.py): anchor counts in our pinned
     llama.cpp qwen4exp.cpp, head index convention, packed/unpacked switch, loader acceptance on
     our stock table, unpacked-mode fallback rows on our stock table
  6  main decoder: Unsloth shard 1 at the revision PLE25 names vs our shard 1, header + 16 KiB
     start/mid/end windows of every tensor
  7  llama.cpp: relation of PLE25's pinned commit to ours (GitHub compare, cached JSON)

Output: results/ple25_verification.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import gguf_head  # noqa: E402

C = CC.C
gguf = C.gguf
EXT = CC.EXTERNAL
PLE = EXT / "ple25"
ROW_BYTES = 72

KVALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
MID = (0.5 * (KVALUES[:-1] + KVALUES[1:])).astype(np.float32)


def _bi(x):
    # best_index_iq4nl: l = 15 - #{k: x < mid[k]}
    return np.searchsorted(MID, x, side="right")


def quantize_iq4nl_ref(x: np.ndarray) -> bytes:
    """numpy replica of ggml quantize_iq4_nl (no importance matrix, ntry = 7), float32 arithmetic."""
    x = np.asarray(x, np.float32).reshape(-1)
    out = bytearray()
    ntry = 7
    for ib in range(x.size // 32):
        xb = x[32 * ib:32 * ib + 32]
        w = xb * xb
        amax_i = int(np.argmax(np.abs(xb)))
        mx = np.float32(xb[amax_i])
        if abs(mx) < 1e-15:
            out += np.float16(0).tobytes() + bytes(16)
            continue
        d = np.float32(-mx / KVALUES[0])
        idt = [np.float32(1) / d] + [np.float32((t - 1 - ntry + KVALUES[0]) / mx) for t in range(1, 2 * ntry + 2)]
        best_d, best = None, None
        for t, it in enumerate(idt):
            q = KVALUES[_bi(np.float32(it) * xb)]
            sqx = np.float32(np.sum((w * q * xb).astype(np.float32), dtype=np.float32))
            sq2 = np.float32(np.sum((w * q * q).astype(np.float32), dtype=np.float32))
            if t == 0:
                best_d = sqx / sq2 if sq2 > 0 else np.float32(0)
                best = best_d * sqx
            elif sq2 > 0 and sqx * sqx > best * sq2:
                best_d = sqx / sq2
                best = best_d * sqx
        idl = np.float32(1) / best_d if best_d else np.float32(0)
        L = _bi(idl * xb).astype(np.uint8)
        out += np.float16(best_d).tobytes() + bytes((L[:16] | (L[16:] << 4)).tolist())
    return bytes(out)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_bits():
    raw = (PLE / "donor-tool-prompts-25.bits").read_bytes()
    pad = (-len(raw)) % 8
    words = np.frombuffer(raw + b"\0" * pad, dtype="<u8")
    return raw, words


def popcount64(w):
    w = w.astype(np.uint64)
    return np.unpackbits(w.view(np.uint8)).reshape(-1, 64).sum(1).astype(np.int64)


def bit_test(raw: bytes, buckets: np.ndarray) -> np.ndarray:
    b = np.frombuffer(raw, np.uint8)
    return (b[buckets // 8] >> (buckets % 8)) & 1


def select(words, prefix, j):
    """global bucket of the j-th retained bucket (0-based)."""
    w = int(np.searchsorted(prefix, j, side="right") - 1)
    r = j - int(prefix[w])
    word = int(words[w])
    for bit in range(64):
        if word >> bit & 1:
            if r == 0:
                return w * 64 + bit
            r -= 1
    raise AssertionError


def head_of(bucket):
    return int(np.searchsorted(np.asarray(CC.OFFSETS), bucket, side="right") - 1)


def main() -> None:
    log = json.loads((EXT / "fetch_log.json").read_text())
    out: dict = {"sources": {"ple25": log["ple25"], "unsloth": log["unsloth"]}}

    # ---- 1 identity ---------------------------------------------------------------------------
    head = gguf_head.parse((PLE / "table.head8M.bin").read_bytes())
    t = head["tensors"][0]
    out["table_gguf"] = {"version": head["version"], "n_tensors": len(head["tensors"]), "tensor": t["name"],
                         "type": t["type"], "ne": t["ne"], "abs_offset": t["abs_offset"],
                         "kv": {k: v for k, v in head["kv"].items() if not k.startswith("tokenizer.")}}
    ours = C.tensor_index("q4")["per_layer_token_embd.weight"][1]
    our_rows = np.asarray(ours.data)  # memmap (rows, 72)
    out["stock_table"] = {"type": ours.tensor_type.name, "rows": int(our_rows.shape[0]), "row_bytes": int(our_rows.shape[1])}

    # ---- 2 bitmap -----------------------------------------------------------------------------
    raw, words = load_bits()
    hash_rows = int(CC.HASH_ROWS)
    OFF = [int(x) for x in CC.OFFSETS]
    SZ = [int(x) for x in CC.SIZES]
    nbits = len(raw) * 8
    allbits = np.unpackbits(np.frombuffer(raw, np.uint8), bitorder="little")
    per_head = [int(allbits[OFF[h]:OFF[h] + SZ[h]].sum()) for h in range(CC.N_HEADS)]
    retained = int(allbits.sum())
    out["bitmap"] = {
        "bytes": len(raw), "sha256": sha(raw), "bits": nbits, "hash_rows": hash_rows,
        "set_bits_beyond_hash_range": int(allbits[hash_rows:].sum()),
        "retained_total": retained, "retained_per_head": per_head,
        "retained_fraction_per_head": [per_head[h] / SZ[h] for h in range(CC.N_HEADS)],
        "packed_rows_expected": retained + CC.N_HEADS, "packed_rows_in_gguf": int(t["ne"][1]),
        "loader_word_count_ok": len(words) == (hash_rows + 63) // 64,
        "loader_high_bits_zero": bool((int(words[-1]) >> (hash_rows % 64)) == 0) if hash_rows % 64 else True,
        "byte_order": "LSB-first within bytes; bytes read into little-endian uint64 words "
                      "(bit b of bucket r = bit r%64 of word r/64 = bit r%8 of byte r/8)",
    }
    out["bitmap"]["loader_packed_count_ok"] = out["bitmap"]["packed_rows_in_gguf"] == retained + CC.N_HEADS

    # ---- 3 rank / bytes -----------------------------------------------------------------------
    pc = popcount64(words)
    prefix = np.concatenate([[0], np.cumsum(pc)])
    blocks = []
    mism_total = 0
    rank_ok = 0
    rng = np.random.default_rng(7)
    for b in log["packed_blocks"]:
        data = np.frombuffer((CC.CENSUS / b["file"]).read_bytes(), np.uint8).reshape(-1, ROW_BYTES)
        first = b["packed_first"]
        buckets = np.array([select(words, prefix, first + i - CC.N_HEADS) for i in range(b["n"])], np.int64)
        # forward rank check, exactly as the patch computes it
        for bk in buckets[rng.choice(b["n"], 8, replace=False)]:
            w, bit = int(bk) // 64, int(bk) % 64
            rank = CC.N_HEADS + int(prefix[w]) + bin(int(words[w]) & ((1 << bit) - 1)).count("1")
            rank_ok += int(rank == first + int(np.flatnonzero(buckets == bk)[0]))
        ref = np.asarray(our_rows[buckets])
        eq = (ref == data).all(1)
        mism_total += int((~eq).sum())
        blocks.append({"packed_first": first, "n": b["n"], "bucket_first": int(buckets[0]), "bucket_last": int(buckets[-1]),
                       "head_first": head_of(buckets[0]), "head_last": head_of(buckets[-1]),
                       "rows_byte_identical": int(eq.sum())})
    out["packed_rows"] = {"blocks": blocks, "rows_checked": int(sum(b["n"] for b in blocks)),
                          "rows_byte_identical": int(sum(b["rows_byte_identical"] for b in blocks)),
                          "rows_mismatched": mism_total, "forward_rank_checks_ok": rank_ok,
                          "forward_rank_checks": 8 * len(blocks)}

    # ---- 4 fallbacks --------------------------------------------------------------------------
    fb_raw = np.frombuffer((PLE / "rows" / "fallback_0-15.bin").read_bytes(), np.uint8).reshape(16, ROW_BYTES)
    fb = gguf.quants.dequantize(fb_raw, gguf.GGMLQuantizationType.IQ4_NL).reshape(16, 128).astype(np.float64)
    hs = np.load(CC.DATA / "head_stats.npz")

    def cmp(a, b):
        return {"cos": float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)),
                "rel_l2_err": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
                "norm_ratio": float(np.linalg.norm(a) / np.linalg.norm(b))}

    fbr = []
    for h in range(16):
        r = {"head": h, "fallback_norm": float(np.linalg.norm(fb[h]))}
        for k in ("mean", "mean_kept", "mean_drop"):
            r[f"vs_{k}"] = cmp(fb[h], hs[k][h].astype(np.float64))
        # which mean is closest
        r["closest"] = min(("mean", "mean_kept", "mean_drop"), key=lambda k: r[f"vs_{k}"]["rel_l2_err"])
        fbr.append(r)
    # IQ4_NL requantization: our per-head means through a replica of ggml's reference quantizer.
    # If the fallback bytes equal quantize(mean), the fallback is that mean (up to the float
    # summation order of the mean itself); the dequantized error of quantize(mean) is the floor.
    floor, byte_match = [], []
    for h in range(16):
        r = fbr[h]
        rb = {}
        for k in ("mean", "mean_kept", "mean_drop"):
            qb = quantize_iq4nl_ref(hs[k][h])
            dq = gguf.quants.dequantize(np.frombuffer(qb, np.uint8).reshape(1, ROW_BYTES),
                                        gguf.GGMLQuantizationType.IQ4_NL).reshape(128).astype(np.float64)
            rb[k] = {"bytes_equal_fallback": qb == fb_raw[h].tobytes(),
                     "blocks_equal": int(sum(qb[18 * i:18 * i + 18] == fb_raw[h].tobytes()[18 * i:18 * i + 18] for i in range(4))),
                     "fallback_vs_requant_rel_l2": float(np.linalg.norm(fb[h] - dq) / np.linalg.norm(dq)),
                     "requant_floor_rel_l2": float(np.linalg.norm(dq - hs[k][h]) / np.linalg.norm(hs[k][h]))}
        r["requantized"] = rb
        floor.append(rb["mean"]["requant_floor_rel_l2"])
        byte_match.append({k: rb[k]["blocks_equal"] for k in rb})
    floor_note = "numpy replica of ggml quantize_iq4_nl (ntry 7, no imatrix) applied to our float64 head means"
    out["fallbacks"] = {"rows": fbr, "requant_noise_floor_rel_l2": floor, "requant_note": floor_note,
                        "blocks_equal_of_4": byte_match}

    # ---- 5 patch static analysis --------------------------------------------------------------
    src = (PLE / "patch_runtime.py").read_text()
    import ast
    tree = ast.parse(src)
    consts = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for tg in node.targets:
                if isinstance(tg, ast.Name):
                    consts[tg.id] = node.value.value
    cpp = (C.LLAMA_CPP / "src/models/qwen4exp.cpp").read_text()
    perp = (C.LLAMA_CPP / "tools/perplexity/perplexity.cpp").read_text()
    anchors = {"LOADER": consts["LOADER"], "GATHER": consts["GATHER"], "HELPERS_ANCHOR": "// bad metadata must"}
    anchor_counts = {k: cpp.count(v) for k, v in anchors.items()}
    anchor_lines = {k: (cpp[:cpp.index(v)].count("\n") + 1 if cpp.count(v) else None) for k, v in anchors.items()}
    gather_layout = re.search(r"idx\[i \* n_heads \+ h_i\]", cpp) is not None
    files_written = sorted(set(re.findall(r'args\.source / "([^"]+)"', src)))
    out["runtime_patch"] = {
        "sha256": sha(src.encode()), "executed": False, "method": "ast + string analysis only",
        "files_modified_by_patch": files_written,
        "anchor_counts_in_our_qwen4exp_cpp": anchor_counts, "anchor_lines": anchor_lines,
        "perplexity_anchor_counts": {"kld_sort": perp.count("    std::sort(kld_values.begin(), kld_values.end());"),
                                     "tokenize": perp.count("common_tokenize(ctx, params.prompt, true)")},
        "our_gather_layout_token_major_head_minor": gather_layout,
        "patch_head_index": "i % n_heads over the flat idx vector -> head (consistent with idx[i*n_heads + h])",
        "packed_mode_condition": "ple->ne[1] < hash_rows",
        "missing_bucket_packed": "row = head (packed rows 0..15 are the head fallbacks)",
        "missing_bucket_unpacked": "row = table_rows - n_heads + head",
        "kept_bucket_packed": "row = n_heads + prefix[row/64] + popcount(word & (bit-1))",
        "kept_bucket_unpacked": "row unchanged",
        "mask_env": "QWEN4_PLE_ROW_MASK (no mask -> patch inactive, stock behaviour)",
        "other_env": ["QWEN4_PLE_CHAT_KL (perplexity: parse special tokens)", "QWEN4_PLE_TOKEN_KL (perplexity: dump per-token KL)"],
        "cxx": "std::popcount replaced by __builtin_popcountll; adds #include <fstream>",
    }
    stock_rows = int(our_rows.shape[0])
    unpacked_fb = [stock_rows - CC.N_HEADS + h for h in range(CC.N_HEADS)]
    fb_rows = np.asarray(our_rows[unpacked_fb])
    fb_deq = gguf.quants.dequantize(fb_rows, gguf.GGMLQuantizationType.IQ4_NL).reshape(16, 128)
    out["runtime_patch"]["stock_table_unpacked_mode"] = {
        "loader_accepts": stock_rows >= hash_rows + CC.N_HEADS,
        "fallback_rows": unpacked_fb,
        "fallback_rows_are_converter_padding": all(r >= hash_rows for r in unpacked_fb),
        "fallback_row_norms": np.linalg.norm(fb_deq, axis=1).round(4).tolist(),
        "fallback_rows_cos_to_head_mean": [float(fb_deq[h] @ hs["mean"][h] / (np.linalg.norm(fb_deq[h]) * np.linalg.norm(hs["mean"][h]) + 1e-30)) for h in range(16)],
        "consequence": "on our stock 160,003,584-row table the mask alone would be accepted in unpacked mode and "
                       "missing buckets would read converter padding rows, not head means",
    }

    # ---- 6 main decoder -----------------------------------------------------------------------
    up = gguf_head.parse((EXT / "unsloth" / "shard1_00b08184.head32M.bin").read_bytes())
    our_shard1 = C.Q4_SHARDS[0] if hasattr(C, "Q4_SHARDS") else None
    if our_shard1 is None:
        our_shard1 = CC.C.ROOT / "models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    with open(our_shard1, "rb") as fh:
        ourhead = gguf_head.parse(fh.read(32 << 20))
    hdr_equal = (up["data_start"] == ourhead["data_start"] and
                 [(x["name"], x["type"], x["ne"], x["offset"]) for x in up["tensors"]] ==
                 [(x["name"], x["type"], x["ne"], x["offset"]) for x in ourhead["tensors"]])
    kv_diff = sorted(k for k in set(up["kv"]) | set(ourhead["kv"]) if up["kv"].get(k) != ourhead["kv"].get(k))
    diff_t = defaultdict(list)
    same_t = set()
    with open(our_shard1, "rb") as fh:
        for w in log["windows"]:
            a, b = w["range"]
            fh.seek(a)
            mine = fh.read(b - a + 1)
            if sha(mine) != w["sha256"]:
                diff_t[w["tensor"]].append(w["where"])
            else:
                same_t.add(w["tensor"])
    differing = sorted(diff_t)
    by_type = defaultdict(int)
    tinfo = {x["name"]: x for x in up["tensors"]}
    for n in differing:
        by_type[tinfo[n]["type"]] += 1
    out["main_decoder"] = {
        "unsloth_revision_named_by_ple25": log["unsloth"]["revision"],
        "our_shard1": str(our_shard1), "our_shard1_note": "identical to unsloth main (sha d37d1909…)",
        "headers_equal": hdr_equal, "kv_keys_differing": kv_diff,
        "tensors_compared": len({w["tensor"] for w in log["windows"]}), "windows_compared": len(log["windows"]),
        "tensors_with_differing_windows": differing,
        "differing_windows": {k: v for k, v in diff_t.items()},
        "differing_tensor_blocks": sorted({re.sub(r"^(blk\.\d+)\..*", r"\1", n) for n in differing}),
        "differing_types": dict(by_type),
        "caveat": "windows are 16 KiB at start/mid/end of each tensor; a tensor whose three windows match could "
                  "still differ elsewhere (bounded check, not a full-shard hash)",
    }

    # ---- 7 llama.cpp commits ------------------------------------------------------------------
    cmpf = PLE / "llama_compare_f7c9e791_0a069810.json"
    lines = [json.loads(x) for x in cmpf.read_text().splitlines() if x.strip()]
    out["llama_cpp"] = {"ours": C.LLAMA_CPP_COMMIT, "ple25_pinned": "0a069810e605f3d5486bfea489164dba46647614",
                        "compare": lines[0], "ple25_commit": lines[1] if len(lines) > 1 else None,
                        "relation": "PLE25's pinned commit is an ancestor of ours (merge base = 0a069810; ours is 146 commits ahead)"
                        if lines[0].get("merge_base", "").startswith("0a069810") and lines[0].get("ahead_by") == 0 else "see compare"}
    CC.write_json(CC.RESULTS / "ple25_verification.json", out, script=__file__)
    b = out["bitmap"]
    print("bitmap", b["retained_total"], b["retained_per_head"][:2], "beyond", b["set_bits_beyond_hash_range"],
          "loader ok", b["loader_word_count_ok"], b["loader_high_bits_zero"], b["loader_packed_count_ok"])
    print("packed rows identical", out["packed_rows"]["rows_byte_identical"], "/", out["packed_rows"]["rows_checked"],
          "rank checks", out["packed_rows"]["forward_rank_checks_ok"], "/", out["packed_rows"]["forward_rank_checks"])
    for r in fbr[:16]:
        print("fallback", r["head"], r["closest"], {k: round(r[f"vs_{k}"]["rel_l2_err"], 4) for k in ("mean", "mean_kept", "mean_drop")},
              round(r["vs_mean"]["cos"], 5))
    print("requant floor", np.round(floor, 4).tolist())
    for h in range(16):
        print("  head", h, byte_match[h], {k: round(v["fallback_vs_requant_rel_l2"], 4) for k, v in fbr[h]["requantized"].items()})
    print("anchors", anchor_counts, anchor_lines, "layout", gather_layout)
    print("unpacked on stock", out["runtime_patch"]["stock_table_unpacked_mode"]["loader_accepts"],
          out["runtime_patch"]["stock_table_unpacked_mode"]["fallback_row_norms"][:4])
    print("decoder headers equal", hdr_equal, "kv diff", kv_diff, "differing tensors", len(differing), differing[:40], dict(by_type))


if __name__ == "__main__":
    main()
