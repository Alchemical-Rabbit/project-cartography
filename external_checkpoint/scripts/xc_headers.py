"""Step 1: provenance graph, GGUF metadata and tensor-inventory comparison.

Reads (bounded): the pinned Hub file trees (LFS SHA-256 per file), the GGUF header
prefix of each compared main shard (smallest 4 MiB multiple holding it), the first
64 KiB of each Engram shard, and a window around the chat-template field of the
remaining release main shards. Local stock headers are read from disk.

Outputs:
  results/provenance.json       file-level identity graph (LFS SHA-256, sizes, size deltas)
  results/headers.json          KV metadata diffs, tokenizer hashes, template hashes, split keys
  results/tensor_inventory.json per-tensor type/shape comparison, bits per weight by component
  external/templates/*.jinja    extracted templates (untrusted data, git-ignored)
"""
from __future__ import annotations

import collections
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402
from inventory import component_of  # noqa: E402  (Cartography I classifier, scripts/inventory.py:28)

DA = "davidau"
DL = "daslab"
MAIN_FULL = {
    "davidau_q4km": (DA, "Qwen4-35B-A3B-TBrill-2.0-200x-Q4_K_M-00001-of-00002.gguf"),
    "davidau_q8_0": (DA, "Qwen4-35B-A3B-TBrill-2.0-200x-Q8_0-00001-of-00002.gguf"),
    "davidau_q4km_single": (DA, "Qwen4-35B-A3B-TBrill-Q4_K_M.gguf"),
    "davidau_gsq_iq2s": (DA, "Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-IQ2_S-00001-of-00002.gguf"),
    "daslab_gsq_iq2s": (DL, "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf"),
}
ENGRAM_SMALL = {
    "davidau_q4km_engram(Q5_0)": (DA, "Qwen4-35B-A3B-TBrill-2.0-200x-Q4_K_M-00002-of-00002.gguf"),
    "davidau_hotswap_q4_0": (DA, "ngram-hotswap/Qwen4-35B-A3B-ngramQ--4_0-00002-of-00002.gguf"),
    "davidau_hotswap_q8_0": (DA, "ngram-hotswap/Qwen4-35B-A3B-ngram-Q--8_0-00002-of-00002.gguf"),
    "davidau_hotswap_bf16": (DA, "ngram-hotswap/Qwen4-35B-A3B-ngramBF--16-00002-of-00002.gguf"),
}
TEMPLATE_ONLY = {
    "davidau_iq4xs": (DA, "Qwen4-35B-A3B-TBrill-2.0-200x-IQ4_XS-00001-of-00002.gguf"),
    "davidau_q5km": (DA, "Qwen4-35B-A3B-TBrill-2.0-200x-Q5_K_M-00001-of-00002.gguf"),
    "davidau_q6k": (DA, "Qwen4-35B-A3B-TBrill-2.0-200x-Q6_K-00001-of-00002.gguf"),
    "davidau_gsq_iq3s": (DA, "Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-IQ3_S-00001-of-00002.gguf"),
    "davidau_gsq_iq3xxs": (DA, "Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-IQ3_XXS-00001-of-00002.gguf"),
    "davidau_gsq_q2kxl": (DA, "Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-Q2_K_XL-00001-of-00002.gguf"),
}
TEMPLATE_KEY = b"tokenizer.chat_template"
TDIR = X.EXT / "templates"


def kv_view(hdr: dict) -> dict:
    return {k: v for k, v in hdr["kv"].items()}


def kv_diff(a: dict, b: dict) -> dict:
    ka, kb = set(a), set(b)
    changed = {}
    for k in sorted(ka & kb):
        if a[k] != b[k]:
            va, vb = a[k], b[k]
            if k == "tokenizer.chat_template":
                va = {"chars": len(va), "bytes": len(va.encode()), "sha256": X.sha(va)}
                vb = {"chars": len(vb), "bytes": len(vb.encode()), "sha256": X.sha(vb)}
            changed[k] = {"a": va, "b": vb}
    return {"only_a": {k: _short(a[k]) for k in sorted(ka - kb)},
            "only_b": {k: _short(b[k]) for k in sorted(kb - ka)},
            "changed": changed,
            "identical_keys": len([k for k in ka & kb if a[k] == b[k]])}


def _short(v):
    if isinstance(v, str) and len(v) > 300:
        return {"chars": len(v), "sha256": X.sha(v)}
    return v


def template_entry(text: str, label: str) -> dict:
    TDIR.mkdir(parents=True, exist_ok=True)
    p = TDIR / f"{label}.jinja"
    p.write_text(text)
    return {"file": str(p.relative_to(X.XC)), "chars": len(text), "bytes": len(text.encode()),
            "lines": text.count("\n") + 1, "sha256": X.sha(text)}


def summarize(hdr: dict, label: str) -> dict:
    kv = hdr["kv"]
    out = {"version": hdr["version"], "n_tensors": hdr["n_tensors"], "n_kv": hdr["n_kv"],
           "header_bytes": hdr["header_bytes"], "data_start": hdr["data_start"], "alignment": hdr["alignment"],
           "tokenizer_hashes": {k: kv[k]["sha256"] for k in ("tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                                                              "tokenizer.ggml.merges") if isinstance(kv.get(k), dict)},
           "special_ids": {k: kv.get(k) for k in kv if k.startswith("tokenizer.ggml.") and k.endswith("_id")},
           "split": {k: kv[k] for k in kv if k.startswith("split.")},
           "quantize": {k: kv[k] for k in kv if k.startswith("quantize.")},
           "general": {k: kv[k] for k in kv if k.startswith("general.")}}
    if "tokenizer.chat_template" in kv:
        out["chat_template"] = template_entry(kv["tokenizer.chat_template"], label)
    out["other_templates"] = [k for k in kv if k.startswith("tokenizer.chat_template.")]
    return out


def template_window(key: str, path: str, ref_offset: int, ref_len: int) -> dict:
    """Read only a window around the expected template field and extract it."""
    pad = 64 * 1024
    a = max(0, ref_offset - pad)
    b = ref_offset + ref_len + pad
    buf = X.fetch(key, path, (a, b - 1))
    i = buf.find(TEMPLATE_KEY)
    if i < 8:
        return {"found": False, "window": [a, b]}
    vt, n = struct.unpack_from("<IQ", buf, i + len(TEMPLATE_KEY))
    s = i + len(TEMPLATE_KEY) + 12
    if vt != 8 or s + n > len(buf):
        return {"found": False, "window": [a, b], "reason": "value extends past window"}
    text = buf[s:s + n].decode("utf-8")
    return {"found": True, "window": [a, b], "field_offset": a + i - 8, "bytes": n, "sha256": X.sha(text)}


def bpw_by_component(hdr: dict) -> dict:
    acc = collections.defaultdict(lambda: [0, 0, collections.Counter()])
    for t in hdr["tensors"]:
        comp, _ = component_of(t["name"])
        n = 1
        for x in t["ne"]:
            n *= x
        acc[comp][0] += n
        acc[comp][1] += t["n_bytes"] or 0
        acc[comp][2][t["type"]] += n
    return {c: {"params": v[0], "bytes": v[1], "bits_per_weight": round(8 * v[1] / v[0], 4),
                "type_share": {k: round(x / v[0], 4) for k, x in v[2].most_common()}}
            for c, v in sorted(acc.items())}


def inventory_diff(a: dict, b: dict) -> dict:
    A, B = X.tensor_map(a), X.tensor_map(b)
    common = sorted(set(A) & set(B))
    shape_diff = [n for n in common if A[n]["ne"] != B[n]["ne"]]
    type_pairs = collections.Counter()
    by_comp = collections.defaultdict(collections.Counter)
    for n in common:
        type_pairs[f"{A[n]['type']}->{B[n]['type']}"] += 1
        by_comp[component_of(n)[0]][f"{A[n]['type']}->{B[n]['type']}"] += 1
    same_rel_offsets = all(A[n]["offset"] == B[n]["offset"] for n in common)
    return {"n_a": len(A), "n_b": len(B), "only_a": sorted(set(A) - set(B)), "only_b": sorted(set(B) - set(A)),
            "shape_differences": shape_diff, "same_type": sum(A[n]["type"] == B[n]["type"] for n in common),
            "type_transitions": dict(type_pairs.most_common()),
            "type_transitions_by_component": {k: dict(v.most_common()) for k, v in sorted(by_comp.items())},
            "same_tensor_order": [t["name"] for t in a["tensors"]] == [t["name"] for t in b["tensors"]],
            "same_relative_data_offsets": same_rel_offsets,
            "data_bytes_a": sum(t["n_bytes"] for t in a["tensors"]),
            "data_bytes_b": sum(t["n_bytes"] for t in b["tensors"])}


def main() -> None:
    lfs = {k: X.lfs_index(k) for k in X.REPOS}
    X.fetch_api(DA, "revision")
    X.fetch_api(DL, "revision")

    # ---------------- provenance graph from LFS object ids
    by_oid = collections.defaultdict(list)
    for k, files in lfs.items():
        for p, e in files.items():
            if e["sha256"]:
                by_oid[e["sha256"]].append(f"{X.REPOS[k][0]}/{p}")
    stock_oid = {"local stock Engram shard (UD-Q4_K_M 00002, sha256 computed here)": X.STOCK_ENGRAM_SHA256}
    shared = {oid: paths for oid, paths in by_oid.items() if len(paths) > 1}
    gsq_pairs = []
    for q in ("IQ2_S", "IQ3_S", "IQ3_XXS", "Q2_K_XL"):
        d = lfs[DA][f"Qwen4-35B-A3B-GSQ-RCO-TBrill-2.0-200x-{q}-00001-of-00002.gguf"]["size"]
        s = lfs[DL][f"Qwen4-35B-A3B-GSQ-RCO-{q}-00001-of-00002.gguf"]["size"]
        gsq_pairs.append({"quant": q, "davidau_bytes": d, "daslab_bytes": s, "delta": d - s})
    prov = {"lfs": lfs, "shared_objects": shared, "gsq_main_shard_size_pairs": gsq_pairs,
            "stock_engram_sha256": stock_oid,
            "stock_engram_in_external_repos": [p for oid, ps in by_oid.items() if oid == X.STOCK_ENGRAM_SHA256 for p in ps]}
    X.write_json("provenance.json", prov, __file__)

    # ---------------- headers
    hdrs: dict[str, dict] = {}
    raw: dict[str, bytes] = {}
    hdrs["stock_main"], raw["stock_main"] = X.local_header(X.STOCK_MAIN)
    hdrs["stock_engram"], _ = X.local_header(X.STOCK_ENGRAM)
    hdrs["stock_bf16"], _ = X.local_header(X.STOCK_BF16)
    for lab, (k, p) in MAIN_FULL.items():
        hdrs[lab], raw[lab] = X.remote_header(k, p)
    for lab, (k, p) in ENGRAM_SMALL.items():
        hdrs[lab], _ = X.small_header(k, p)

    summ = {lab: summarize(h, lab) for lab, h in hdrs.items()}
    official = (Path("/data/qwen4-reference/stock/tokenizer-compat/chat_template.jinja")).read_text()
    summ["official_compat_template"] = {"chat_template": template_entry(official, "official_compat")}

    # template field offset in the DavidAU Q4_K_M header, then window reads for the rest of the release
    qbuf = raw["davidau_q4km"]
    qi = qbuf.find(TEMPLATE_KEY) - 8
    qlen = len(hdrs["davidau_q4km"]["kv"]["tokenizer.chat_template"].encode())
    release_templates = {lab: template_window(k, p, qi, qlen) for lab, (k, p) in TEMPLATE_ONLY.items()}
    release_templates["davidau_q4km"] = {"found": True, "field_offset": qi, "bytes": qlen,
                                         "sha256": X.sha(hdrs["davidau_q4km"]["kv"]["tokenizer.chat_template"])}

    kv = {lab: kv_view(h) for lab, h in hdrs.items()}
    diffs = {
        "stock_main__vs__davidau_q4km": kv_diff(kv["stock_main"], kv["davidau_q4km"]),
        "davidau_q4km__vs__davidau_q8_0": kv_diff(kv["davidau_q4km"], kv["davidau_q8_0"]),
        "davidau_q4km__vs__davidau_q4km_single": kv_diff(kv["davidau_q4km"], kv["davidau_q4km_single"]),
        "daslab_gsq_iq2s__vs__davidau_gsq_iq2s": kv_diff(kv["daslab_gsq_iq2s"], kv["davidau_gsq_iq2s"]),
        "stock_main__vs__daslab_gsq_iq2s": kv_diff(kv["stock_main"], kv["daslab_gsq_iq2s"]),
        "stock_main__vs__stock_bf16": kv_diff(kv["stock_main"], kv["stock_bf16"]),
        "stock_engram__vs__davidau_q4km_engram": kv_diff(kv["stock_engram"], kv["davidau_q4km_engram(Q5_0)"]),
        "stock_engram__vs__davidau_hotswap_q8_0": kv_diff(kv["stock_engram"], kv["davidau_hotswap_q8_0"]),
    }
    X.write_json("headers.json", {"files": {lab: {"source": (MAIN_FULL | ENGRAM_SMALL).get(lab, ("local", lab))}
                                             | summ[lab] for lab in summ},
                                  "release_template_identity": release_templates,
                                  "kv_diffs": diffs}, __file__)

    # ---------------- tensor inventory
    inv = {
        "stock_main__vs__davidau_q4km": inventory_diff(hdrs["stock_main"], hdrs["davidau_q4km"]),
        "stock_main__vs__davidau_q8_0": inventory_diff(hdrs["stock_main"], hdrs["davidau_q8_0"]),
        "davidau_q4km__vs__davidau_q4km_single": inventory_diff(hdrs["davidau_q4km"], hdrs["davidau_q4km_single"]),
        "daslab_gsq_iq2s__vs__davidau_gsq_iq2s": inventory_diff(hdrs["daslab_gsq_iq2s"], hdrs["davidau_gsq_iq2s"]),
        "stock_bf16__vs__stock_main": inventory_diff(hdrs["stock_bf16"], hdrs["stock_main"]),
    }
    bpw = {lab: bpw_by_component(hdrs[lab]) for lab in ("stock_main", "stock_bf16", "davidau_q4km", "davidau_q8_0",
                                                          "davidau_gsq_iq2s", "daslab_gsq_iq2s")}
    engram = {lab: {"tensors": [{k: t[k] for k in ("name", "ne", "type", "n_bytes")} for t in hdrs[lab]["tensors"]],
                    "data_start": hdrs[lab]["data_start"], "split": summ[lab]["split"],
                    "general": summ[lab]["general"], "quantize": summ[lab]["quantize"], "n_kv": hdrs[lab]["n_kv"]}
              for lab in ["stock_engram", *ENGRAM_SMALL]}
    X.write_json("tensor_inventory.json", {"diffs": inv, "bits_per_weight_by_component": bpw,
                                           "engram_shards": engram}, __file__)
    print("ok", {k: (v["n_a"], v["n_b"], v["same_type"]) for k, v in inv.items()})


if __name__ == "__main__":
    main()
