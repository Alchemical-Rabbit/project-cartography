"""Cartography V Addendum A1 — complete Swift Engram (PLE) table equality verification (PROTOCOL_ADDENDUM.md).

Steps (each writes one JSON under addenda/A1_swift_ple/results/; run in order, or `all`):
  preflight   V1–V8: pinned revision, file identities, local stock SHA-256 (+ stock tensor-payload SHA-256 of all 137
              Engram tensors), index, independently re-resolved Swift header, stock offsets, pinned-resolve HEAD,
              Cartography V cache integrity                                                  -> a1_preflight.json
  residual    exact residual byte ranges of parts 120–127 (minus Xet-proven, minus verified cached windows), retrieval
              windows <= 32 MiB, allowance check                                             -> a1_residual_plan.json
  wholefile   §A1.8: SHA-256(Swift header || stock payload at Swift offsets) vs Swift LFS SHA-256 (no payload read)
                                                                                             -> a1_whole_file_test.json
  acquire     exact-206 ranged reads of every residual window (A1 allowance, A1 ledger)      -> a1_acquisition.json
  compare     every Swift-served byte of parts 120–127 vs local stock; per-part Swift payload SHA-256
                                                                                             -> a1_exhaustive_comparison.json
  context     nine non-table Engram tensors, head organisation, config                       -> a1_engram_context.json
Usage: ionice -c3 nice -n 10 env CUDA_VISIBLE_DEVICES='' ../../../weightspace_atlas/.venv/bin/python -I \
         scripts/verify_swift_ple.py all
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a1_common as C  # noqa: E402

P, W = C.P, C.W
np = P.np
HF = "https://huggingface.co"
WINDOW = 32 * 2**20
STOCK_SHARDS = [f"model-{i:05d}-of-00033.safetensors" for i in (*range(1, 12), 32, 33)]
SWIFT_FILES = STOCK_SHARDS + ["config.json", "model.safetensors.index.json"]


def registry() -> dict:
    return json.loads((P.PA / "ARTIFACT_REGISTRY.json").read_text())


def reg_tree(key: str) -> dict:
    return {r["path"]: r for r in registry()["subjects"][key]["tree"] if r["type"] == "file"}


def tree_now(key: str) -> dict:
    """The Hub's file listing for the pinned revision, now (same call as Stage A)."""
    repo, rev = P.REPOS[key]
    out, url = [], f"{HF}/api/models/{repo}/tree/{rev}?recursive=true&expand=true"
    while url:
        body, hdr = P.api_json(url, want_headers=True)
        out += body
        link = hdr.get("Link") or hdr.get("link") or ""
        url = None
        for part in link.split(","):
            if 'rel="next"' in part:
                url = part.split(";")[0].strip().strip("<>")
    rows = {}
    for e in out:
        if e.get("type") != "file":
            continue
        r = {"size": e.get("size"), "oid": e.get("oid")}
        if e.get("lfs"):
            r["lfs_sha256"] = e["lfs"]["oid"]
        if e.get("xetHash"):
            r["xet_hash"] = e["xetHash"]
        rows[e["path"]] = r
    return rows


def git_blob_sha1(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def cv_ledger() -> list[dict]:
    return P._ledger_rows()


def cv_cached(key: str, path: str, a: int, b: int) -> Path:
    return P._local_path(key, path, (a, b))


def parse_header(raw8: bytes, raw: bytes) -> tuple[int, dict]:
    n = int.from_bytes(raw8, "little")
    assert n == len(raw)
    return n, json.loads(raw)


def cv_header(key: str, path: str) -> tuple[int, dict, bytes, bytes]:
    """A header from the Cartography V cache only (never fetched here), with ledger SHA-256 checks."""
    led = {(r["path"], tuple(r["range"])): r for r in cv_ledger() if r["key"] == key and r["kind"] == "header" and r["range"]}
    p8 = cv_cached(key, path, 0, 7)
    raw8 = p8.read_bytes()
    assert hashlib.sha256(raw8).hexdigest() == led[(path, (0, 7))]["sha256"]
    n = int.from_bytes(raw8, "little")
    raw = cv_cached(key, path, 8, 8 + n - 1).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == led[(path, (8, 8 + n - 1))]["sha256"]
    return n, json.loads(raw), raw8, raw


def loc(hdr: dict, n: int, name: str) -> dict:
    h = hdr[name]
    a, b = h["data_offsets"]
    return {"dtype": h["dtype"], "shape": h["shape"], "start": 8 + n + a, "end": 8 + n + b, "bytes": b - a}


# ---------------------------------------------------------------- local stock pass (V3 + stock payload hashes)
def _hash_shard(args) -> dict:
    shard, tensors = args                          # tensors: [(name, start, end)]
    path = P.STOCK_LOCAL / shard
    t0, whole = time.time(), hashlib.sha256()
    hs = {n: hashlib.sha256() for n, _, _ in tensors}
    fd = os.open(path, os.O_RDONLY)
    try:
        size, pos, CH = os.fstat(fd).st_size, 0, 16 * 2**20
        while pos < size:
            buf = os.pread(fd, min(CH, size - pos), pos)
            whole.update(buf)
            for n, a, b in tensors:
                lo, hi = max(a, pos), min(b, pos + len(buf))
                if lo < hi:
                    hs[n].update(memoryview(buf)[lo - pos: hi - pos])
            os.posix_fadvise(fd, pos, len(buf), os.POSIX_FADV_DONTNEED)
            pos += len(buf)
    finally:
        os.close(fd)
    return {"shard": shard, "bytes": size, "sha256": whole.hexdigest(), "seconds": round(time.time() - t0, 1),
            "tensor_payload_sha256": {n: h.hexdigest() for n, h in hs.items()}}


def engram_names() -> list[str]:
    return [C.part_name(i) for i in range(C.N_PARTS)] + C.CONTEXT


def preflight() -> dict:
    out: dict = {"checks": {}}
    ck = out["checks"]
    sw_repo, sw_rev = P.REPOS["swift"]
    st_repo, st_rev = P.REPOS["stock"]
    # V1 revisions
    sw_info = P.api_json(f"{HF}/api/models/{sw_repo}/revision/{sw_rev}")
    st_info = P.api_json(f"{HF}/api/models/{st_repo}/revision/{st_rev}")
    sw_head = P.api_json(f"{HF}/api/models/{sw_repo}")
    out["V1"] = {"swift_pinned": sw_rev, "swift_revision_sha_reported": sw_info.get("sha"),
                 "swift_current_head": sw_head.get("sha"), "swift_head_last_modified": sw_head.get("lastModified"),
                 "newer_revision_exists": sw_head.get("sha") != sw_rev, "substituted": False,
                 "stock_pinned": st_rev, "stock_revision_sha_reported": st_info.get("sha")}
    ck["V1_revision"] = sw_info.get("sha") == sw_rev and st_info.get("sha") == st_rev
    # V2 file identities at the pinned revision (now vs registry)
    tn = {"swift": tree_now("swift"), "stock": tree_now("stock")}
    v2 = []
    for key, files in (("swift", SWIFT_FILES), ("stock", SWIFT_FILES)):
        rt = reg_tree(key)
        for f in files:
            now, reg = tn[key].get(f), rt.get(f)
            fields = ("size", "oid", "lfs_sha256", "xet_hash")
            same = now is not None and reg is not None and all(now.get(k) == reg.get(k) for k in fields)
            v2.append({"subject": key, "file": f, **{k: (now or {}).get(k) for k in fields}, "equals_registry": same})
    out["V2"] = v2
    ck["V2_file_identity"] = all(r["equals_registry"] for r in v2)
    lfs_same = {f: tn["swift"][f].get("lfs_sha256") == tn["stock"][f].get("lfs_sha256")
                for f in STOCK_SHARDS if tn["swift"][f].get("lfs_sha256")}
    out["V2_swift_file_lfs_equals_stock"] = lfs_same
    # V6 / layout: stock local headers, Swift headers (fresh for 00011; cache for the rest)
    names = engram_names()
    wm_s = P.weight_map("stock_local")
    # V4 index: fresh vs Cartography V cache; blob id vs tree oid
    idx_fresh = C.whole_small("swift", "model.safetensors.index.json", "V4")
    idx_cache = (P.EXTERNAL / "bytes" / "swift" / "model.safetensors.index.json" / "whole").read_bytes()
    wm_d = json.loads(idx_fresh)["weight_map"]
    out["V4"] = {"fresh_sha256": hashlib.sha256(idx_fresh).hexdigest(), "equals_cv_cache": idx_fresh == idx_cache,
                 "git_blob_sha1": git_blob_sha1(idx_fresh), "tree_oid": tn["swift"]["model.safetensors.index.json"]["oid"],
                 "engram_tensor_files": sorted({wm_d[n] for n in names})}
    ck["V4_index"] = idx_fresh == idx_cache and out["V4"]["git_blob_sha1"] == out["V4"]["tree_oid"] and all(n in wm_d for n in names)
    # config (fresh) vs local stock config
    cfg_fresh = C.whole_small("swift", "config.json", "config")
    cfg_stock = (P.STOCK_LOCAL / "config.json").read_bytes()
    out["config"] = {"swift_sha256": hashlib.sha256(cfg_fresh).hexdigest(), "stock_local_sha256": hashlib.sha256(cfg_stock).hexdigest(),
                     "swift_git_blob_sha1": git_blob_sha1(cfg_fresh), "stock_tree_oid": tn["stock"]["config.json"]["oid"],
                     "byte_identical": cfg_fresh == cfg_stock}
    ck["config_identical"] = cfg_fresh == cfg_stock and git_blob_sha1(cfg_stock) == tn["stock"]["config.json"]["oid"]
    # V5 Swift header of model-00011 re-resolved independently (fresh, uncached) and compared with the cache
    size = reg_tree("swift")[C.SWIFT_FILE]["size"]
    raw8 = C.ranged("swift", C.SWIFT_FILE, 0, 7, size, "header", "V5", cache=False)
    n = int.from_bytes(raw8, "little")
    raw = C.ranged("swift", C.SWIFT_FILE, 8, 8 + n - 1, size, "header", "V5", cache=False)
    n_c, hdr_c, raw8_c, raw_c = cv_header("swift", C.SWIFT_FILE)
    hdr = json.loads(raw)
    tensors = sorted(((k, v) for k, v in hdr.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"][0])
    contiguous = tensors[0][1]["data_offsets"][0] == 0 and all(
        tensors[i][1]["data_offsets"][1] == tensors[i + 1][1]["data_offsets"][0] for i in range(len(tensors) - 1))
    parts_in_file = [k for k, _ in tensors]
    out["V5"] = {"file": C.SWIFT_FILE, "registered_size": size, "header_len": n, "header_sha256": hashlib.sha256(raw).hexdigest(),
                 "fresh_equals_cv_cache": raw8 == raw8_c and raw == raw_c, "tensors_in_order": parts_in_file,
                 "has_metadata_key": "__metadata__" in hdr, "data_contiguous_from_zero": contiguous,
                 "header_plus_data_equals_size": 8 + n + tensors[-1][1]["data_offsets"][1] == size}
    want = [C.part_name(i) for i in range(120, 128)]
    ok5 = (out["V5"]["fresh_equals_cv_cache"] and parts_in_file == want and contiguous and out["V5"]["header_plus_data_equals_size"]
           and all(hdr[k]["dtype"] == "BF16" and hdr[k]["shape"] == [C.PART_ROWS, C.PART_COLS] for k in want))
    # headers of the other Swift files holding Engram tensors (cache, ledger-checked); 00001–00010 must equal stock's
    sw_hdr = {C.SWIFT_FILE: (n, hdr)}
    hdr_equal_stock = {}
    for f in sorted({wm_d[x] for x in names} - {C.SWIFT_FILE}):
        n2, h2, r8, r = cv_header("swift", f)
        sw_hdr[f] = (n2, h2)
        with open(P.STOCK_LOCAL / f, "rb") as fh:
            s8 = fh.read(8)
            sraw = fh.read(int.from_bytes(s8, "little"))
        hdr_equal_stock[f] = (r8 + r) == (s8 + sraw)
    out["V5"]["other_swift_headers_equal_stock_header_bytes"] = hdr_equal_stock
    ck["V5_swift_header"] = ok5
    ck["V5_parts_0_119_headers_equal_stock"] = all(hdr_equal_stock[f"model-{i:05d}-of-00033.safetensors"] for i in range(1, 11))
    # V6 per-tensor layout: stock offsets from local headers; dtype/shape equal
    layout = []
    for name in names:
        ts = P.tensor_loc("stock_local", name)
        nd, hd = sw_hdr[wm_d[name]]
        td = loc(hd, nd, name)
        layout.append({"name": name, "dtype": ts["dtype"], "shape": ts["shape"], "bytes": ts["bytes"],
                       "stock_file": ts["file"], "stock_start": ts["start"], "swift_file": wm_d[name], "swift_start": td["start"],
                       "dtype_shape_equal": ts["dtype"] == td["dtype"] and ts["shape"] == td["shape"] and ts["bytes"] == td["bytes"]})
    out["V6_layout"] = layout
    ck["V6_layout"] = all(r["dtype_shape_equal"] for r in layout) and all(wm_s[r["name"]] == r["stock_file"] for r in layout)
    # V7 pinned resolve HEAD (no redirect) for every Swift file holding table parts
    v7 = {}
    for f in [f"model-{i:05d}-of-00033.safetensors" for i in range(1, 12)]:
        h = C.head_pinned("swift", f)
        reg = reg_tree("swift")[f]
        et = (h.get("x_linked_etag") or "").strip('"')
        h["etag_matches_lfs_sha256"] = et == reg["lfs_sha256"] if et else None
        h["size_matches"] = h.get("x_linked_size") == reg["size"] if h.get("x_linked_size") else None
        v7[f] = h
    out["V7"] = v7
    ck["V7_pinned_resolve"] = all(v["x_repo_commit"] == sw_rev and v["etag_matches_lfs_sha256"] is not False
                                  and v["size_matches"] is not False for v in v7.values())
    # V8 Cartography V cache integrity for every reused Swift window of Engram tensors
    reuse = [r for r in cv_ledger() if r["key"] == "swift" and r["kind"] == "payload" and r.get("label") in set(names)]
    bad = [r["range"] for r in reuse if hashlib.sha256(cv_cached("swift", r["path"], *r["range"]).read_bytes()).hexdigest() != r["sha256"]]
    out["V8"] = {"reused_windows": len(reuse), "reused_bytes": sum(r["bytes"] for r in reuse), "sha256_mismatches": bad}
    ck["V8_cache_integrity"] = not bad and len(reuse) > 0
    # V3 local stock: whole-shard SHA-256 vs pinned LFS SHA-256, and stock tensor-payload SHA-256 (one streaming pass)
    jobs = []
    for f in STOCK_SHARDS:
        ts = [(r["name"], r["stock_start"], r["stock_start"] + r["bytes"]) for r in layout if r["stock_file"] == f]
        jobs.append((f, ts))
    with ProcessPoolExecutor(4) as ex:
        res = list(ex.map(_hash_shard, jobs))
    v3, payload = [], {}
    for r in res:
        pinned = tn["stock"][r["shard"]]["lfs_sha256"]
        v3.append({"shard": r["shard"], "bytes": r["bytes"], "sha256": r["sha256"], "pinned_lfs_sha256": pinned,
                   "match": r["sha256"] == pinned, "seconds": r["seconds"]})
        payload.update(r["tensor_payload_sha256"])
    out["V3"] = v3
    out["stock_tensor_payload_sha256"] = payload
    ck["V3_local_stock"] = all(r["match"] for r in v3) and len(payload) == len(names)
    out["all_passed"] = all(ck.values())
    return out


# ---------------------------------------------------------------- residual plan
def _subtract(lo: int, hi: int, cover: list[tuple[int, int]]) -> list[tuple[int, int]]:
    gaps, p = [], lo
    for a, b in sorted((max(a, lo), min(b, hi)) for a, b in cover if a < hi and b > lo):
        if a > p:
            gaps.append((p, a))
        p = max(p, b)
    if p < hi:
        gaps.append((p, hi))
    return gaps


def _merge(iv: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def xet_recompute(d_lo: int, d_hi: int, s_lo: int) -> tuple[int, list]:
    """Recompute Xet identity coverage of one tensor from the cached Cartography V plans (identity_map.py rules A/B/C).
    Any cache miss would log to the A1 ledger, never to Cartography V's."""
    import identity_map as IM
    import xet_identity as X
    saved = P.LEDGER
    P.LEDGER = C.LEDGER
    try:
        iv, _ = IM.intervals("swift", C.SWIFT_FILE, C.SWIFT_FILE)
        return X.coverage(iv, d_lo, d_hi, s_lo)
    finally:
        P.LEDGER = saved


def residual() -> dict:
    pf = C.read("a1_preflight.json")
    assert pf["all_passed"], "pre-flight failed: no acquisition (PROTOCOL_ADDENDUM §A1.3)"
    im_path = P.RESULTS / "identity_map_swift.json"
    im = {r["name"]: r for r in json.loads(im_path.read_text())["tensors"]}
    lay = {r["name"]: r for r in pf["V6_layout"]}
    reuse = [r for r in cv_ledger() if r["key"] == "swift" and r["kind"] == "payload" and r["path"] == C.SWIFT_FILE]
    parts, windows = [], []
    for i in range(C.N_PARTS):
        name, L, m = C.part_name(i), lay[C.part_name(i)], im[C.part_name(i)]
        d_lo, d_hi, s_lo = L["swift_start"], L["swift_start"] + L["bytes"], L["stock_start"]
        row = {"part": i, "name": name, "swift_file": L["swift_file"], "swift_range": [d_lo, d_hi], "stock_file": L["stock_file"],
               "stock_range": [s_lo, s_lo + L["bytes"]], "cv_meta_method": m["meta_method"], "cv_proven_bytes": m["proven_bytes"]}
        assert m["d_start"] == d_lo and m["s_start"] == s_lo and m["d_file"] == L["swift_file"]
        if i < 120:
            assert m["meta_method"] == "lfs_sha256_whole_file" and m["proven_bytes"] == L["bytes"]
            assert pf["V2_swift_file_lfs_equals_stock"][L["swift_file"]] and d_lo == s_lo and L["swift_file"] == L["stock_file"]
            row.update({"proof": "lfs_sha256_whole_file", "residual": []})
            parts.append(row)
            continue
        gaps_cv = [tuple(g) for g in m["gaps"]]
        proven_cv = _subtract(d_lo, d_hi, gaps_cv)
        cov_now, gaps_now = xet_recompute(d_lo, d_hi, s_lo)
        assert cov_now == m["proven_bytes"] and [tuple(g) for g in gaps_now] == gaps_cv, "Xet coverage does not reproduce"
        cvw = _merge([(r["range"][0], r["range"][1] + 1) for r in reuse if d_lo <= r["range"][0] and r["range"][1] < d_hi])
        res = _subtract(d_lo, d_hi, proven_cv + cvw)
        for a, b in res:
            for w in range(a, b, WINDOW):
                windows.append({"part": i, "range": [w, min(b, w + WINDOW) - 1]})
        row.update({"proof": "xet_partial+direct", "xet_proven_intervals": proven_cv, "xet_proven_bytes": m["proven_bytes"],
                    "xet_recomputed_from_cached_plans": True, "cv_compared_windows": len(cvw),
                    "cv_compared_bytes": sum(b - a for a, b in cvw),
                    "cv_compared_bytes_outside_xet": sum(b - a for a, b in cvw) - sum(
                        max(0, min(b, y) - max(a, x)) for a, b in cvw for x, y in proven_cv),
                    "residual": res, "residual_bytes": sum(b - a for a, b in res)})
        parts.append(row)
    tot = sum(w["range"][1] - w["range"][0] + 1 for w in windows)
    return {"identity_map_source": {"path": str(im_path.relative_to(P.CARTO)), "sha256": W.sha256_file(im_path)},
            "window_max_bytes": WINDOW, "parts": parts, "windows": windows, "n_windows": len(windows),
            "residual_bytes_total": tot, "residual_gib": tot / 2**30, "allowance_bytes": C.ALLOWANCE_BYTES,
            "a1_payload_before": C.a1_payload_bytes(), "within_allowance": C.a1_payload_bytes() + tot <= C.ALLOWANCE_BYTES}


# ---------------------------------------------------------------- §A1.8 whole-file test
def wholefile() -> dict:
    pf = C.read("a1_preflight.json")
    size = reg_tree("swift")[C.SWIFT_FILE]["size"]
    raw8 = C.ranged("swift", C.SWIFT_FILE, 0, 7, size, "header", "A1.8", cache=False)
    raw = C.ranged("swift", C.SWIFT_FILE, 8, 8 + int.from_bytes(raw8, "little") - 1, size, "header", "A1.8", cache=False)
    assert hashlib.sha256(raw).hexdigest() == pf["V5"]["header_sha256"]
    h, n_bytes = hashlib.sha256(raw8 + raw), len(raw8) + len(raw)
    lay = {r["name"]: r for r in pf["V6_layout"]}
    for name in pf["V5"]["tensors_in_order"]:
        L = lay[name]
        assert L["swift_start"] == n_bytes
        mm = P._mm(L["stock_file"])
        for a in range(0, L["bytes"], 64 * 2**20):
            b = min(L["bytes"], a + 64 * 2**20)
            h.update(mm[L["stock_start"] + a: L["stock_start"] + b])
        n_bytes += L["bytes"]
    want = reg_tree("swift")[C.SWIFT_FILE]["lfs_sha256"]
    now = next(r for r in pf["V2"] if r["subject"] == "swift" and r["file"] == C.SWIFT_FILE)["lfs_sha256"]
    return {"file": C.SWIFT_FILE, "constructed_bytes": n_bytes, "registered_size": size,
            "constructed_sha256": h.hexdigest(), "swift_lfs_sha256_registry": want, "swift_lfs_sha256_now": now,
            "match": h.hexdigest() == want == now,
            "construction": "fresh Swift header bytes (8 + JSON) || local stock payload of parts in Swift header order at Swift data offsets",
            "swift_payload_bytes_used": 0}


# ---------------------------------------------------------------- acquisition
def acquire() -> dict:
    plan = C.read("a1_residual_plan.json")
    assert plan["within_allowance"], "residual exceeds the A1 allowance: INCOMPLETE, nothing fetched"
    size = reg_tree("swift")[C.SWIFT_FILE]["size"]
    t0 = time.time()

    def one(w):
        a, b = w["range"]
        d = C.ranged("swift", C.SWIFT_FILE, a, b, size, "payload", label=C.part_name(w["part"]))
        return len(d)

    with ThreadPoolExecutor(4) as ex:
        got = list(ex.map(one, plan["windows"]))
    rows = [r for r in C.a1_rows() if r["kind"] == "payload"]
    return {"windows": len(got), "bytes": sum(got), "seconds": round(time.time() - t0, 1),
            "a1_payload_bytes_total": C.a1_payload_bytes(), "allowance_bytes": C.ALLOWANCE_BYTES,
            "all_206_exact": all(r["http_status"] == 206 and r["content_range"] == f"bytes {r['range'][0]}-{r['range'][1]}/{size}"
                                 for r in rows)}


# ---------------------------------------------------------------- exhaustive comparison
def _diff_report(i: int, sw: bytes, st: bytes) -> dict:
    a = np.frombuffer(sw, np.uint16).reshape(C.PART_ROWS, C.PART_COLS)
    b = np.frombuffer(st, np.uint16).reshape(C.PART_ROWS, C.PART_COLS)
    r, c = np.nonzero(a != b)
    fa, fb = P.bf16_f32(a[r, c]), P.bf16_f32(b[r, c])
    sz = (fa == 0) & (fb == 0)
    d = np.abs(fa.astype(np.float64) - fb.astype(np.float64))
    return {"changed_elements": int(len(r)), "signed_zero_only": int(sz.sum()), "max_abs_delta": float(d.max()) if len(d) else 0.0,
            "rows_touched": int(len(np.unique(r))), "logical_rows_first": (i * C.PART_ROWS + r[:50]).tolist(), "cols_first": c[:50].tolist(),
            "stock_values_first": fb[:50].tolist(), "swift_values_first": fa[:50].tolist()}


def compare() -> dict:
    pf, plan = C.read("a1_preflight.json"), C.read("a1_residual_plan.json")
    lay = {r["name"]: r for r in pf["V6_layout"]}
    a1 = {tuple(r["range"]): r for r in C.a1_rows() if r["kind"] == "payload"}
    cv = {tuple(r["range"]): r for r in cv_ledger() if r["key"] == "swift" and r["kind"] == "payload" and r["path"] == C.SWIFT_FILE}
    rows = []
    for prow in plan["parts"]:
        i = prow["part"]
        if i < 120:
            continue
        L = lay[prow["name"]]
        d_lo, d_hi, s_lo = L["swift_start"], L["swift_start"] + L["bytes"], L["stock_start"]
        # source map with precedence A1 window > Cartography V window > Xet proof (stock bytes under the proof)
        segs = []
        for (a, b), r in a1.items():
            if d_lo <= a and b < d_hi:
                segs.append((a, b + 1, "a1", r))
        covered = _merge([(a, b) for a, b, _, _ in segs])
        for (a, b), r in sorted(cv.items()):          # Cartography V windows may overlap each other (part 127)
            if d_lo <= a and b < d_hi:
                pieces = _subtract(a, b + 1, covered)
                segs += [(x, y, "cv", r) for x, y in pieces]
                covered = _merge(covered + pieces)
        for x, y in _subtract(d_lo, d_hi, covered):
            if any(x >= p and y <= q for p, q in prow["xet_proven_intervals"]):
                segs.append((x, y, "xet", None))
            else:
                segs.append((x, y, "missing", None))
        segs.sort()
        assert segs[0][0] == d_lo and segs[-1][1] == d_hi and all(segs[k][1] == segs[k + 1][0] for k in range(len(segs) - 1))
        mm = P._mm(L["stock_file"])
        h_sw, h_served = hashlib.sha256(), {"a1": 0, "cv": 0, "xet": 0, "missing": 0}
        sha_bad, mism, mism_bytes = [], 0, 0
        buf_cache: dict = {}
        for x, y, src, r in segs:
            h_served[src] += y - x
            st = mm[s_lo + (x - d_lo): s_lo + (y - d_lo)]
            if src in ("a1", "cv"):
                a, b = r["range"]
                if (src, a) not in buf_cache:
                    base = C.BYTES if src == "a1" else P.EXTERNAL / "bytes"
                    raw = (base / "swift" / C.SWIFT_FILE / f"r_{a}_{b - a + 1}.bin").read_bytes()
                    if hashlib.sha256(raw).hexdigest() != r["sha256"]:
                        sha_bad.append([src, a, b])
                    buf_cache.clear()
                    buf_cache[(src, a)] = raw
                sw = buf_cache[(src, a)][x - a: y - a]
                if sw != st:
                    mism += 1
                    mism_bytes += sum(1 for u, v in zip(sw, st) if u != v)
                h_sw.update(sw)
            elif src == "xet":
                h_sw.update(st)
            else:
                h_sw = None
                break
        row = {"part": i, "name": prow["name"], "bytes": L["bytes"], "segments": len(segs),
               "bytes_by_source": h_served, "cache_sha256_mismatches": sha_bad,
               "mismatching_segments": mism, "differing_bytes": mism_bytes,
               "unresolved_bytes": h_served["missing"],
               "swift_payload_sha256": h_sw.hexdigest() if h_sw is not None else None,
               "swift_payload_sha256_basis": ("served bytes only" if h_served["xet"] == 0 else
                                              f"served bytes + {h_served['xet']} Xet-proven bytes taken from stock under the proof"),
               "stock_payload_sha256": pf["stock_tensor_payload_sha256"][prow["name"]]}
        row["payload_sha256_equal"] = row["swift_payload_sha256"] == row["stock_payload_sha256"]
        if mism:
            sw_full = bytearray()
            for x, y, src, r in segs:
                if src == "xet":
                    sw_full += mm[s_lo + (x - d_lo): s_lo + (y - d_lo)]
                else:
                    a, b = r["range"]
                    base = C.BYTES if src == "a1" else P.EXTERNAL / "bytes"
                    sw_full += (base / "swift" / C.SWIFT_FILE / f"r_{a}_{b - a + 1}.bin").read_bytes()[x - a: y - a]
            row["difference"] = _diff_report(i, bytes(sw_full), bytes(mm[s_lo: s_lo + L["bytes"]]))
        rows.append(row)
    return {"parts": rows, "unit": "byte equality; BF16 element bit pattern on any difference",
            "parts_with_difference": [r["part"] for r in rows if r["differing_bytes"]],
            "parts_with_unresolved_bytes": [r["part"] for r in rows if r["unresolved_bytes"]],
            "compared_bytes_total": sum(r["bytes_by_source"]["a1"] + r["bytes_by_source"]["cv"] for r in rows),
            "a1_compared_bytes": sum(r["bytes_by_source"]["a1"] for r in rows),
            "cv_compared_bytes": sum(r["bytes_by_source"]["cv"] for r in rows),
            "xet_proven_bytes": sum(r["bytes_by_source"]["xet"] for r in rows)}


# ---------------------------------------------------------------- context: nine Engram tensors, heads, config
def context() -> dict:
    pf = C.read("a1_preflight.json")
    lay = {r["name"]: r for r in pf["V6_layout"]}
    led = [r for r in cv_ledger() if r["key"] == "swift" and r["kind"] == "payload"]
    rows, vals = [], {}
    for name in C.CONTEXT:
        L = lay[name]
        win = sorted((r for r in led if r.get("label") == name), key=lambda r: r["range"][0])
        raw = b""
        for r in win:
            b_ = cv_cached("swift", r["path"], *r["range"]).read_bytes()
            assert hashlib.sha256(b_).hexdigest() == r["sha256"] and r["path"] == L["swift_file"]
            raw += b_
        assert win[0]["range"][0] == L["swift_start"] and win[-1]["range"][1] + 1 == L["swift_start"] + L["bytes"] and len(raw) == L["bytes"]
        st = P._mm(L["stock_file"])[L["stock_start"]: L["stock_start"] + L["bytes"]]
        rows.append({"name": name, "dtype": L["dtype"], "shape": L["shape"], "bytes": L["bytes"], "swift_file": L["swift_file"],
                     "byte_identical": raw == st, "swift_payload_sha256": hashlib.sha256(raw).hexdigest(),
                     "stock_payload_sha256": pf["stock_tensor_payload_sha256"][name],
                     "evidence": "Cartography V full read (cached windows, ledger SHA-256 re-verified) re-compared with local stock"})
        if L["dtype"] == "I64":
            vals[name.rsplit(".", 1)[1]] = {"swift": np.frombuffer(raw, np.int64).tolist(), "stock": np.frombuffer(st, np.int64).tolist()}
    off, voc = vals["ngram_heads_offsets"]["stock"], vals["ngram_heads_vocab_sizes"]["stock"]
    heads = []
    for h, (o, v) in enumerate(zip(off, voc)):
        heads.append({"head": h, "ngram_order": 2 + h // 8, "row_offset": o, "vocab_size": v, "rows": [o, o + v],
                      "parts": [o // C.PART_ROWS, (o + v - 1) // C.PART_ROWS]})
    hash_rows = off[-1] + voc[-1]
    tiled = all(off[h + 1] == off[h] + voc[h] for h in range(len(off) - 1)) and off[0] == 0
    cfg = json.loads((P.STOCK_LOCAL / "config.json").read_text())["text_config"]
    keys = ["ngram_size", "heads_per_ngram", "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "split_ngram_parts",
            "ple_embed_dim", "ple_conv_kernel_size", "ple_layer_ids"]
    return {"tensors": rows, "addressing": vals,
            "head_organisation": {"heads": heads, "n_heads": len(off), "tiled_contiguously_from_row_0": tiled,
                                  "hash_rows": hash_rows, "table_rows": C.N_PARTS * C.PART_ROWS,
                                  "padding_rows": C.N_PARTS * C.PART_ROWS - hash_rows,
                                  "heads_with_rows_in_parts_120_127": [x["head"] for x in heads if x["parts"][1] >= 120],
                                  "n_heads_check": len(off) == (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"],
                                  "ngram_order_source": "Cartography II engram_census/scripts/census_common.py: "
                                                        "row[h] = mixed_{2 + h//8} % size[h] + offset[h] (heads 0-7 bigram, 8-15 trigram)"},
            "config": {"fields": {k: cfg[k] for k in keys}, "whole_file_identical": pf["config"]["byte_identical"],
                       "swift_sha256": pf["config"]["swift_sha256"]},
            "all_identical": all(r["byte_identical"] for r in rows) and all(v["swift"] == v["stock"] for v in vals.values())
                             and pf["config"]["byte_identical"]}


STEPS = {"preflight": ("a1_preflight.json", preflight), "residual": ("a1_residual_plan.json", residual),
         "wholefile": ("a1_whole_file_test.json", wholefile), "acquire": ("a1_acquisition.json", acquire),
         "compare": ("a1_exhaustive_comparison.json", compare), "context": ("a1_engram_context.json", context)}

if __name__ == "__main__":
    assert C.addendum_freeze()["frozen_prefix_ok"], "PROTOCOL_ADDENDUM.md frozen prefix changed"
    todo = list(STEPS) if sys.argv[1:] == ["all"] else sys.argv[1:]
    for s in todo:
        name, fn = STEPS[s]
        C.write_json(name, fn(), __file__)
