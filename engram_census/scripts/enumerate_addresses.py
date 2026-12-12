"""Exact Engram address enumeration for every corpus position, with verification.

Verification (results/address_verification.json):
  A. vectorised census addressing == the scalar port (scripts/engram.py) on every position of
     a deterministic sample of sequences from each store, plus EOS/cut edge cases;
  B. native fixtures: for every archived Phase IV / V / VI native state (*.llama snapshots,
     project-vivisection-snapshots), the Engram conv history holds the conv INPUT of the last
     9 positions, which is parallel to v = W_value e(rows) when the rows are right. The census
     rows must reproduce that parallelism (per-stream cosine) and the deliberately wrong
     addressings (predecessors shifted by one token) must not. Snapshots are deduplicated by
     exact token prefix. Each snapshot's token tape is also joined to the historical store
     by exact prefix identity.

Enumeration outputs (data/, git-ignored, rebuildable):
  <store>.rows.npy          int32 [N, 16] physical table rows (logical = row - head offset)
  <store>.ctx.npy           int32 [N, 3]  native context (token, prev1, prev2) after EOS cuts
  <store>.prefix_first.npy  bool  [N]     first occurrence of the exact token prefix in the store
  <store>.prefix_key.npy    uint64 [N, 3] exact-prefix key
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402

sys.path.insert(0, str(CC.CARTO / "scripts"))
import native_state as N  # noqa: E402

STORES = ["assays", "historical", "reference"]


def enumerate_store(name: str) -> dict:
    arr, recs, info = CC.load_store(name)
    toks = arr["tokens"].astype(np.int64)
    starts = CC.starts_from_offsets(arr["offsets"], toks.size)
    ctx = CC.contexts_np(toks, starts)
    rows = CC.rows_np(ctx)
    keys = CC.prefix_keys(toks, starts)
    first = CC.unique_rows_first(keys)
    np.save(CC.DATA / f"{name}.rows.npy", rows.astype(np.int32))
    np.save(CC.DATA / f"{name}.ctx.npy", ctx.astype(np.int32))
    np.save(CC.DATA / f"{name}.prefix_first.npy", first)
    np.save(CC.DATA / f"{name}.prefix_key.npy", keys)
    lo = rows - CC.OFFSETS[None, :]
    assert (lo >= 0).all() and (lo < CC.SIZES.astype(np.int64)[None, :]).all(), "row outside its head"
    return {"store": name, "positions": int(toks.size), "lookup_events": int(rows.size),
            "distinct_exact_prefixes": int(first.sum()), "rows_within_head_bounds": True,
            "eos_in_corpus": int((toks == CC.EOS).sum()),
            "positions_with_cut_context": int((ctx[:, 1] == CC.EOS).sum() + 0)}


def verify_scalar() -> dict:
    rng = np.random.default_rng(20261211)
    out = {}
    for name in STORES:
        arr, recs, _ = CC.load_store(name)
        pick = rng.choice(len(recs), size=min(150, len(recs)), replace=False)
        seqs = []
        for i in sorted(pick):
            o, n = recs[i]["offset"], recs[i]["n"]
            seqs.append(arr["tokens"][o:o + min(n, 800)].tolist())
        out[name] = CC.verify_addressing(seqs)
    edge = [[CC.EOS], [5, CC.EOS, 7, 8], [CC.EOS, CC.EOS, 3], [1], [1, 2], [248320 - 1, 0, 0, 248045]]
    out["edge_cases"] = CC.verify_addressing(edge)
    return out


def verify_native() -> dict:
    snaps = sorted((CC.C.SNAP / "phase4").glob("*.llama")) + sorted((CC.C.SNAP / "phase5").glob("*.llama")) + \
        sorted((CC.C.SNAP / "phase6" / "primed").glob("*.llama"))
    w = CC.E.weights()
    Wv = w["value"].astype(np.float64)
    gconv = w["norm_conv"].astype(np.float64)
    seen = set()
    cos_all, ctrl_all = [], []
    n_files = 0
    # historical-store prefix index for tape joins
    harr, hrec, _ = CC.load_store("historical")
    hkeys = np.load(CC.DATA / "historical.prefix_key.npy")
    kv = {tuple(k) for k in hkeys.tolist()}
    joined = 0
    for f in snaps:
        st = N.read_light(str(f))
        toks = [int(t) for t in st["tokens"]]
        hist = st["ple_history"]
        if hist is None or len(toks) < 10:
            continue
        n_files += 1
        t = np.asarray(toks, np.int64)
        s = np.zeros(t.size, bool)
        s[0] = True
        k_last = tuple(CC.prefix_keys(t, s)[-1].tolist())
        joined += k_last in kv
        cols = hist.shape[1]
        native = hist.T.reshape(cols, 4, 2048).astype(np.float64) / gconv
        rows = CC.rows_for_sequences(t, s)
        # control: predecessors shifted by one token (context of position p-1 used at p)
        rows_shift = np.vstack([rows[:1], rows[:-1]])
        for j, p in enumerate(range(len(toks) - cols, len(toks))):
            key = (tuple(toks[:p + 1]))
            h = hash(key)
            if h in seen:
                continue
            seen.add(h)
            for rr, sink in ((rows[p], cos_all), (rows_shift[p], ctrl_all)):
                e = CC.E.embed(rr[None, :])[0].astype(np.float64)
                v = e @ Wv.T
                u = native[j]
                c = (u @ v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v))
                sink.append(c)
    cos_all = np.array(cos_all)
    ctrl_all = np.array(ctrl_all)
    return {"snapshot_files": n_files, "distinct_prefix_positions": int(len(cos_all)),
            "census_rows_min_cos": float(cos_all.min()), "census_rows_median_1_minus_cos": float(np.median(1 - cos_all)),
            "per_stream_min_cos": cos_all.min(axis=0).tolist(),
            "shifted_control_median_cos": float(np.median(ctrl_all)), "shifted_control_max_cos": float(ctrl_all.max()),
            "snapshot_tapes_joined_to_historical_store_by_exact_prefix": int(joined),
            "note": "snapshots are Phase IV/V/VI prefixes; a join means the snapshot's full token tape is an exact "
                    "prefix of an archived historical sequence"}


def main() -> None:
    enum = {s: enumerate_store(s) for s in STORES}
    for s, v in enum.items():
        print(s, v)
    rep = {"scalar_vs_vectorised": verify_scalar(), "native_fixtures": verify_native(), "enumeration": enum,
           "addressing": {"multipliers": [int(x) for x in CC.MULT], "head_offsets": CC.OFFSETS.tolist(),
                          "head_sizes": [int(x) for x in CC.SIZES], "hash_rows": CC.HASH_ROWS,
                          "table_rows": 160003584, "padding_rows": 160003584 - CC.HASH_ROWS,
                          "eos_token": CC.EOS, "orders": {"bigram_heads": list(range(8)), "trigram_heads": list(range(8, 16))}}}
    ok = all(v["rows_equal"] for v in rep["scalar_vs_vectorised"].values()) and \
        rep["native_fixtures"]["census_rows_min_cos"] > 0.9999
    rep["all_ok"] = bool(ok)
    CC.write_json(CC.RESULTS / "address_verification.json", rep, script=__file__)
    print({k: v for k, v in rep["native_fixtures"].items() if k != "note"})
    print("scalar", rep["scalar_vs_vectorised"], "ALL OK" if ok else "FAILED")


if __name__ == "__main__":
    main()
