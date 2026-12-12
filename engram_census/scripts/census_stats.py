"""Population selection and distribution metrics shared by the census analyses.

A *group* is a set of corpus positions (one store). Each position carries 16 lookups
(heads 0-7 bigram, 8-15 trigram). Weighting schemes:
  event   every lookup event counts 1 (token-weighted);
  prefix  only the first occurrence of each exact token prefix within the group counts;
  origin  each independent origin (assay minimal pair; Vivisection base/question; reference
          document) has total weight 1, spread uniformly over its prefix-deduplicated positions.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402

TABLE_ROWS = 160003584
HEAD_SIZES = CC.SIZES.astype(np.int64)


@lru_cache(maxsize=None)
def store(name: str):
    arr, recs, info = CC.load_store(name)
    rows = np.load(CC.DATA / f"{name}.rows.npy", mmap_mode="r")
    ctx = np.load(CC.DATA / f"{name}.ctx.npy", mmap_mode="r")
    keys = np.load(CC.DATA / f"{name}.prefix_key.npy", mmap_mode="r")
    seq = np.repeat(np.arange(len(recs)), np.diff(arr["offsets"]))
    return {"arr": arr, "recs": recs, "info": info, "rows": rows, "ctx": ctx, "keys": keys, "seq": seq}


def seq_mask(name: str, pred) -> np.ndarray:
    st = store(name)
    sel = np.array([bool(pred(r)) for r in st["recs"]])
    return sel[st["seq"]]


def content_mask(name: str) -> np.ndarray:
    return ~np.isin(store(name)["arr"]["region"], CC.SCAFFOLD_CODES)


def first_within(name: str, pos: np.ndarray) -> np.ndarray:
    """Bool over ``pos``: first occurrence of each exact prefix among these positions."""
    k = np.ascontiguousarray(store(name)["keys"][pos])
    return CC.unique_rows_first(k)


def origin_weights(name: str, pos: np.ndarray) -> np.ndarray:
    """Per-position weight: 1/|dedup positions of its origin| on first occurrences, else 0."""
    st = store(name)
    f = first_within(name, pos)
    origins = np.array([r["origin_id"] for r in st["recs"]])
    o = origins[st["seq"][pos]]
    _, inv = np.unique(o, return_inverse=True)
    n_o = np.bincount(inv, weights=f.astype(np.float64))
    w = np.where(f, 1.0 / n_o[inv], 0.0)
    return w


def weights(name: str, pos: np.ndarray, scheme: str) -> np.ndarray:
    if scheme == "event":
        return np.ones(pos.size)
    if scheme == "prefix":
        return first_within(name, pos).astype(np.float64)
    if scheme == "origin":
        return origin_weights(name, pos)
    raise ValueError(scheme)


def head_counts(rows_h: np.ndarray, w: np.ndarray | None = None):
    """Distinct rows and their (weighted) lookup counts for one head."""
    if w is None:
        u, c = np.unique(rows_h, return_counts=True)
        return u, c.astype(np.float64)
    keep = w > 0
    u, inv = np.unique(rows_h[keep], return_inverse=True)
    return u, np.bincount(inv, weights=w[keep])


def dist_metrics(c: np.ndarray) -> dict:
    """Concentration metrics of one count vector over distinct observed rows."""
    c = np.sort(np.asarray(c, np.float64))[::-1]
    tot = c.sum()
    if tot <= 0:
        return {"distinct": 0}
    p = c / tot
    H = float(-(p * np.log(p)).sum())
    cum = np.cumsum(c) / tot
    n = c.size
    top = {}
    for f in (0.01, 0.05, 0.10, 0.25, 0.50):
        k = max(1, int(np.ceil(f * n)))
        top[f"{int(f * 100)}%"] = float(cum[k - 1])
    need = {}
    for q in (0.5, 0.9, 0.95, 0.99):
        k = int(np.searchsorted(cum, q - 1e-12) + 1)
        need[f"{int(q * 100)}%"] = {"rows": k, "fraction_of_distinct": k / n}
    qs = np.quantile(c, [0.5, 0.9, 0.99, 1.0])
    return {"distinct": int(n), "total_weight": float(tot), "entropy_nats": H, "entropy_bits": H / np.log(2),
            "effective_rows_exp_entropy": float(np.exp(H)), "effective_rows_inverse_simpson": float(1 / (p ** 2).sum()),
            "mean_weight_per_row": float(tot / n), "singleton_fraction_of_rows": float((c <= 1).mean()),
            "weight_share_on_rows_seen_once": float(c[c <= 1].sum() / tot),
            "count_quantiles": {"p50": float(qs[0]), "p90": float(qs[1]), "p99": float(qs[2]), "max": float(qs[3])},
            "top_share_of_lookups": top, "rows_needed_for_lookup_share": need}


def reuse_histogram(c: np.ndarray) -> dict:
    edges = [1, 2, 3, 5, 9, 17, 33, 65, 129, 257, 1025, 4097, np.inf]
    h = {}
    for a, b in zip(edges[:-1], edges[1:]):
        m = (c >= a) & (c < b)
        lab = f"{a}" if b == a + 1 else f"{a}-{'inf' if b == np.inf else int(b - 1)}"
        h[lab] = {"rows": int(m.sum()), "lookups": float(c[m].sum())}
    return h


def group_summary(name: str, pos: np.ndarray, scheme: str = "event", heads=range(16)) -> dict:
    st = store(name)
    rows = np.asarray(st["rows"][pos])
    w = None if scheme == "event" else weights(name, pos, scheme)
    per_head = {}
    allc = []
    for h in heads:
        u, c = head_counts(rows[:, h], w)
        m = dist_metrics(c)
        m["fraction_of_head_table"] = len(u) / int(HEAD_SIZES[h])
        per_head[h] = m
        allc.append(c)
    big = np.concatenate([allc[h] for h in range(8)]) if len(allc) == 16 else None
    tri = np.concatenate([allc[h] for h in range(8, 16)]) if len(allc) == 16 else None
    pooled = np.concatenate(allc)
    ctx = np.asarray(st["ctx"][pos])
    if w is not None:
        keep = w > 0
        ctx_k = ctx[keep]
    else:
        ctx_k = ctx
    n_bi = np.unique(ctx_k[:, :2].astype(np.int64) @ np.array([1, 1 << 20], np.int64)).size
    n_tri = np.unique(np.ascontiguousarray(ctx_k).view(np.dtype((np.void, 12)))).size
    out = {"positions": int(pos.size), "positions_weighted": int((w > 0).sum()) if w is not None else int(pos.size),
           "lookup_events": int(pos.size * 16), "distinct_rows": int(pooled.size),
           "distinct_rows_bigram": int(big.size), "distinct_rows_trigram": int(tri.size),
           "fraction_of_full_table": pooled.size / TABLE_ROWS,
           "distinct_bigram_contexts": int(n_bi), "distinct_trigram_contexts": int(n_tri),
           "pooled": dist_metrics(pooled), "bigram": dist_metrics(big), "trigram": dist_metrics(tri),
           "reuse_histogram_pooled": reuse_histogram(pooled) if scheme == "event" else None,
           "per_head": per_head}
    return out


def collisions(name: str, pos: np.ndarray) -> dict:
    """Hash collisions observed inside a group: one physical row reached by >1 distinct context."""
    st = store(name)
    rows = np.asarray(st["rows"][pos])
    ctx = np.asarray(st["ctx"][pos]).astype(np.int64)
    bi = ctx[:, 0] * 248320 + ctx[:, 1]
    tri_v = np.ascontiguousarray(ctx).view(np.dtype((np.void, 24))).ravel()
    _, tri = np.unique(tri_v, return_inverse=True)
    out = {}
    for h in range(16):
        cid = bi if h < 8 else tri
        pair = np.unique(np.stack([rows[:, h].astype(np.int64), cid], 1), axis=0)
        r_u, n_ctx = np.unique(pair[:, 0], return_counts=True)
        coll_rows = r_u[n_ctx > 1]
        ev = np.isin(rows[:, h], coll_rows)
        out[h] = {"distinct_rows": int(r_u.size), "distinct_contexts": int(pair.shape[0]),
                  "rows_with_multiple_contexts": int(coll_rows.size),
                  "lookup_share_at_collided_rows": float(ev.mean()),
                  "max_contexts_per_row": int(n_ctx.max())}
    return out


def dump(path: Path, obj: dict, script: str) -> None:
    CC.write_json(path, obj, script=script)


def jdump(o) -> str:
    return json.dumps(o, default=CC._default)
