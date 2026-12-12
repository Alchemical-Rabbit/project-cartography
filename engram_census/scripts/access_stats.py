"""§6-§8: corpus-level access distributions, weighting schemes, scaffolding attribution, collisions.

Denominators are kept separate everywhere:
  fraction_of_full_table      distinct rows / 160,003,584 physical rows (per head: / head prime)
  *_of_distinct               fraction of the distinct rows observed in that population
  top_share_of_lookups        fraction of (weighted) lookup events
Outputs: results/access_distributions.json, results/scaffold_attribution.json,
         results/collisions.json, results/coverage_curves.json
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import groups as G  # noqa: E402

SCHEMES = ("event", "prefix", "origin")


def one_group(gid: str):
    store, mask, meta = G.distribution_groups()[gid]
    pos = np.flatnonzero(mask)
    out = {"group": gid, "store": store, "meta": meta}
    for sch in SCHEMES:
        out[sch] = ST.group_summary(store, pos, sch)
    cm = ST.content_mask(store)[pos]
    out["content_only_event"] = ST.group_summary(store, pos[cm], "event") if cm.any() else None
    out["content_only_origin"] = ST.group_summary(store, pos[cm], "origin") if cm.any() else None
    return out


def curves(gid: str, n_pts: int = 60) -> dict:
    store, mask, _ = G.distribution_groups()[gid]
    pos = np.flatnonzero(mask)
    rows = np.asarray(ST.store(store)["rows"][pos])
    out = {}
    for sch in ("event", "origin"):
        w = None if sch == "event" else ST.weights(store, pos, sch)
        res = {}
        for name, heads in (("bigram", range(8)), ("trigram", range(8, 16)), ("pooled", range(16))):
            cs = [ST.head_counts(rows[:, h], w)[1] for h in heads]
            c = np.sort(np.concatenate(cs))[::-1]
            cum = np.cumsum(c) / c.sum()
            n = c.size
            xs = np.unique(np.concatenate([np.geomspace(1, n, n_pts).astype(int), [n]]))
            res[name] = {"distinct": int(n), "rows": xs.tolist(), "fraction_of_distinct": (xs / n).tolist(),
                         "lookup_share": cum[xs - 1].tolist(), "fraction_of_full_table": (xs / ST.TABLE_ROWS).tolist()}
        out[sch] = res
    return out


def scaffold_attribution(store: str, pred_name: str, key: str | None, val: str | None) -> dict:
    """Region shares of lookups, distinct rows and cross-origin row reuse."""
    pred = (lambda r: True) if key is None else (lambda r: r.get(key) == val)
    st = ST.store(store)
    pos = np.flatnonzero(ST.seq_mask(store, pred))
    region = st["arr"]["region"][pos]
    rows = np.asarray(st["rows"][pos])
    origins = np.array([r["origin_id"] for r in st["recs"]])[st["seq"][pos]]
    _, oid = np.unique(origins, return_inverse=True)
    out = {"population": pred_name, "positions": int(pos.size), "regions": {}}
    flat_rows = rows.ravel()
    flat_reg = np.repeat(region, 16)
    flat_oid = np.repeat(oid, 16)
    # rows reached from >= 2 independent origins
    pair = np.unique(np.stack([flat_rows.astype(np.int64), flat_oid.astype(np.int64)], 1), axis=0)
    ru, n_orig = np.unique(pair[:, 0], return_counts=True)
    multi = ru[n_orig >= 2]
    is_multi = np.isin(flat_rows, multi)
    # rows reached only from scaffold regions
    scaf = np.isin(flat_reg, CC.SCAFFOLD_CODES)
    r_s = np.unique(flat_rows[scaf])
    r_c = np.unique(flat_rows[~scaf])
    only_scaf = np.setdiff1d(r_s, r_c, assume_unique=True)
    tot = flat_rows.size
    for code in np.unique(region):
        sel = flat_reg == code
        out["regions"][CC.REGIONS[code]] = {
            "scaffold": bool(code in CC.SCAFFOLD_CODES),
            "token_share": float((region == code).mean()),
            "lookup_share": float(sel.sum() / tot),
            "distinct_rows": int(np.unique(flat_rows[sel]).size),
            "share_of_cross_origin_reuse_lookups": float((sel & is_multi).sum() / max(1, is_multi.sum())),
            "fraction_of_region_lookups_on_cross_origin_rows": float((sel & is_multi).sum() / max(1, sel.sum())),
        }
    out["cross_origin_reused_rows"] = int(multi.size)
    out["lookups_on_cross_origin_rows"] = float(is_multi.mean())
    out["scaffold_lookup_share"] = float(scaf.mean())
    out["scaffold_share_of_cross_origin_reuse"] = float((scaf & is_multi).sum() / max(1, is_multi.sum()))
    out["distinct_rows_all"] = int(np.unique(flat_rows).size)
    out["distinct_rows_scaffold_only"] = int(only_scaf.size)
    out["distinct_rows_content"] = int(r_c.size)
    return out


def collision_summary(gid: str) -> dict:
    store, mask, _ = G.distribution_groups()[gid]
    pos = np.flatnonzero(mask)
    c = ST.collisions(store, pos)
    for h, d in c.items():
        D, m = d["distinct_contexts"], int(CC.SIZES[h])
        d["expected_collided_contexts_uniform_hash"] = float(D - m * (1 - np.exp(-D / m)))
        d["observed_collided_contexts"] = int(d["distinct_contexts"] - d["distinct_rows"])
    return {"group": gid, "per_head": c}


def main() -> None:
    stages = set(sys.argv[1:]) or {"dist", "curves", "scaffold", "collisions"}
    res = []
    if "dist" in stages:
        res = _dist()
    if "curves" in stages:
        _curves()
    if "scaffold" in stages:
        _scaffold()
    if "collisions" in stages:
        _collisions()
    for r in res:
        e = r["event"]
        print(f"{r['group']:42s} pos={e['positions']:>9d} distinct={e['distinct_rows']:>9d} "
              f"bi={e['distinct_rows_bigram']:>8d} tri={e['distinct_rows_trigram']:>8d} "
              f"top1%={e['pooled']['top_share_of_lookups']['1%']:.3f} "
              f"rows90%={e['pooled']['rows_needed_for_lookup_share']['90%']['fraction_of_distinct']:.3f}")


def _dist():
    gids = list(G.distribution_groups().keys())
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(one_group, gids))
    CC.write_json(CC.RESULTS / "access_distributions.json",
                  {"schemes": {"event": "every lookup event", "prefix": "first occurrence of each exact token prefix",
                               "origin": "each independent origin weighted 1 over its prefix-deduplicated positions"},
                   "groups": {r["group"]: r for r in res}}, script=__file__)
    return res


def _curves():
    curve_ids = ["assays:all", "historical:all", "reference:all"] + [f"assays:{f}" for f in G.FAMILIES] + \
        [f"historical:{p}" for p in ("viv_p7o_collections", "viv_p8_membership", "viv_p3_math")]
    with ProcessPoolExecutor(8) as ex:
        cv = dict(zip(curve_ids, ex.map(curves, curve_ids)))
    CC.write_json(CC.RESULTS / "coverage_curves.json", {"curves": cv}, script=__file__)


def _scaffold():
    preds = [("assays", f"assays|{ch}", "channel", ch) for ch in G.CHANNELS] + \
        [("assays", "assays|all", None, None), ("historical", "historical|all", None, None)] + \
        [("historical", f"historical|{p}", "population", p) for p in
         ("viv_p7o_collections", "viv_p8_membership", "viv_p4_math")]
    with ProcessPoolExecutor(8) as ex:
        sc = list(ex.map(scaffold_attribution, *zip(*preds)))
    CC.write_json(CC.RESULTS / "scaffold_attribution.json", {"populations": {s["population"]: s for s in sc}},
                  script=__file__)


def _collisions():
    cids = ["assays:all", "historical:all", "reference:all"] + [f"assays:{f}" for f in G.FAMILIES]
    with ProcessPoolExecutor(8) as ex:
        co = list(ex.map(collision_summary, cids))
    CC.write_json(CC.RESULTS / "collisions.json", {"groups": {c["group"]: c for c in co}}, script=__file__)


if __name__ == "__main__":
    main()
