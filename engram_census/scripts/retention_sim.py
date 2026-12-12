"""§16 Simulated frequency-pruning retention (static coverage only; no behaviour is implied).

Split: every independent origin (assays pair_id; historical base item; reference document) goes to
the ranking half ("dev") or the evaluation half ("eval") by sha256(origin_id) parity. Renderings
and partners of one origin never straddle the split.

Rankings (rows ranked on dev lookups only; ties broken by a seeded row hash):
  global          corpus-balanced frequency pooled over all 16 heads (sum over corpora of count/N)
  per_head        same frequency, budget split by head in proportion to head size
  order_balanced  half of the budget to bigram heads, half to trigram heads, pooled within an order
  random_s<k>     uniform seeded row hash (seeds 0..4), workload-independent
  task_specific   per_head ranked on the dev half of the target population only
  cross_task      per_head ranked on dev lookups of every other population (target excluded)
  ple25           the published PLE25 bitmap (25% per head of the full table only; not a ranking)

Budget bases:
  full_table        budget = fraction x hash rows (per head: fraction x head size). If the ranked
                    dev support is smaller than the budget, every ranked row is kept and the
                    remainder is filled with unseen rows uniformly at random (seeded row hash),
                    i.e. an unseen eval row is kept with probability remainder / unseen rows.
  observed_support  budget = fraction x distinct POOLED dev rows of each head (the same absolute
                    per-head row budget for every ranking, so rankings with a smaller support are
                    not handicapped); a ranking whose support is below the budget keeps all of it;
                    unseen rows are never kept.

Metrics on the eval half of each target: event coverage (lookups on kept rows), origin-balanced
event coverage, distinct-row coverage, and all-16-retained share on a seeded sample of positions.

Output: results/retention_sim.json
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import groups as G  # noqa: E402

BUDGETS = (0.01, 0.05, 0.10, 0.25, 0.50)
SEEDS = range(5)
POS_SAMPLE = 100_000
SIZES = np.asarray(CC.SIZES, np.int64)
OFFSETS = np.asarray(CC.OFFSETS, np.int64)
HASH_ROWS = int(CC.HASH_ROWS)
STORES = ("assays", "historical", "reference")


def u01(rows, seed):
    """splitmix64 row hash -> [0,1)."""
    with np.errstate(over="ignore"):
        x = (np.asarray(rows, np.uint64) + np.uint64(0x9E3779B97F4A7C15) * np.uint64(seed + 1))
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) / float(1 << 53)


def head_of(rows):
    return np.searchsorted(OFFSETS, rows, side="right") - 1


def split_of(store):
    st = ST.store(store)
    ev = np.array([int(hashlib.sha256(r["origin_id"].encode()).hexdigest(), 16) & 1 for r in st["recs"]], bool)
    return ev[st["seq"]]


def targets():
    """name -> (store, mask) over all positions (split applied later)."""
    t = {}
    dg = G.distribution_groups()
    for k in ("assays:all", "assays:list_state", "assays:variable_tracing", "assays:kv_lookup", "assays:induction",
              "assays:bracket_closure", "historical:all", "historical:viv_p7o_collections", "historical:viv_p8_membership",
              "historical:viv_p3_math", "reference:all", "reference:ref_prose", "reference:ref_python", "reference:ref_javascript"):
        t[k] = (dg[k][0], dg[k][1])
    for s in ("assays", "historical"):
        t[f"{s}:content_only"] = (s, ST.content_mask(s))
    return t


def counts(store, mask):
    rows = ST.store(store)["rows"]
    pos = np.flatnonzero(mask)
    u, c = np.unique(np.asarray(rows[pos]).ravel(), return_counts=True)
    return u, c, int(pos.size)


def balanced_freq(parts):
    """parts: list of (rows u, counts c, n_positions) -> union rows, corpus-balanced frequency."""
    allu = np.unique(np.concatenate([p[0] for p in parts]))
    f = np.zeros(allu.size)
    for u, c, n in parts:
        if n:
            f[np.searchsorted(allu, u)] += c / (16.0 * n)
    return allu, f


class Ranked:
    """A kept-row rule: explicit kept set (sorted) + per-head fill probability for unseen rows."""

    def __init__(self, kept, seen, fill, seed=0):
        self.kept = np.sort(kept)
        self.seen = seen  # sorted
        self.fill = fill  # per head (16,)
        self.seed = seed

    def keep(self, rows):
        rows = np.asarray(rows)
        i = np.searchsorted(self.kept, rows)
        i[i >= self.kept.size] = 0
        k = self.kept.size > 0
        out = (self.kept[i] == rows) if k else np.zeros(rows.shape, bool)
        if np.any(self.fill > 0):
            j = np.searchsorted(self.seen, rows)
            j[j >= self.seen.size] = 0
            unseen = self.seen[j] != rows if self.seen.size else np.ones(rows.shape, bool)
            p = self.fill[head_of(rows)]
            out |= unseen & (u01(rows, 1000 + self.seed) < p)
        return out


def rank_order(u, f, seed=0):
    return np.lexsort((u01(u, seed), -f))  # descending frequency, hash tiebreak


POOLED_HEAD_SUPPORT = None  # per-head distinct pooled dev rows (set in main)


def make_rule(kind, u, f, frac, basis, seed=0):
    h = head_of(u)
    if kind == "random":
        if basis == "full_table":
            return ("hash", frac, seed)
        keep = u[u01(u, seed) < frac]
        return Ranked(keep, u, np.zeros(16), seed)
    if kind == "global":
        order = rank_order(u, f, seed)
        B = int(round(frac * (HASH_ROWS if basis == "full_table" else POOLED_HEAD_SUPPORT.sum())))
        keep = u[order[:B]]
        fill = np.zeros(16)
        if basis == "full_table" and B > u.size:
            fill[:] = (B - u.size) / (HASH_ROWS - u.size)
        return Ranked(keep, u, fill, seed)
    if kind in ("per_head", "order_balanced"):
        keep, fill = [], np.zeros(16)
        groups = [[g] for g in range(16)] if kind == "per_head" else [list(range(8)), list(range(8, 16))]
        for grp in groups:
            m = np.isin(h, grp)
            uu, ff = u[m], f[m]
            size = int(SIZES[grp].sum())
            B = int(round(frac * (size if basis == "full_table" else POOLED_HEAD_SUPPORT[grp].sum())))
            order = rank_order(uu, ff, seed)
            keep.append(uu[order[:B]])
            if basis == "full_table" and B > uu.size:
                fill[grp] = (B - uu.size) / (size - uu.size)
        return Ranked(np.concatenate(keep), u, fill, seed)
    raise ValueError(kind)


def apply(rule, rows):
    if isinstance(rule, tuple) and rule[0] == "hash":
        return u01(rows, rule[2]) < rule[1]
    if isinstance(rule, np.ndarray):  # ple25 bit vector
        return rule[rows].astype(bool)
    return rule.keep(rows)


def eval_target(store, pos, rng):
    """unique eval rows + event counts + origin weights + position sample."""
    st = ST.store(store)
    rows = np.asarray(st["rows"][pos])
    u, inv, c = np.unique(rows.ravel(), return_inverse=True, return_counts=True)
    _, oc = np.unique(np.array([r["origin_id"] for r in st["recs"]]), return_inverse=True)
    o = oc[st["seq"][pos]]
    per_origin = np.bincount(o)
    w_pos = 1.0 / (per_origin[o] * 16.0)
    w = np.bincount(inv, weights=np.repeat(w_pos, 16), minlength=u.size)
    samp = rows[rng.choice(rows.shape[0], size=min(POS_SAMPLE, rows.shape[0]), replace=False)]
    return {"u": u, "c": c, "w": w, "sample": samp, "positions": int(pos.size), "origins": int(np.unique(o).size)}


def metrics(rule, ev):
    k = apply(rule, ev["u"])
    ks = apply(rule, ev["sample"])
    return {"event": float((ev["c"] * k).sum() / ev["c"].sum()),
            "origin_balanced": float((ev["w"] * k).sum() / ev["w"].sum()),
            "distinct": float(k.mean()),
            "all16": float(ks.all(1).mean())}


def main() -> None:
    rng = np.random.default_rng(20261211)
    splits = {s: split_of(s) for s in STORES}
    T = targets()
    # dev counts per target population (for task-specific) and per store (pooled)
    dev_store = {s: counts(s, ~splits[s]) for s in STORES}
    pooled_u, pooled_f = balanced_freq(list(dev_store.values()))
    global POOLED_HEAD_SUPPORT
    POOLED_HEAD_SUPPORT = np.bincount(head_of(pooled_u), minlength=16).astype(np.int64)
    bits = np.unpackbits(np.frombuffer((CC.EXTERNAL / "ple25" / "donor-tool-prompts-25.bits").read_bytes(), np.uint8),
                         bitorder="little")
    out = {"split": {s: {"eval_positions": int(splits[s].sum()), "dev_positions": int((~splits[s]).sum())} for s in STORES},
           "pooled_dev_support_rows": int(pooled_u.size),
           "pooled_dev_support_rows_per_head": POOLED_HEAD_SUPPORT.tolist(),
           "dev_support_rows": {s: int(dev_store[s][0].size) for s in STORES},
           "budgets": BUDGETS, "seeds": list(SEEDS), "targets": {}}
    # shared rules (pooled ranking)
    shared = {}
    for basis in ("full_table", "observed_support"):
        for frac in BUDGETS:
            for kind in ("global", "per_head", "order_balanced"):
                shared[(kind, basis, frac)] = make_rule(kind, pooled_u, pooled_f, frac, basis)
            for s in SEEDS:
                shared[(f"random_s{s}", basis, frac)] = make_rule("random", pooled_u, pooled_f, frac, basis, seed=s)
    for name, (store, mask) in T.items():
        evm = mask & splits[store]
        devm = mask & ~splits[store]
        ev = eval_target(store, np.flatnonzero(evm), rng)
        tu, tc, tn = counts(store, devm)
        tf = tc / (16.0 * max(tn, 1))
        # cross-task: every other population's dev lookups (same store minus target, other stores whole)
        parts = [counts(store, ~splits[store] & ~mask)] + [dev_store[s] for s in STORES if s != store]
        cu, cf = balanced_freq(parts)
        res = {"eval_positions": ev["positions"], "eval_origins": ev["origins"], "eval_distinct_rows": int(ev["u"].size),
               "dev_positions": tn, "dev_distinct_rows": int(tu.size),
               "eval_rows_seen_in_target_dev": float(np.isin(ev["u"], tu).mean()),
               "eval_events_on_rows_seen_in_target_dev": float((ev["c"] * np.isin(ev["u"], tu)).sum() / ev["c"].sum()),
               "eval_events_on_rows_seen_in_pooled_dev": float((ev["c"] * np.isin(ev["u"], pooled_u)).sum() / ev["c"].sum()),
               "curves": {}}
        for basis in ("full_table", "observed_support"):
            for frac in BUDGETS:
                key = f"{basis}|{frac}"
                r = {}
                for kind in ("global", "per_head", "order_balanced"):
                    r[kind] = metrics(shared[(kind, basis, frac)], ev)
                rs = [metrics(shared[(f"random_s{s}", basis, frac)], ev) for s in SEEDS]
                r["random"] = {m: {"mean": float(np.mean([x[m] for x in rs])), "min": float(np.min([x[m] for x in rs])),
                                   "max": float(np.max([x[m] for x in rs]))} for m in rs[0]}
                r["task_specific"] = metrics(make_rule("per_head", tu, tf, frac, basis), ev)
                r["cross_task"] = metrics(make_rule("per_head", cu, cf, frac, basis), ev)
                if basis == "full_table" and frac == 0.25:
                    r["ple25"] = metrics(bits, ev)
                res["curves"][key] = r
        out["targets"][name] = res
        c = res["curves"]["full_table|0.25"]
        o = res["curves"]["observed_support|0.25"]
        print(f"{name:34s} seen_dev={res['eval_events_on_rows_seen_in_target_dev']:.3f} | full25: ph={c['per_head']['event']:.3f} "
              f"task={c['task_specific']['event']:.3f} cross={c['cross_task']['event']:.3f} rnd={c['random']['event']['mean']:.3f} "
              f"ple25={c['ple25']['event']:.3f} all16 ph={c['per_head']['all16']:.3f} ple={c['ple25']['all16']:.3f} | "
              f"obs25: ph={o['per_head']['event']:.3f} task={o['task_specific']['event']:.3f} rnd={o['random']['event']['mean']:.3f}")
    out["definitions"] = __doc__
    CC.write_json(CC.RESULTS / "retention_sim.json", out, script=__file__)


if __name__ == "__main__":
    main()
