"""§9 Cross-task address overlap (bigram and trigram heads separately; all and content-only).

For each pair of task categories (groups.task_categories):
  jaccard            |A∩B| / |A∪B| over distinct physical rows
  weighted_jaccard   Σ min(pA,pB) / Σ max(pA,pB) over lookup-frequency distributions
  containment[A→B]   |A∩B| / |B|      (share of B's distinct rows also seen in A)
  coverage[A→B]      share of B's lookup events landing on rows seen in A
Full-population values depend on corpus size, so the headline Jaccard is also computed
under matched subsampling: independent origins are drawn (seeded) until a fixed position
budget is reached, and the pairwise Jaccard is averaged over 24 draws with percentile bands.
Because the 8 heads of one n-gram order share one hash mix, rows within an order are
compared pooled over its 8 heads (per-head values are reported for heads 0 and 8).

Output: results/overlap.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import groups as G  # noqa: E402

ORDERS = {"bigram": list(range(8)), "trigram": list(range(8, 16))}
BUDGETS = (1000, 10000)
N_DRAWS = 24
SEED = 20261211


def cat_data(name, store, mask, content_only):
    st = ST.store(store)
    if content_only:
        mask = mask & ST.content_mask(store)
    pos = np.flatnonzero(mask)
    rows = np.asarray(st["rows"][pos])
    oc = origin_codes(store)[st["seq"][pos]]
    order = np.argsort(oc, kind="stable")          # positions grouped by origin, once
    uo, start, counts = np.unique(oc[order], return_index=True, return_counts=True)
    return {"name": name, "pos": pos, "rows": rows, "order": order, "uo": uo, "start": start, "counts": counts}


_OC = {}


def origin_codes(store):
    if store not in _OC:
        st = ST.store(store)
        _, codes = np.unique(np.array([r["origin_id"] for r in st["recs"]]), return_inverse=True)
        _OC[store] = codes.astype(np.int64)
    return _OC[store]


_DIST = {}


def dist(c, heads):
    """(sorted distinct rows, lookup-share per row) for a category over the given heads (cached)."""
    key = (c["name"], c.get("tag"), tuple(heads))
    if key not in _DIST:
        u, n = np.unique(c["rows"][:, heads].ravel(), return_counts=True)
        _DIST[key] = (u, n / n.sum())
    return _DIST[key]


def pair_metrics(a, b, heads):
    ua, pa = dist(a, heads)
    ub, pb = dist(b, heads)
    inter = np.intersect1d(ua, ub, assume_unique=True)
    ia = np.isin(ua, inter, assume_unique=True)
    ib = np.isin(ub, inter, assume_unique=True)
    # weighted Jaccard: sum min / sum max over the union (non-shared rows contribute only to max)
    mn = np.minimum(pa[ia], pb[ib]).sum()
    mx = np.maximum(pa[ia], pb[ib]).sum() + pa[~ia].sum() + pb[~ib].sum()
    union = ua.size + ub.size - inter.size
    return {"jaccard": inter.size / union, "weighted_jaccard": float(mn / mx),
            "containment_a_in_b": inter.size / ub.size, "containment_b_in_a": inter.size / ua.size,
            "coverage_of_b_events_by_a_rows": float(pb[ib].sum()), "coverage_of_a_events_by_b_rows": float(pa[ia].sum()),
            "distinct_a": int(ua.size), "distinct_b": int(ub.size), "shared": int(inter.size)}


def _take(c, origins, budget):
    cum = np.cumsum(c["counts"][origins])
    if cum.size == 0 or cum[-1] < budget:
        return None, origins.size
    k = int(np.searchsorted(cum, budget)) + 1
    idx = np.concatenate([c["order"][c["start"][i]:c["start"][i] + c["counts"][i]] for i in origins[:k]])[:budget]
    return c["rows"][idx], k


def subsample(c, budget, rng):
    """Positions of whole independent origins in random order until `budget` positions (trimmed).
    The returned order is the draw order, so a prefix of a larger draw is a valid smaller draw.
    If the category is smaller than `budget`, all of it is returned (callers check the length)."""
    perm = rng.permutation(c["uo"].size)
    rows, _ = _take(c, perm, min(budget, int(c["counts"].sum())))
    return rows


def split_half(c, budget, rng):
    """Two samples of `budget` positions from DISJOINT origin sets of the same category (self baseline)."""
    perm = rng.permutation(c["uo"].size)
    a, k = _take(c, perm, budget)
    if a is None:
        return None, None
    b, _ = _take(c, perm[k:], budget)
    return a, b


def matched(cats, budgets, orders):
    """Nested draws: one origin-order draw per category and repeat at the largest budget; each smaller
    budget uses the prefix of the same draw. Returns {budget: {order: {a: {b: summary}}}}."""
    rng = np.random.default_rng(SEED)
    names = list(cats)
    big = max(budgets)
    acc = {b: {o: {a: {x: [] for x in names} for a in names} for o in orders} for b in budgets}
    for _ in range(N_DRAWS):
        draws = {n: subsample(cats[n], big, rng) for n in names}
        for b in budgets:
            for o, heads in orders.items():
                sets = {n: (None if draws[n] is None or draws[n].shape[0] < b
                            else np.unique(draws[n][:b, heads].ravel())) for n in names}
                for n in names:                     # diagonal: disjoint-origin split half of the same category
                    sa, sb = split_half(cats[n], b, rng)
                    if sa is not None and sb is not None:
                        ua, ub = np.unique(sa[:, heads].ravel()), np.unique(sb[:, heads].ravel())
                        i_ = np.intersect1d(ua, ub, assume_unique=True).size
                        acc[b][o][n][n].append(i_ / (ua.size + ub.size - i_))
                for i, a in enumerate(names):
                    for x in names[i + 1:]:
                        if sets[a] is None or sets[x] is None:
                            continue
                        i_ = np.intersect1d(sets[a], sets[x], assume_unique=True).size
                        j = i_ / (sets[a].size + sets[x].size - i_)
                        acc[b][o][a][x].append(j)
                        acc[b][o][x][a].append(j)
    out = {}
    for b in budgets:
        out[str(b)] = {}
        for o in orders:
            out[str(b)][o] = {}
            for a in names:
                out[str(b)][o][a] = {}
                for x in names:
                    v = np.array(acc[b][o][a][x])
                    out[str(b)][o][a][x] = None if v.size == 0 else {
                        "mean": float(v.mean()), "p2.5": float(np.percentile(v, 2.5)),
                        "p97.5": float(np.percentile(v, 97.5)), "draws": int(v.size)}
    return out


def main() -> None:
    tc = G.task_categories()
    report = {"categories": {}, "full": {}, "matched": {}, "per_head_full": {}}
    for content_only in (False, True):
        tag = "content_only" if content_only else "all_tokens"
        cats = {n: cat_data(n, s, m, content_only) for n, (s, m) in tc.items()}
        for c in cats.values():
            c["tag"] = tag
        report["categories"][tag] = {n: {"store": tc[n][0], "positions": int(c["pos"].size),
                                         "origins": int(c["uo"].size)} for n, c in cats.items()}
        names = list(cats)
        report["full"][tag] = {}
        for oname, heads in ORDERS.items():
            M = {}
            for a in names:
                M[a] = {}
                for b in names:
                    M[a][b] = pair_metrics(cats[a], cats[b], heads) if cats[a]["pos"].size and cats[b]["pos"].size else None
            report["full"][tag][oname] = M
        report["per_head_full"][tag] = {}
        for h in (0, 8):
            report["per_head_full"][tag][str(h)] = {
                a: {b: (pair_metrics(cats[a], cats[b], [h])["jaccard"] if cats[a]["pos"].size and cats[b]["pos"].size else None)
                    for b in names} for a in names}
        report["matched"][tag] = matched(cats, BUDGETS, ORDERS)
        print(tag, "done", flush=True)
    report["method"] = {"budgets_positions": BUDGETS, "draws": N_DRAWS, "seed": SEED,
                        "unit": "distinct physical rows pooled over the heads of one n-gram order",
                        "subsampling": "independent origins in random order until the position budget is met; "
                                       "the 1,000-position sample is the prefix of the same draw as the 10,000-position sample; "
                                       "diagonal = Jaccard between two samples from disjoint origin sets of the same category "
                                       "(self baseline); null where the category has too few positions/origins"}
    CC.write_json(CC.RESULTS / "overlap.json", report, script=__file__)
    m = report["matched"]["content_only"]["1000"]["trigram"]
    names = list(m)
    print("matched content-only trigram Jaccard @1000 positions")
    print(" " * 26 + " ".join(f"{n[:7]:>7s}" for n in names))
    for a in names:
        print(f"{a[:25]:25s} " + " ".join(f"{(m[a][b]['mean'] if m[a][b] else float('nan')):7.3f}" for b in names))


if __name__ == "__main__":
    main()
