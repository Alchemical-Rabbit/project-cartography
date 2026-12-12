"""§18 comparison groups for future native work and §19 protocol (proposal only; nothing is run).

Groups are physical row sets with matched controls (same head, same event-count decile). No row
carries a utility score; membership is defined only by addressing statistics and oracle labels.

  frequent_shared        rows addressed in >= 4 task categories (top by events)
  rare_task_specific     rows addressed once in the census, in exactly one category
  minimal_pair_changed   rows that differ between minimal-pair partners at the edit (list_state
                         binding, variable_tracing constant, kv_lookup value), a-side and b-side
  stable_across_forms    rows present in every rendering (4 Python + 3 JavaScript) of a list_state item
  matched_irrelevant     for each minimal_pair_changed row: a same-head, same-decile row addressed only
                         inside query-irrelevant statements
  collision_controls     rows reached by >= 2 native contexts, with same-head same-decile single-context rows

Output: results/future_experiments.json
"""
from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import groups as G  # noqa: E402
import minimal_pairs as MP  # noqa: E402

N = 256
SEED = 20261211
OFF = np.asarray(CC.OFFSETS, np.int64)


def head_of(r):
    return np.searchsorted(OFF, r, side="right") - 1


def census_counts():
    parts = [np.asarray(ST.store(s)["rows"]).ravel() for s in ("assays", "historical", "reference")]
    return np.unique(np.concatenate(parts), return_counts=True)


def match(rows, pool, U, Cn, rng):
    """same head, same log2-count bin, drawn without replacement from pool."""
    pc = Cn[np.searchsorted(U, pool)]
    key_pool = defaultdict(list)
    for r, c in zip(pool, pc):
        key_pool[(int(head_of(r)), int(np.log2(c)))].append(int(r))
    for v in key_pool.values():
        rng.shuffle(v)
    out = []
    for r in rows:
        c = Cn[np.searchsorted(U, r)]
        lst = key_pool.get((int(head_of(r)), int(np.log2(c))))
        out.append(lst.pop() if lst else None)
    return out


def rec(rows, U, Cn):
    return [{"row": int(r), "head": int(head_of(r)), "events": int(Cn[np.searchsorted(U, r)])} for r in rows]


def main() -> None:
    rng = np.random.default_rng(SEED)
    U, Cn = census_counts()
    cats = G.task_categories()
    per = {}
    for n, (s, m) in cats.items():
        per[n] = np.unique(np.asarray(ST.store(s)["rows"][np.flatnonzero(m)]).ravel())
    allu = np.unique(np.concatenate(list(per.values())))
    ncat = np.zeros(allu.size, np.int64)
    for u in per.values():
        ncat[np.searchsorted(allu, u)] += 1
    cnt = Cn[np.searchsorted(U, allu)]
    out = {"groups": {}, "definitions": __doc__}
    fs = allu[ncat >= 4]
    fs = fs[np.argsort(-Cn[np.searchsorted(U, fs)], kind="stable")[:N]]
    out["groups"]["frequent_shared"] = rec(fs, U, Cn)
    rare = {}
    for n, u in per.items():
        own = u[(Cn[np.searchsorted(U, u)] == 1) & (ncat[np.searchsorted(allu, u)] == 1)]
        if own.size:
            rare[n] = rec(np.sort(rng.choice(own, size=min(32, own.size), replace=False)), U, Cn)
    out["groups"]["rare_task_specific"] = rare
    # minimal-pair changed rows at the edit and irrelevant-statement pool
    st = ST.store("assays")
    by = defaultdict(dict)
    for r in st["recs"]:
        by[(r["pair_id"], r["language"], r["format"], r["channel"])][r["pair_role"]] = r
    changed = defaultdict(set)
    irrelevant = set()
    toks = st["arr"]["tokens"]
    rows = st["rows"]
    keys = list(by)
    rng.shuffle(keys)
    for k in keys[:6000]:
        v = by[k]
        if "a" not in v or "b" not in v:
            continue
        A, B = v["a"], v["b"]
        axis = A["axis"]
        tag = {("list_state", "binding"), ("variable_tracing", "constant"), ("kv_lookup", "value")}
        if (A["family"], axis) not in tag:
            continue
        ta = toks[A["offset"]:A["offset"] + A["n"]]
        tb = toks[B["offset"]:B["offset"] + B["n"]]
        p = MP.common_prefix(ta, tb)
        s = MP.common_suffix(ta, tb, p)
        ra = np.asarray(rows[A["offset"]:A["offset"] + A["n"]])
        rb = np.asarray(rows[B["offset"]:B["offset"] + B["n"]])
        sa = set(np.unique(ra).tolist())
        sb = set(np.unique(rb).tolist())
        changed[f"{A['family']}|{axis}|a_only"] |= sa - sb
        changed[f"{A['family']}|{axis}|b_only"] |= sb - sa
        if A["family"] == "list_state":
            reg = st["arr"]["region"][A["offset"]:A["offset"] + A["n"]]
            unit = st["arr"]["unit"][A["offset"]:A["offset"] + A["n"]]
            irr = [MP.dep_class(A, int(u_), int(g_)) == "query_irrelevant_stmt" for u_, g_ in zip(unit, reg)]
            irrelevant |= set(np.unique(ra[np.asarray(irr)]).tolist()) if any(irr) else set()
    allchg = set().union(*changed.values()) if changed else set()
    pool = np.array(sorted(irrelevant - allchg), np.int64)
    mp_groups = {}
    for k, v in changed.items():
        arr = np.array(sorted(v), np.int64)
        arr = np.sort(rng.choice(arr, size=min(64, arr.size), replace=False))
        ctrl = match(arr, pool, U, Cn, rng)
        mp_groups[k] = {"rows": rec(arr, U, Cn), "matched_irrelevant": [None if c is None else rec([c], U, Cn)[0] for c in ctrl],
                        "matched_fraction": float(np.mean([c is not None for c in ctrl]))}
    out["groups"]["minimal_pair_changed_with_matched_irrelevant"] = mp_groups
    # stable across forms (list_state: rows in all 7 renderings of the same item)
    by_item = defaultdict(list)
    for r in st["recs"]:
        if r["family"] == "list_state":
            by_item[r["item_id"]].append(r)
    stable = []
    for iid in sorted(by_item)[:400]:
        rs = by_item[iid]
        if len(rs) < 7:
            continue
        sets = [set(np.unique(np.asarray(rows[r["offset"]:r["offset"] + r["n"]])).tolist()) for r in rs]
        stable.append(set.intersection(*sets))
    st_rows = np.array(sorted(set().union(*stable)), np.int64) if stable else np.array([], np.int64)
    out["groups"]["stable_across_forms"] = {"items": len(stable), "mean_rows_per_item": float(np.mean([len(s) for s in stable])) if stable else 0,
                                            "rows": rec(st_rows[np.argsort(-Cn[np.searchsorted(U, st_rows)], kind="stable")[:N]], U, Cn)}
    # collision controls (historical/reference)
    coll, single = [], []
    for s in ("historical", "reference"):
        S_ = ST.store(s)
        rr = np.asarray(S_["rows"])
        ctx = np.asarray(S_["ctx"]).astype(np.int64)
        k3 = (ctx[:, 0] * 300000 + ctx[:, 1]) * 300000 + ctx[:, 2]
        for h in range(8, 16):
            pair = np.unique(np.stack([rr[:, h], k3], 1), axis=0)
            u, c = np.unique(pair[:, 0], return_counts=True)
            coll.append(u[c >= 2])
            single.append(u[c == 1])
    coll = np.unique(np.concatenate(coll))
    single = np.unique(np.concatenate(single))
    pick = np.sort(rng.choice(coll, size=min(N, coll.size), replace=False))
    ctrl = match(pick, single, U, Cn, rng)
    out["groups"]["collision_controls"] = {"collision_rows": rec(pick, U, Cn),
                                           "matched_single_context": [None if c is None else rec([c], U, Cn)[0] for c in ctrl]}
    out["protocol_19"] = {
        "status": "proposal only; requires coordinator authorization, Astra's qualified Phase IX-Q assays, and GPU time",
        "assays": "use only assays that Astra's Phase IX-Q qualifies; do not assume which qualify",
        "arms": ["original", "matched_random_row (same head, same count decile)", "mean_row (labelled hypothetical; PLE25 fallback rows as a separate arm)",
                 "frequency_selective retention at 25% (ranked on independent dev origins)",
                 "statement_specific replacement (rows changed by the minimal-pair edit) vs matched_irrelevant replacement (same head/decile rows from query-irrelevant statements)",
                 "selective restoration (restore only the statement-specific rows on top of frequency-selective pruning)",
                 "direct_gated_only vs conv_only Engram paths (capture ple_gate-1 / ple_conv_out-1 first)"],
        "metrics": ["answer-token log-probability margin", "accuracy on qualified items", "answer-token KL vs original",
                    "first-divergence position", "per-family and per-axis breakdown with origin-level bootstrap"],
        "controls": ["induction / bracket positive controls", "derangement of addresses within head", "PLE25 actual mask as an external reference arm (never as the experimental model)"],
        "stop_rules": ["stop if original-arm accuracy differs from the qualified reference", "pre-register effect thresholds on the dev half only"],
    }
    CC.write_json(CC.RESULTS / "future_experiments.json", out, script=__file__)
    print({k: (len(v) if isinstance(v, (list, dict)) else v) for k, v in out["groups"].items()})
    print({k: (len(v["rows"]), round(v["matched_fraction"], 2)) for k, v in mp_groups.items()})
    print("stable", out["groups"]["stable_across_forms"]["items"], out["groups"]["stable_across_forms"]["mean_rows_per_item"])


if __name__ == "__main__":
    main()
