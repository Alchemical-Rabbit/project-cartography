"""§15 PLE25 coverage of our exact Engram addresses (the published bitmap, nothing substituted).

Per corpus / family / channel / population / region / role span:
  event_retained         share of lookup events (position x head) whose bucket is retained
  distinct_retained      share of distinct physical rows retained
  origin_retained        mean over independent origins of their event-retained share
  all16 / any_missing    share of positions with all 16 rows retained / with >= 1 fallback
  missing_hist           distribution of the number of fallback heads per position (0..16)
  per_head / bigram / trigram
A uniform random 25%-per-head mask would retain each lookup with p = 0.25 and all 16 rows with
p = 0.25^16; the observed values are compared with that reference.

Minimal-pair contrast under PLE25 (changed lookups only, per head):
  intact     both sides' rows retained (the static distinction survives unchanged)
  one_side   one side falls back to the head mean (distinction survives, specificity lost on one side)
  collapsed  both fall back to the same head mean (the static distinction on that head vanishes)

Outputs: data/<store>.ple25_kept16.npy (uint16 per position: bit h = head h retained),
         results/ple25_coverage.json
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

BITS = CC.EXTERNAL / "ple25" / "donor-tool-prompts-25.bits"
CHUNK = 1 << 22


def allbits():
    raw = np.frombuffer(BITS.read_bytes(), np.uint8)
    return np.unpackbits(raw, bitorder="little")


def kept16(store, bits):
    p = CC.DATA / f"{store}.ple25_kept16.npy"
    if p.exists():
        return np.load(p, mmap_mode="r")
    rows = ST.store(store)["rows"]
    out = np.empty(rows.shape[0], np.uint16)
    w = (1 << np.arange(16)).astype(np.uint16)
    for a in range(0, rows.shape[0], CHUNK):
        k = bits[np.asarray(rows[a:a + CHUNK])].astype(np.uint16)
        out[a:a + CHUNK] = (k * w).sum(1).astype(np.uint16)
    np.save(p, out)
    return out


def popcount16(x):
    x = np.asarray(x, np.uint16)
    return np.unpackbits(x.view(np.uint8).reshape(-1, 2), axis=1, bitorder="little").sum(1)


def summary(store, pos, K, bits, origins=None):
    if pos.size == 0:
        return None
    k = np.asarray(K[pos])
    kb = np.unpackbits(k.view(np.uint8).reshape(-1, 2), axis=1, bitorder="little").astype(bool)  # [n,16]
    nkept = kb.sum(1)
    rows = np.asarray(ST.store(store)["rows"][pos])
    out = {"positions": int(pos.size), "lookups": int(kb.size),
           "event_retained": float(kb.mean()),
           "event_retained_bigram": float(kb[:, :8].mean()), "event_retained_trigram": float(kb[:, 8:].mean()),
           "per_head_event_retained": kb.mean(0).round(4).tolist(),
           "all16_retained": float((nkept == 16).mean()), "any_missing": float((nkept < 16).mean()),
           "missing_hist": np.bincount(16 - nkept, minlength=17).tolist()}
    u = np.unique(rows.ravel())
    out["distinct_rows"] = int(u.size)
    out["distinct_retained"] = float(bits[u].mean())
    ub, ut = np.unique(rows[:, :8].ravel()), np.unique(rows[:, 8:].ravel())
    out["distinct_retained_bigram"] = float(bits[ub].mean())
    out["distinct_retained_trigram"] = float(bits[ut].mean())
    if origins is not None:
        oc = origins[pos]
        uo, inv = np.unique(oc, return_inverse=True)
        per = np.bincount(inv, weights=kb.mean(1)) / np.bincount(inv)
        out["origin_retained_mean"] = float(per.mean())
        out["origins"] = int(uo.size)
    return out


def origin_vec(store):
    st = ST.store(store)
    _, codes = np.unique(np.array([r["origin_id"] for r in st["recs"]]), return_inverse=True)
    return codes[st["seq"]]


def role_masks():
    """Role-span masks inside the assays (dependency classes from the exact item records)."""
    st = ST.store("assays")
    arr = st["arr"]
    out = defaultdict(lambda: np.zeros(arr["tokens"].size, bool))
    for r in st["recs"]:
        o, n = r["offset"], r["n"]
        reg = arr["region"][o:o + n]
        unit = arr["unit"][o:o + n]
        cls = np.array([MP.dep_class(r, int(u), int(g)) for u, g in zip(unit, reg)])
        for c in np.unique(cls):
            out[f"{r['family']}:{c}"][o:o + n] |= cls == c
        if r["family"] == "list_state" and "binding" in (r.get("roles") or {}):
            b = (unit == r["roles"]["binding"]) & (reg == CC.R["program_statement"])
            out["list_state:binding_stmt"][o:o + n] |= b
            out["list_state:other_stmt_not_binding"][o:o + n] |= (reg == CC.R["program_statement"]) & ~b
    return dict(out)


def pair_contrast(K):
    """Changed lookups in minimal pairs: intact / one-side / collapsed under the PLE25 mask."""
    st = ST.store("assays")
    by = defaultdict(dict)
    for r in st["recs"]:
        by[(r["pair_id"], r["language"], r["format"], r["channel"])][r["pair_role"]] = r
    agg = defaultdict(lambda: np.zeros(3, np.int64))
    pairs_any_collapsed = defaultdict(int)
    pairs_n = defaultdict(int)
    rows = st["rows"]
    toks = st["arr"]["tokens"]
    for v in by.values():
        if "a" not in v or "b" not in v:
            continue
        A, B = v["a"], v["b"]
        ta = toks[A["offset"]:A["offset"] + A["n"]]
        tb = toks[B["offset"]:B["offset"] + B["n"]]
        p = MP.common_prefix(ta, tb)
        s = MP.common_suffix(ta, tb, p)
        na, nb = A["n"], B["n"]
        ia = np.arange(na - s, na)
        ib = ia + (nb - na)
        ra = np.asarray(rows[A["offset"]:A["offset"] + na])
        rb = np.asarray(rows[B["offset"]:B["offset"] + nb])
        ka = np.unpackbits(np.asarray(K[A["offset"]:A["offset"] + na]).view(np.uint8).reshape(-1, 2), axis=1, bitorder="little").astype(bool)
        kb = np.unpackbits(np.asarray(K[B["offset"]:B["offset"] + nb]).view(np.uint8).reshape(-1, 2), axis=1, bitorder="little").astype(bool)
        # aligned suffix positions whose rows differ, per head
        diff = ra[ia] != rb[ib]
        both = ka[ia] & kb[ib]
        none_ = ~ka[ia] & ~kb[ib]
        fam = A["family"]
        cnt = np.array([int((diff & both).sum()), int((diff & ~both & ~none_).sum()), int((diff & none_).sum())])
        # inserted/substituted span: compare the a-span and b-span heads unpaired (one-sided by construction)
        sa = ka[p:na - s]
        sb = kb[p:nb - s]
        span = np.array([0, 0, 0])
        if sa.shape[0] == sb.shape[0]:
            d2 = ra[p:na - s] != rb[p:nb - s]
            span = np.array([int((d2 & sa & sb).sum()), int((d2 & (sa ^ sb)).sum()), int((d2 & ~sa & ~sb).sum())])
        tot = cnt + span
        agg[fam] += tot
        agg[f"{fam}|{A['axis']}"] += tot
        pairs_n[fam] += 1
        pairs_any_collapsed[fam] += int(tot[2] > 0)
    out = {}
    for k, v in agg.items():
        t = v.sum()
        out[k] = {"changed_head_lookups": int(t), "intact": float(v[0] / t), "one_side": float(v[1] / t),
                  "collapsed": float(v[2] / t)}
        if k in pairs_n:
            out[k]["pairs"] = pairs_n[k]
            out[k]["pairs_with_any_collapsed_head"] = pairs_any_collapsed[k] / pairs_n[k]
    out["reference_uniform_25"] = {"intact": 0.0625, "one_side": 0.375, "collapsed": 0.5625,
                                   "note": "independent retention with p = 0.25 per row"}
    return out


def main() -> None:
    bits = allbits()
    res = {"mask": {"file": "external/ple25/donor-tool-prompts-25.bits", "sha256": CC.C.sha256_file(BITS),
                    "substituted": False},
           "uniform_reference": {"event": 0.25, "all16": 0.25 ** 16,
                                 "note": "uniform random 25%-per-head retention, independent of the workload"},
           "groups": {}, "regions": {}, "roles": {}, "historical_focus": {}}
    Ks, Os = {}, {}
    for s in ("assays", "historical", "reference"):
        Ks[s] = kept16(s, bits)
        Os[s] = origin_vec(s)
    for name, (s, m, _meta) in G.distribution_groups().items():
        res["groups"][name] = summary(s, np.flatnonzero(m), Ks[s], bits, Os[s])
    for name, (s, m) in G.task_categories().items():
        res["groups"][f"task:{name}"] = summary(s, np.flatnonzero(m), Ks[s], bits, Os[s])
    inv = {v: k for k, v in CC.R.items()}
    for s in ("assays", "historical", "reference"):
        reg = ST.store(s)["arr"]["region"]
        res["regions"][s] = {inv[int(r)]: summary(s, np.flatnonzero(reg == r), Ks[s], bits, Os[s]) for r in np.unique(reg)}
        sc = np.isin(reg, CC.SCAFFOLD_CODES)
        res["regions"][s]["__scaffold"] = summary(s, np.flatnonzero(sc), Ks[s], bits, Os[s])
        res["regions"][s]["__content"] = summary(s, np.flatnonzero(~sc), Ks[s], bits, Os[s])
    for name, m in role_masks().items():
        res["roles"][name] = summary("assays", np.flatnonzero(m), Ks["assays"], bits, Os["assays"])
    st = ST.store("historical")
    foc = st["arr"]["focus"]
    p6 = ST.seq_mask("historical", lambda r: r["population"] == "viv_p6_retrieval")
    for code, lab in {1: "target", 2: "foil", 3: "distractor", 4: "collateral", 5: "other"}.items():
        res["historical_focus"][f"p6:{lab}"] = summary("historical", np.flatnonzero(p6 & (foc == code)), Ks["historical"], bits, Os["historical"])
    p55 = ST.seq_mask("historical", lambda r: r["population"] == "viv_p55_closure")
    res["historical_focus"]["p55:focus_window"] = summary("historical", np.flatnonzero(p55 & (foc > 0)), Ks["historical"], bits, Os["historical"])
    res["minimal_pair_contrast"] = pair_contrast(Ks["assays"])
    res["caveats"] = [
        "coverage is a static property of addresses, not behaviour",
        "PLE25 row selection used an unpublished domain-balanced hit count plus 30,937 donor rows from 120 "
        "tool-schema prompts; its calibration corpora are not available, so overlap with our corpora is unknown",
        "PLE25's own evaluation used WikiText-2 test, the source of our reference prose population",
    ]
    CC.write_json(CC.RESULTS / "ple25_coverage.json", res, script=__file__)
    for k in ("assays:all", "historical:all", "reference:all", "reference:ref_prose", "reference:ref_python",
              "reference:ref_javascript", "assays:list_state", "assays:variable_tracing", "assays:kv_lookup",
              "assays:induction", "assays:bracket_closure"):
        g = res["groups"].get(k)
        if g:
            print(f"{k:28s} ev={g['event_retained']:.3f} bi={g['event_retained_bigram']:.3f} tri={g['event_retained_trigram']:.3f} "
                  f"distinct={g['distinct_retained']:.3f} all16={g['all16_retained']:.4f} anymiss={g['any_missing']:.3f} origin={g['origin_retained_mean']:.3f}")
    for s in ("assays", "historical"):
        print(s, "scaffold", round(res["regions"][s]["__scaffold"]["event_retained"], 3), "content",
              round(res["regions"][s]["__content"]["event_retained"], 3))
    for k, v in res["minimal_pair_contrast"].items():
        if "|" not in k:
            print("pair", k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
