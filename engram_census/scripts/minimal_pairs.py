"""§10 Counterfactual address geometry over the computational-assay minimal pairs.

Every minimal pair (a, b) is compared within one rendering (language, format, channel), using
the exact archived token IDs of both realizations. Token alignment is exact, not positional:
the longest common token prefix and suffix are matched, and the remainder is the changed span
(insertions and deletions shift the suffix; the suffix is aligned from the end).

For each pair:
  changed_tokens        positions inside the changed span (own token differs / inserted)
  context_changed       aligned suffix positions whose own token is equal but whose n-gram
                        context crosses the edit (distance 1: bigram+trigram rows change;
                        distance 2: trigram rows only)
  shift_only_mismatch   aligned suffix positions further away whose rows differ (must be 0:
                        the hash reads local context, never absolute position)
  retokenized_tokens    tokens inside the changed span whose characters are outside the
                        character-level edit (the edit changed how unchanged text tokenizes)
  conv_support          positions not themselves changed whose static Engram conv taps
                        (t, t-3, t-6, t-9) include a changed lookup
  shared / specific     distinct rows of a and b per n-gram order
The changed lookups are attributed to semantic units (statement / entry / query) and, per
family, to dependency classes (list_state query-relevant vs irrelevant statements; variable
tracing edited statement vs its downstream descendants vs unaffected statements; kv effective /
stale / similar / distractor entries and the query).

A seeded sample of pairs additionally gets static projected-value comparisons at the
context-changed positions (same current token, different predecessors): cos(v_a, v_b).

Output: results/minimal_pairs.json (+ results/alias_copy_contexts.json)
"""
from __future__ import annotations

import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402

sys.path.insert(0, str(CC.ASSAYS / "src"))
from compassays.templates import DICT_NAMES, LIST_NAMES, TRACE_NAMES  # noqa: E402

CONV_TAPS = (0, 3, 6, 9)
VALUE_SAMPLE_PER_FAMILY = 150
SEED = 20261211


_PLEN = None


def piece_lengths(tokens):
    """Byte length of each token's piece (vocabulary table, cached)."""
    global _PLEN
    if _PLEN is None:
        dec = CC.E._byte_decoder()
        _PLEN = np.array([len(bytes(dec[c] for c in s)) if all(c in dec for c in s) else len(s.encode())
                          for s in CC.E.vocab_pieces()], np.int64)
    return _PLEN[np.asarray(tokens, np.int64)]


def common_prefix(a, b):
    n = min(a.size, b.size)
    neq = np.flatnonzero(a[:n] != b[:n])
    return int(neq[0]) if neq.size else n


def common_suffix(a, b, p):
    n = min(a.size, b.size) - p
    ra, rb = a[::-1][:n], b[::-1][:n]
    neq = np.flatnonzero(ra != rb)
    return int(neq[0]) if neq.size else n


def dep_class(rec, unit, region):
    """Dependency class of a token, from the item's exact dependency record."""
    f = rec["family"]
    if region == CC.R["query_expression"]:
        return "query"
    if region != CC.R["program_statement"] and region != CC.R["sequence_content"]:
        return "scaffold_or_format"
    d = rec.get("dep") or {}
    if f == "list_state":
        if unit in d.get("query_relevant", []):
            return "query_relevant_stmt"
        if unit in d.get("query_irrelevant", []):
            return "query_irrelevant_stmt"
        return "other_stmt"
    if f == "variable_tracing":
        e = (rec.get("edit") or {}).get("stmt")
        desc = d.get("edit_descendants") or []
        if unit == e:
            return "edited_stmt"
        if unit in desc:
            return "downstream_of_edit"
        if unit in d.get("query_ancestors", []):
            return "query_ancestor_unaffected"
        return "unaffected_stmt"
    if f == "kv_lookup":
        if unit == -2:
            return "dict_open"
        eff = d.get("effective", {})
        key = lambda x: (1000 + x["index"]) if x["where"] == "update" else x["index"]
        if unit == key(eff):
            return "effective_binding"
        if any(unit == key(s) for s in d.get("stale", [])):
            return "stale_binding"
        if any(unit == key(s) for s in d.get("similar", [])):
            return "similar_key_binding"
        return "distractor_binding"
    if f == "induction":
        cw = d.get("cue_word_positions", [])
        if unit == d.get("answer_first_occurrence"):
            return "answer_source_word"
        if unit in cw:
            return "cue_word"
        return "other_word"
    if f == "bracket_closure":
        return "answer_opener" if unit == d.get("answer_opener") else "other_bracket_or_atom"
    return "other"


def analyse_pair(A, B, st, names):
    arr = st["arr"]
    rows = st["rows"]
    oa, na = A["offset"], A["n"]
    ob, nb = B["offset"], B["n"]
    ta = arr["tokens"][oa:oa + na].astype(np.int64)
    tb = arr["tokens"][ob:ob + nb].astype(np.int64)
    ra = np.asarray(rows[oa:oa + na])
    rb = np.asarray(rows[ob:ob + nb])
    p = common_prefix(ta, tb)
    s = common_suffix(ta, tb, p)
    ca = (p, na - s)
    cb = (p, nb - s)
    assert (ra[:p] == rb[:p]).all()
    out = {"n_a": na, "n_b": nb, "prefix": p, "suffix": s, "changed_a": ca[1] - ca[0], "changed_b": cb[1] - cb[0],
           "shift": nb - na}
    # aligned suffix
    ia = np.arange(na - s, na)
    ib = ia + (nb - na)
    d = np.arange(1, s + 1)
    diff = ra[ia] != rb[ib]
    bi_d = diff[:, :8].any(1)
    tri_d = diff[:, 8:].any(1)
    out["context_changed_d1"] = int(((d == 1) & (bi_d | tri_d)).sum())
    out["context_changed_d2"] = int(((d == 2) & tri_d).sum())
    out["context_d2_bigram_mismatch"] = int(((d == 2) & bi_d).sum())
    out["shift_only_mismatch"] = int(((d > 2) & (bi_d | tri_d)).sum())
    # retokenization: char-level edit vs token-level changed span
    la, lb = piece_lengths(ta), piece_lengths(tb)
    sa = np.concatenate([[0], np.cumsum(la)])
    sb = np.concatenate([[0], np.cumsum(lb)])
    txa = b"".join(CC.E.text_of([t]).encode() for t in ta[ca[0]:ca[1]])
    txb = b"".join(CC.E.text_of([t]).encode() for t in tb[cb[0]:cb[1]])
    cp = 0
    while cp < min(len(txa), len(txb)) and txa[cp] == txb[cp]:
        cp += 1
    cs = 0
    while cs < min(len(txa), len(txb)) - cp and txa[len(txa) - 1 - cs] == txb[len(txb) - 1 - cs]:
        cs += 1

    def retok(sx, c, txlen):
        lo, hi = sx[c[0]] + cp, sx[c[0]] + txlen - cs
        st_ = sx[c[0]:c[1]]
        en_ = sx[c[0] + 1:c[1] + 1]
        return int(((en_ <= lo) | (st_ >= hi)).sum())

    out["retokenized_a"] = retok(sa, ca, len(txa))
    out["retokenized_b"] = retok(sb, cb, len(txb))
    out["char_edit_a"] = len(txa) - cp - cs
    out["char_edit_b"] = len(txb) - cp - cs
    # changed lookups (b coordinates) and conv support
    chg_b = np.zeros(nb, bool)
    chg_b[cb[0]:cb[1]] = True
    chg_b[ib[diff.any(1)]] = True
    sup = np.zeros(nb, bool)
    for k in CONV_TAPS[1:]:
        sup[k:] |= chg_b[:-k]
    out["changed_lookup_positions_b"] = int(chg_b.sum())
    out["conv_support_only_b"] = int((sup & ~chg_b).sum())
    # shared / specific rows per order
    for oname, hs in (("bigram", slice(0, 8)), ("trigram", slice(8, 16))):
        ua, ub = np.unique(ra[:, hs]), np.unique(rb[:, hs])
        inter = np.intersect1d(ua, ub, assume_unique=True).size
        out[f"{oname}_shared"] = inter
        out[f"{oname}_a_only"] = int(ua.size - inter)
        out[f"{oname}_b_only"] = int(ub.size - inter)
    # attribution of changed lookups to units / dependency classes (b side and a side)
    attr = Counter()
    for side, rec, o, chg in (("a", A, oa, None), ("b", B, ob, chg_b)):
        if side == "a":
            chg = np.zeros(na, bool)
            chg[ca[0]:ca[1]] = True
            chg[ia[diff.any(1)]] = True
        reg = arr["region"][o:o + rec["n"]]
        unit = arr["unit"][o:o + rec["n"]]
        for i in np.flatnonzero(chg):
            attr[f"{side}:{dep_class(rec, int(unit[i]), int(reg[i]))}"] += 1
    out["attribution"] = dict(attr)
    # identifier-bearing vs syntax-only pair-specific contexts
    ctx = st["ctx"]
    spec = []
    for side, o, n, rr, other in (("a", oa, na, ra, rb), ("b", ob, nb, rb, ra)):
        other_rows = np.unique(other[:, 8:])
        own = np.unique(rr[:, 8:])
        only = np.setdiff1d(own, other_rows, assume_unique=True)
        hit = np.isin(rr[:, 8], only)
        for i in np.flatnonzero(hit):
            c = np.asarray(ctx[o + i])
            pieces = [CC.E.text_of([int(t)]) for t in c[::-1]]
            ident = any(pc.strip() in names for pc in pieces)
            spec.append((side, tuple(int(x) for x in c), ident))
    out["specific_trigram_contexts"] = len(spec)
    out["specific_trigram_contexts_with_identifier"] = sum(1 for s_ in spec if s_[2])
    return out, spec


def value_cos_sample(pairs, st, rng):
    """cos(v_a, v_b) of static projected values at context-changed positions (same token)."""
    W = CC.E.weights()["value"].astype(np.float64)
    out = []
    for A, B in pairs:
        oa, na, ob, nb = A["offset"], A["n"], B["offset"], B["n"]
        ta = st["arr"]["tokens"][oa:oa + na]
        tb = st["arr"]["tokens"][ob:ob + nb]
        p = common_prefix(ta, tb)
        s = common_suffix(ta, tb, p)
        for dd in (1, 2):
            if s < dd:
                continue
            i_a = na - s + dd - 1
            i_b = nb - s + dd - 1
            r_a = np.asarray(st["rows"][oa + i_a])[None]
            r_b = np.asarray(st["rows"][ob + i_b])[None]
            if (r_a == r_b).all():
                continue
            ea = CC.E.embed(r_a)[0].astype(np.float64)
            eb = CC.E.embed(r_b)[0].astype(np.float64)
            va, vb = ea @ W.T, eb @ W.T
            bi = slice(0, 8 * 128)
            out.append({"distance": dd, "cos_value": float(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb)),
                        "cos_raw_e": float(ea @ eb / np.linalg.norm(ea) / np.linalg.norm(eb)),
                        "cos_bigram_half": float(ea[bi] @ eb[bi] / np.linalg.norm(ea[bi]) / np.linalg.norm(eb[bi]))})
    return out


def summarize(vals):
    v = np.asarray(vals, np.float64)
    if v.size == 0:
        return None
    return {"n": int(v.size), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90)), "max": float(v.max())}


def main() -> None:
    st = ST.store("assays")
    recs = st["recs"]
    names = set(LIST_NAMES["dev"]) | set(TRACE_NAMES["dev"]) | set(DICT_NAMES["dev"])
    by = defaultdict(dict)
    for r in recs:
        by[(r["pair_id"], r["language"], r["format"], r["channel"])][r["pair_role"]] = r
    pairs = [(v["a"], v["b"]) for v in by.values() if "a" in v and "b" in v]
    rng = np.random.default_rng(SEED)
    per = defaultdict(list)
    spec_ctx = defaultdict(Counter)
    for A, B in pairs:
        res, spec = analyse_pair(A, B, st, names)
        key = (A["family"], A["axis"], A["panel"], A["channel"])
        res["key"] = key
        res["regime"] = B["qsa_regime"]
        res["rendering"] = f"{A['language']}|{A['format']}|{A['channel']}"
        per[A["family"]].append(res)
        if A["family"] == "list_state" and A["axis"] == "binding":
            for side, c, ident in spec:
                rec = A if side == "a" else B
                op = rec["dep"]["variants"][0 if rec["pair_role"] == "a" else 1]["binding"] if rec["dep"].get("variants") else "?"
                spec_ctx[(op, res["rendering"])][(c, ident)] += 1
    fam_sum = {}
    for f, lst in per.items():
        agg = {"pairs": len(lst)}
        for k in ("changed_a", "changed_b", "context_changed_d1", "context_changed_d2", "context_d2_bigram_mismatch",
                  "shift_only_mismatch", "retokenized_a", "retokenized_b", "changed_lookup_positions_b",
                  "conv_support_only_b", "bigram_a_only", "bigram_b_only", "trigram_a_only", "trigram_b_only",
                  "specific_trigram_contexts", "specific_trigram_contexts_with_identifier", "shift"):
            agg[k] = summarize([x[k] for x in lst])
        agg["pairs_with_retokenization"] = int(sum((x["retokenized_a"] + x["retokenized_b"]) > 0 for x in lst))
        agg["shift_only_mismatch_total"] = int(sum(x["shift_only_mismatch"] for x in lst))
        att = Counter()
        for x in lst:
            att.update(x["attribution"])
        tot = sum(att.values())
        agg["changed_lookup_attribution"] = {k: {"count": v, "share": v / tot} for k, v in att.most_common()}
        by_axis = defaultdict(list)
        for x in lst:
            by_axis[x["key"][1]].append(x)
        agg["by_axis"] = {ax: {"pairs": len(v), "changed_lookup_positions_b": summarize([x["changed_lookup_positions_b"] for x in v]),
                               "conv_support_only_b": summarize([x["conv_support_only_b"] for x in v]),
                               "retokenization_pairs": int(sum((x["retokenized_a"] + x["retokenized_b"]) > 0 for x in v))}
                          for ax, v in by_axis.items()}
        by_reg = defaultdict(list)
        for x in lst:
            by_reg[x["regime"]].append(x["changed_lookup_positions_b"])
        agg["changed_lookups_by_qsa_regime"] = {k: summarize(v) for k, v in by_reg.items()}
        by_rend = defaultdict(list)
        for x in lst:
            by_rend[x["rendering"]].append(x["changed_lookup_positions_b"])
        agg["changed_lookups_by_rendering"] = {k: summarize(v) for k, v in by_rend.items()}
        # static value change sample
        fam_pairs = [(A, B) for A, B in pairs if A["family"] == f]
        pick = rng.choice(len(fam_pairs), size=min(VALUE_SAMPLE_PER_FAMILY, len(fam_pairs)), replace=False)
        vs = value_cos_sample([fam_pairs[i] for i in pick], st, rng)
        agg["static_value_cos_at_context_changed_positions"] = {
            f"d{dd}": {k: summarize([v[k] for v in vs if v["distance"] == dd]) for k in ("cos_value", "cos_raw_e", "cos_bigram_half")}
            for dd in (1, 2)}
        fam_sum[f] = agg
    # alias/copy pair-specific trigram contexts: do any recur across renderings?
    ctx_rend = defaultdict(set)
    ctx_items = Counter()
    for (op, rend), cnt in spec_ctx.items():
        for (c, ident), n in cnt.items():
            ctx_rend[(op, c, ident)].add(rend)
            ctx_items[(op, c, ident)] += n
    top = []
    for (op, c, ident), rends in sorted(ctx_rend.items(), key=lambda kv: (-len(kv[1]), -ctx_items[kv[0]]))[:60]:
        top.append({"binding_side": op, "context_pieces_oldest_first": [CC.E.piece(t) for t in c[::-1]],
                    "contains_identifier": ident, "renderings": sorted(rends), "n_renderings": len(rends),
                    "occurrences": ctx_items[(op, c, ident)]})
    n_r = Counter(len(v) for v in ctx_rend.values())
    lang = defaultdict(set)
    for (op, c, ident), rends in ctx_rend.items():
        lang[(op, c, ident)] = {r.split("|")[0] for r in rends}
    cross_lang = [k for k, v in lang.items() if len(v) > 1]
    CC.write_json(CC.RESULTS / "alias_copy_contexts.json", {
        "distinct_pair_specific_trigram_contexts": len(ctx_rend),
        "with_identifier": int(sum(1 for k in ctx_rend if k[2])),
        "n_renderings_histogram": dict(sorted(n_r.items())),
        "contexts_in_both_python_and_javascript": len(cross_lang),
        "cross_language_examples": [{"binding_side": k[0], "context": [CC.E.piece(t) for t in k[1][::-1]],
                                     "contains_identifier": k[2]} for k in cross_lang[:40]],
        "top_recurring": top}, script=__file__)
    CC.write_json(CC.RESULTS / "minimal_pairs.json", {"pairs_total": len(pairs), "families": fam_sum,
                  "method": {"alignment": "exact common token prefix + suffix (suffix aligned from the end)",
                             "conv_taps": CONV_TAPS, "value_sample_per_family": VALUE_SAMPLE_PER_FAMILY, "seed": SEED}},
                  script=__file__)
    for f, a in fam_sum.items():
        print(f, a["pairs"], "changed_b", a["changed_b"]["median"], "ctx_d1", a["context_changed_d1"]["mean"],
              "shift_mismatch", a["shift_only_mismatch_total"], "retok_pairs", a["pairs_with_retokenization"],
              "conv_only", a["conv_support_only_b"]["median"])
        print("   attribution", {k: round(v["share"], 3) for k, v in list(a["changed_lookup_attribution"].items())[:8]})
        print("   value cos d1", a["static_value_cos_at_context_changed_positions"]["d1"]["cos_value"])


if __name__ == "__main__":
    main()
