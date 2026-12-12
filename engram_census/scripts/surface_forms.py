"""§11 Surface-form controls on a bounded, balanced subset of dev items (static addresses only).

For a seeded sample of dev items (list_state, variable_tracing, kv_lookup; per family N_ITEMS,
balanced over panels), each original realization O is compared with a transformed realization V:

  T1 semantic_minimal    the item's minimal-pair partner (answer changes; corpus realization)
  T2 rename_k0/k1        compassays.variants.rename (consistent identifier relabelling from the same
                         split's pool; the package asserts the answer is unchanged)
  T3 format              python comment -> python doctest (same item; corpus realizations)
  T3b channel            python comment raw -> python chat nothink (same item; corpus realizations)
  T4 python_to_js        python comment raw -> javascript comment raw (same item; corpus realizations)
  T5 construction        list_state copy_style method -> constructor / slice (re-rendered; the
                         interpreter's answer is checked unchanged, as rename does)
New renderings are tokenized by the package's vocab-only native tokenizer through
compassays.qualify.realize (CPU, no model, no execution of rendered code). No panel is generated.

Measures per (O, V): token edit size (difflib opcodes on token ids), share of V lookups whose
physical row does not occur anywhere in O (bigram / trigram / pooled), row Jaccard, share of aligned
positions (difflib equal blocks) with any row change (must be 0 except within 2 tokens of an edit),
and the static projected-value change at aligned changed positions (bounded sample).

Output: results/surface_forms.json
"""
from __future__ import annotations

import difflib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402

sys.path.insert(0, str(CC.ASSAYS / "src"))
from compassays import variants  # noqa: E402
from compassays.families import get  # noqa: E402
from compassays.item import Item  # noqa: E402
from compassays.qualify import realize  # noqa: E402
from compassays.render import value_key  # noqa: E402
from compassays.tokenization import NativeTokenizer  # noqa: E402

N_ITEMS = 48
SEED = 20261211
VALUE_SAMPLE = 400
PANELS = CC.ASSAYS / "panels" / "dev"
FAMS = ("list_state", "variable_tracing", "kv_lookup")


def load_items():
    out = {}
    for p in sorted(PANELS.glob("*.items.jsonl")):
        with open(p) as f:
            for line in f:
                d = json.loads(line)
                out[d["item_id"]] = Item.from_json(d)
    return out


def corpus_ids():
    st = ST.store("assays")
    toks = st["arr"]["tokens"]
    m = {}
    for r in st["recs"]:
        m[(r["item_id"], r["language"], r["format"], r["channel"])] = np.asarray(toks[r["offset"]:r["offset"] + r["n"]])
    return m


def rows_seq(ids):
    """Native rows of one sequence (verified implementation; ``starts`` marks position 0)."""
    ids = np.asarray(ids, np.int64)
    starts = np.zeros(ids.size, bool)
    starts[0] = True
    return CC.rows_for_sequences(ids, starts)


def compare(tO, tV, value_buf):
    rO, rV = rows_seq(tO), rows_seq(tV)
    sm = difflib.SequenceMatcher(None, tO.tolist(), tV.tolist(), autojunk=False)
    ops = sm.get_opcodes()
    changed_tokens = sum(max(i2 - i1, j2 - j1) for t, i1, i2, j1, j2 in ops if t != "equal")
    aligned_changed = 0
    aligned = 0
    far_changed = 0
    edit_edges_V = [j1 for t, i1, i2, j1, j2 in ops if t != "equal"] + [j2 for t, i1, i2, j1, j2 in ops if t != "equal"]
    for t, i1, i2, j1, j2 in ops:
        if t != "equal":
            continue
        for k in range(i2 - i1):
            a, b = i1 + k, j1 + k
            aligned += 1
            if (rO[a] != rV[b]).any():
                aligned_changed += 1
                dist = min((b - e for e in edit_edges_V if b >= e), default=99)
                if dist > 2:
                    far_changed += 1
                if len(value_buf) < VALUE_SAMPLE:
                    value_buf.append((rO[a], rV[b]))
    out = {"n_O": int(tO.size), "n_V": int(tV.size), "changed_tokens": int(changed_tokens),
           "aligned_positions": aligned, "aligned_with_row_change": aligned_changed,
           "aligned_row_change_beyond_2_tokens": far_changed}
    for oname, hs in (("bigram", slice(0, 8)), ("trigram", slice(8, 16)), ("pooled", slice(0, 16))):
        uO = np.unique(rO[:, hs])
        vrows = rV[:, hs].ravel()
        out[f"{oname}_V_lookups_on_rows_absent_from_O"] = float((~np.isin(vrows, uO)).mean())
        uV = np.unique(vrows)
        out[f"{oname}_row_jaccard"] = float(np.intersect1d(uO, uV).size / np.union1d(uO, uV).size)
    out["V_positions_with_any_novel_row"] = float((~np.isin(rV, np.unique(rO))).any(1).mean())
    return out


def value_change(buf):
    if not buf:
        return None
    W = CC.E.weights()["value"].astype(np.float64)
    a = np.stack([x[0] for x in buf])
    b = np.stack([x[1] for x in buf])
    ea = CC.E.embed(a).astype(np.float64)
    eb = CC.E.embed(b).astype(np.float64)
    va, vb = ea @ W.T, eb @ W.T
    cos = (va * vb).sum(1) / np.linalg.norm(va, axis=1) / np.linalg.norm(vb, axis=1)
    rel = np.linalg.norm(va - vb, axis=1) / np.linalg.norm(va, axis=1)
    heads_changed = (a != b).sum(1)
    return {"n": int(len(buf)), "cos_median": float(np.median(cos)), "cos_p10": float(np.percentile(cos, 10)),
            "cos_p90": float(np.percentile(cos, 90)), "rel_l2_median": float(np.median(rel)),
            "heads_changed_hist": np.bincount(heads_changed, minlength=17).tolist()}


def construction_variant(item: Item, style: str):
    prog = json.loads(json.dumps(item.program))
    if not any(st.get("op") == "copy" for st in prog["statements"]):
        return None
    prog["copy_style"] = style
    fam = get(item.family)
    if value_key(fam.interpret(prog)) != item.answer["value_key"]:
        raise AssertionError("construction change altered the answer")
    d = item.to_json()
    d.update(item_id=f"{item.item_id}-cs-{style}", program=prog,
             annotations={**item.annotations, "variant_of": item.item_id, "transform": f"copy_style:{style}"})
    return Item(**d)


def summarize(lst):
    keys = [k for k in lst[0] if isinstance(lst[0][k], (int, float))]
    return {"pairs": len(lst), **{k: {"mean": float(np.mean([x[k] for x in lst])), "median": float(np.median([x[k] for x in lst]))}
                                  for k in keys}}


def self_check():
    """rows_seq must equal the enumerated corpus rows (exact) on a sample of realizations."""
    st = ST.store("assays")
    rng = np.random.default_rng(1)
    bad = 0
    for i in rng.choice(len(st["recs"]), 200, replace=False):
        r = st["recs"][i]
        ids = np.asarray(st["arr"]["tokens"][r["offset"]:r["offset"] + r["n"]])
        bad += int(not (rows_seq(ids) == np.asarray(st["rows"][r["offset"]:r["offset"] + r["n"]])).all())
    assert bad == 0, bad
    return 200


def main() -> None:
    n_checked = self_check()
    items = load_items()
    cid = corpus_ids()
    rng = np.random.default_rng(SEED)
    tok = NativeTokenizer()
    res = defaultdict(lambda: defaultdict(list))
    vbuf = defaultdict(list)
    chosen = {}
    issues = defaultdict(int)
    for fam in FAMS:
        pool = sorted(i for i, it in items.items() if it.family == fam and it.pair.get("role") == "a")
        by_panel = defaultdict(list)
        for i in pool:
            by_panel[items[i].panel].append(i)
        per = max(1, N_ITEMS // len(by_panel))
        sel = []
        for p in sorted(by_panel):
            lst = by_panel[p]
            sel += [lst[j] for j in rng.choice(len(lst), size=min(per, len(lst)), replace=False)]
        chosen[fam] = sel
        for iid in sel:
            it = items[iid]
            O = cid.get((iid, "python", "comment", "raw"))
            if O is None:
                issues["missing_python_comment_raw"] += 1
                continue
            # T1 semantic minimal (partner)
            pid = it.pair.get("partner_id") or it.pair.get("partner")
            P = cid.get((pid, "python", "comment", "raw")) if pid else None
            if P is not None:
                res[fam]["semantic_minimal"].append(compare(O, P, vbuf[(fam, "semantic_minimal")]))
            # T2 rename
            for k in (0, 1):
                try:
                    v = variants.rename(it, k)
                except (ValueError, AssertionError) as e:
                    issues[f"rename_{type(e).__name__}"] += 1
                    continue
                rz = realize(v, "python", "comment", "raw", tok)
                if not rz["roundtrip_ok"]:
                    issues["rename_roundtrip"] += 1
                    continue
                res[fam][f"rename_k{k}"].append(compare(O, np.asarray(rz["prompt_ids"]), vbuf[(fam, "rename")]))
            # T3 format / channel, T4 language (corpus realizations of the same item)
            for tname, key in (("format_doctest", ("python", "doctest", "raw")),
                               ("channel_chat_nothink", ("python", "chat", "chat_nothink")),
                               ("python_to_js", ("javascript", "comment", "raw"))):
                V = cid.get((iid,) + key)
                if V is not None:
                    res[fam][tname].append(compare(O, V, vbuf[(fam, tname)]))
            # T5 construction
            if fam == "list_state":
                for style in ("constructor", "slice"):
                    v = construction_variant(it, style)
                    if v is None:
                        continue
                    rz = realize(v, "python", "comment", "raw", tok)
                    if rz["roundtrip_ok"]:
                        res[fam][f"construction_{style}"].append(compare(O, np.asarray(rz["prompt_ids"]), vbuf[(fam, "construction")]))
    out = {"rows_self_check_sequences": n_checked, "items": {f: len(v) for f, v in chosen.items()}, "item_ids": chosen, "issues": dict(issues),
           "tokenizer": {"name": tok.name, "fingerprint": tok.fingerprint}, "families": {}}
    for fam, d in res.items():
        out["families"][fam] = {t: summarize(lst) for t, lst in d.items() if lst}
    out["static_value_change_at_aligned_changed_positions"] = {f"{k[0]}|{k[1]}": value_change(v) for k, v in vbuf.items()}
    out["caveats"] = ["static addresses only; no behaviour", "recurring row associations are hypotheses",
                      "python_to_js has no meaningful token alignment; use the row-novelty and Jaccard measures"]
    CC.write_json(CC.RESULTS / "surface_forms.json", out, script=__file__)
    for fam, d in out["families"].items():
        for t, s in d.items():
            print(f"{fam:17s} {t:22s} n={s['pairs']:3d} changed_tok={s['changed_tokens']['median']:5.1f} "
                  f"novel_pooled={s['pooled_V_lookups_on_rows_absent_from_O']['mean']:.3f} "
                  f"novel_pos={s['V_positions_with_any_novel_row']['mean']:.3f} jacc_tri={s['trigram_row_jaccard']['mean']:.3f} "
                  f"far={s['aligned_row_change_beyond_2_tokens']['mean']:.2f}")
    print({k: (None if v is None else (v["n"], round(v["cos_median"], 3))) for k, v in out["static_value_change_at_aligned_changed_positions"].items()})
    print(dict(issues))


if __name__ == "__main__":
    main()
