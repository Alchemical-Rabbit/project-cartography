"""§12 static row geometry, §13 projected values / conv inputs, §17 static replacement diagnostics,
and the join of previously recovered native gates (Cartography I) by exact prefix identity.

Bounded samples only (memory-mapped table, <= SAMPLE rows / positions per class); no dense table.

§12 row classes (physical rows, all 16 heads unless stated):
  frequent_shared   rows seen in >= 4 task categories, top by event count
  rare_specific     rows seen exactly once in the census, in one category (seeded sample)
  scaffold          rows whose assay lookups are >= 90% scaffold tokens, top by count
  collision         rows reached by >= 2 distinct native contexts in the historical/reference corpora
  unaddressed       seeded rows never addressed by any census corpus (baseline)
For each class (bigram and trigram heads separately): norm quantiles, cosine to own head mean
(head means from table_stream.py over the whole table), mean pairwise cosine within a head,
participation ratio / components for 90% of centered variance, energy share of the mean direction,
and Q4 (UD-Q4_K_M, IQ4_NL table) vs BF16 row error.

§13 per sampled position (token-only quantities; the context gate is never invented):
  e (16 x 128 concat), value = W_value e, key_normed (4 streams), conv input direction
  RMSNorm(value) * gamma_conv_s (exact for the conv branch up to the gate-through-eps factor r_s,
  ~0.95-0.99 for streams 1-3 and ~0.08 for stream 0 in Cartography I), per-head value shares.

§17 replacement of every PLE25-missing head at the sampled positions by
  ple25_fallback  the published PLE25 head row (the actual released behaviour of the packed table)
  hyp_head_mean   HYPOTHETICAL control: our IQ4_NL head mean over all rows (not Cyronius's method)
  hyp_random_row  HYPOTHETICAL control: a seeded random row of the same head
  hyp_zero        HYPOTHETICAL control: zero row
and report cos / relative change of e, of the projected value, and of each stream's conv-input
direction (normalisation restores magnitude, so direction is what changes).

Gate join: Cartography I recovered per-stream gates at 6,445 unique snapshot positions keyed by
sha1(int32 prefix). Census positions with the same exact prefix inherit those gates; gates are
summarised by row class / PLE25 retention / scaffold. The t-9 conv tap was rebuilt approximately
in Cartography I and is not used here.

Output: results/geometry.json
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import groups as G  # noqa: E402

E, C = CC.E, CC.C
SAMPLE = 2000
POS_SAMPLE = 3000
PR_ROWS = 96
SEED = 20261211
STORES = ("assays", "historical", "reference")
OFF = np.asarray(CC.OFFSETS, np.int64)
SZ = np.asarray(CC.SIZES, np.int64)


def head_of(rows):
    return np.searchsorted(OFF, rows, side="right") - 1


def row_vectors(rows, source):
    return C.tensor_rows_f32("per_layer_token_embd.weight", np.asarray(rows, np.int64), source).astype(np.float64)


def class_rows(rng):
    """Row ids for the §12 classes."""
    cats = G.task_categories()
    per_cat = {}
    for n, (s, m) in cats.items():
        r = np.asarray(ST.store(s)["rows"][np.flatnonzero(m)]).ravel()
        per_cat[n] = np.unique(r, return_counts=True)
    allu = np.unique(np.concatenate([u for u, _ in per_cat.values()]))
    ncat = np.zeros(allu.size, np.int64)
    tot = np.zeros(allu.size, np.int64)
    for u, c in per_cat.values():
        i = np.searchsorted(allu, u)
        ncat[i] += 1
        tot[i] += c
    out = {}
    fs = np.flatnonzero(ncat >= 4)
    out["frequent_shared"] = allu[fs[np.argsort(-tot[fs], kind="stable")[:SAMPLE]]]
    rs = np.flatnonzero((tot == 1) & (ncat == 1))
    out["rare_specific"] = allu[rng.choice(rs, size=min(SAMPLE, rs.size), replace=False)]
    # scaffold rows (assays)
    st = ST.store("assays")
    sc = np.isin(st["arr"]["region"], CC.SCAFFOLD_CODES)
    ra = np.asarray(st["rows"])
    us, cs = np.unique(ra[sc].ravel(), return_counts=True)
    ua, ca = np.unique(ra.ravel(), return_counts=True)
    share = cs / ca[np.searchsorted(ua, us)]
    good = np.flatnonzero(share >= 0.9)
    out["scaffold"] = us[good[np.argsort(-cs[good], kind="stable")[:SAMPLE]]]
    # collision rows (historical + reference): >= 2 distinct contexts on one physical row
    coll = []
    for s in ("historical", "reference"):
        st = ST.store(s)
        rows = np.asarray(st["rows"])
        ctx = np.asarray(st["ctx"]).astype(np.int64)
        k2 = ctx[:, 0] * 300000 + ctx[:, 1]
        k3 = k2 * 300000 + ctx[:, 2]
        for h in range(16):
            key = k2 if h < 8 else k3
            pair = np.unique(np.stack([rows[:, h], key], 1), axis=0)
            u, c = np.unique(pair[:, 0], return_counts=True)
            coll.append(u[c >= 2])
    coll = np.unique(np.concatenate(coll))
    out["collision"] = coll[rng.choice(coll.size, size=min(SAMPLE, coll.size), replace=False)] if coll.size else coll
    # unaddressed baseline
    observed = [allu]
    for s in ("historical", "reference"):
        observed.append(np.unique(np.asarray(ST.store(s)["rows"]).ravel()))
    observed = np.unique(np.concatenate(observed))
    cand = np.concatenate([OFF[h] + rng.integers(0, SZ[h], size=SAMPLE // 16 * 2) for h in range(16)])
    cand = cand[~np.isin(cand, observed)]
    cand = np.unique(cand)
    out["unaddressed"] = np.sort(rng.choice(cand, size=min(SAMPLE, cand.size), replace=False))  # balanced over heads
    meta = {"addressed_rows_in_categories": int(allu.size), "collision_rows_found": int(coll.size),
            "rows_in_4plus_categories": int(fs.size), "singleton_single_category_rows": int(rs.size)}
    return out, meta


def geom(X, heads, head_means):
    n = np.linalg.norm(X, axis=1)
    out = {"n": int(X.shape[0]), "norm": {q: float(np.percentile(n, q)) for q in (10, 50, 90)},
           "mean_norm": float(n.mean())}
    hm = head_means[heads]
    out["cos_to_head_mean_median"] = float(np.median((X * hm).sum(1) / n / np.linalg.norm(hm, axis=1)))
    Xn = X / n[:, None]
    m = Xn.mean(0)
    out["mean_direction_energy"] = float(m @ m)
    pc = []
    for h in np.unique(heads):
        Y = Xn[heads == h]
        if Y.shape[0] > 2:
            S = Y @ Y.T
            iu = np.triu_indices(Y.shape[0], 1)
            pc.append(S[iu])
    out["pairwise_cos_within_head_mean"] = float(np.concatenate(pc).mean()) if pc else None
    # within-head centered spectrum on an equal number of rows per head (sample-size matched);
    # pooling heads would mix head-mean offsets into the spectrum
    prs, n90, top = [], [], []
    for h in np.unique(heads):
        Y = X[heads == h]
        if Y.shape[0] < PR_ROWS:
            continue
        Y = Y[:PR_ROWS] - Y[:PR_ROWS].mean(0)
        ev = np.clip(np.linalg.eigvalsh(Y.T @ Y / (PR_ROWS - 1))[::-1], 0, None)
        prs.append(ev.sum() ** 2 / (ev ** 2).sum())
        n90.append(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1)
        top.append(ev[0] / ev.sum())
    out["pr_rows_per_head"] = PR_ROWS
    out["heads_with_pr"] = len(prs)
    out["participation_ratio"] = float(np.mean(prs)) if prs else None
    out["components_for_90pct"] = float(np.mean(n90)) if n90 else None
    out["top_pc_share"] = float(np.mean(top)) if top else None
    return out


def position_sample(rng):
    s = {}
    dg = G.distribution_groups()
    for k in ("assays:list_state", "assays:variable_tracing", "assays:kv_lookup", "assays:induction",
              "assays:bracket_closure", "historical:all", "reference:ref_prose", "reference:ref_python"):
        store, mask, _ = dg[k]
        for part, pm in (("content", ~np.isin(ST.store(store)["arr"]["region"], CC.SCAFFOLD_CODES)),
                         ("scaffold", np.isin(ST.store(store)["arr"]["region"], CC.SCAFFOLD_CODES))):
            idx = np.flatnonzero(mask & pm)
            if idx.size == 0:
                continue
            s[f"{k}|{part}"] = (store, np.sort(rng.choice(idx, size=min(POS_SAMPLE, idx.size), replace=False)))
    return s


def projections(e):
    w = E.weights()
    v = e @ w["value"].T.astype(np.float64)
    key = (e @ w["key"].T.astype(np.float64)).reshape(len(e), E.HC, E.N_EMBD)
    kn = E.rms_norm(key) * w["norm_key"]
    ci = E.rms_norm(v)[:, None, :] * w["norm_conv"]
    return v, kn, ci


def cosr(a, b):
    a2 = a.reshape(len(a), -1)
    b2 = b.reshape(len(b), -1)
    return (a2 * b2).sum(1) / (np.linalg.norm(a2, axis=1) * np.linalg.norm(b2, axis=1) + 1e-300)


def q(x):
    x = np.asarray(x)
    return {str(p): float(np.percentile(x, p)) for p in (10, 50, 90)} | {"mean": float(x.mean())}


def main() -> None:
    rng = np.random.default_rng(SEED)
    hs = np.load(CC.DATA / "head_stats.npz")
    head_means = hs["mean"][:16].astype(np.float64)
    res = {"row_classes": {}, "positions": {}, "replacement": {}, "gate_join": {}}
    # ---- §12 ------------------------------------------------------------------------------------
    classes, meta = class_rows(rng)
    res["row_class_meta"] = meta
    for name, rows in classes.items():
        if rows.size == 0:
            continue
        h = head_of(rows)
        Xq = row_vectors(rows, "q4")
        Xb = row_vectors(rows, "bf16")
        err = np.linalg.norm(Xq - Xb, axis=1) / np.linalg.norm(Xb, axis=1)
        cqb = (Xq * Xb).sum(1) / np.linalg.norm(Xq, axis=1) / np.linalg.norm(Xb, axis=1)
        r = {"q4_vs_bf16": {"rel_l2": q(err), "cos": q(cqb)}}
        for oname, sel in (("bigram", h < 8), ("trigram", h >= 8)):
            if sel.sum() > 3:
                r[oname] = geom(Xq[sel], h[sel], head_means)
                r[oname + "_bf16"] = geom(Xb[sel], h[sel], head_means)
        res["row_classes"][name] = r
        print(name, rows.size, "q4/bf16 rel", round(float(np.median(err)), 4),
              {o: (round(r[o]["mean_norm"], 3), round(r[o]["cos_to_head_mean_median"], 3), round(r[o]["pairwise_cos_within_head_mean"] or 0, 3),
                   r[o]["participation_ratio"] and round(r[o]["participation_ratio"], 1), r[o]["heads_with_pr"]) for o in ("bigram", "trigram") if o in r})
    # ---- §13 / §17 --------------------------------------------------------------------------------
    fb_raw = np.frombuffer((CC.EXTERNAL / "ple25" / "rows" / "fallback_0-15.bin").read_bytes(), np.uint8).reshape(16, 72)
    fb = C.gguf.quants.dequantize(fb_raw, C.gguf.GGMLQuantizationType.IQ4_NL).reshape(16, 128).astype(np.float64)
    Wv = E.weights()["value"].astype(np.float64)
    for gname, (store, pos) in position_sample(rng).items():
        st = ST.store(store)
        rows = np.asarray(st["rows"][pos])
        K = np.load(CC.DATA / f"{store}.ple25_kept16.npy", mmap_mode="r")
        kb = np.unpackbits(np.asarray(K[pos]).view(np.uint8).reshape(-1, 2), axis=1, bitorder="little").astype(bool)
        R = row_vectors(rows.ravel(), "q4").reshape(len(pos), 16, 128)
        e = R.reshape(len(pos), -1)
        v, kn, ci = projections(e)
        contrib = np.einsum("nhd,ohd->nho", R, Wv.reshape(2048, 16, 128))          # [n,16,2048]
        share = np.einsum("nho,no->nh", contrib, v) / (v ** 2).sum(1, keepdims=True)
        p = {"positions": int(len(pos)), "e_norm": q(np.linalg.norm(e, axis=1)), "value_rms": q(np.sqrt((v ** 2).mean(1))),
             "value_share_bigram_heads": q(share[:, :8].sum(1)), "value_share_trigram_heads": q(share[:, 8:].sum(1)),
             "per_head_value_share_median": np.median(share, 0).round(4).tolist(),
             "key_normed_stream_cos": np.median(np.stack([cosr(kn[:, a], kn[:, b]) for a in range(4) for b in range(a + 1, 4)], 1), 0).round(4).tolist(),
             "ple25_missing_heads": q(16 - kb.sum(1))}
        res["positions"][gname] = p
        # replacements on missing heads
        rr = rng.integers(0, 1 << 62, size=(len(pos), 16))
        rand_rows = OFF[None, :] + rr % SZ[None, :]
        Rrand = row_vectors(rand_rows.ravel(), "q4").reshape(len(pos), 16, 128)
        reps = {"ple25_fallback": np.broadcast_to(fb, R.shape), "hyp_head_mean": np.broadcast_to(head_means, R.shape),
                "hyp_random_row": Rrand, "hyp_zero": np.zeros_like(R)}
        miss = ~kb
        rep_out = {}
        for rname, Rep in reps.items():
            R2 = np.where(miss[:, :, None], Rep, R)
            e2 = R2.reshape(len(pos), -1)
            v2, kn2, ci2 = projections(e2)
            anym = miss.any(1)
            d = {"positions_with_replacement": int(anym.sum()),
                 "e_cos": q(cosr(e, e2)[anym]) if anym.any() else None,
                 "e_rel_l2": q((np.linalg.norm(e - e2, axis=1) / np.linalg.norm(e, axis=1))[anym]) if anym.any() else None,
                 "value_cos": q(cosr(v, v2)[anym]) if anym.any() else None,
                 "value_norm_ratio": q((np.linalg.norm(v2, axis=1) / np.linalg.norm(v, axis=1))[anym]) if anym.any() else None,
                 "value_rel_l2": q((np.linalg.norm(v - v2, axis=1) / np.linalg.norm(v, axis=1))[anym]) if anym.any() else None,
                 "conv_input_dir_cos_by_stream": [q(cosr(ci[:, s], ci2[:, s])[anym]) for s in range(4)] if anym.any() else None,
                 "key_normed_cos_by_stream": [q(cosr(kn[:, s], kn2[:, s])[anym]) for s in range(4)] if anym.any() else None}
            # per missing-count bins
            nm = miss.sum(1)
            d["value_cos_by_missing_count"] = {int(k): float(np.median(cosr(v, v2)[nm == k])) for k in np.unique(nm) if k > 0}
            rep_out[rname] = d
        res["replacement"][gname] = rep_out
        print(gname, "miss", round(float(miss.sum(1).mean()), 2), {k: (round(v_["value_cos"]["50"], 3) if v_["value_cos"] else None) for k, v_ in rep_out.items()})
    # ---- gate join ----------------------------------------------------------------------------
    gp = json.loads((C.RESULTS / "engram_gates_population.json").read_text())["positions"]
    want = defaultdict(list)
    for g in gp:
        want[(g["snapshot"], g["position"])].append(g)
    st = ST.store("historical")
    toks = st["arr"]["tokens"]
    gates_by_key = {}
    # key the recovered positions by sha1(int32 prefix) exactly as Cartography I did
    keyset = {}
    snaps = {}
    for g in gp:
        snaps.setdefault(g["snapshot"], []).append(g)
    # census side: hash every prefix of the populations the snapshots came from
    pops = {"viv_p4_math", "viv_p5_reasoning", "viv_p55_closure", "viv_p6_retrieval"}
    census_key = {}
    for r in st["recs"]:
        if r["population"] not in pops:
            continue
        h = hashlib.sha1()
        seq = np.asarray(toks[r["offset"]:r["offset"] + r["n"]], np.int32)
        for i in range(seq.size):
            h.update(seq[i:i + 1].tobytes())
            census_key.setdefault(h.copy().hexdigest(), r["offset"] + i)
    # recompute the Cartography I key for each gate record from its snapshot tape is not possible here
    # without reading snapshots again; instead the census key is matched against the gate record via
    # the snapshot token tapes recorded by the address verification (exact prefix joins).
    import native_state as N  # noqa: E402  (Cartography I reader; light read of tokens only)
    joined = []
    for snap, gl in snaps.items():
        f = None
        for sub in ("phase4", "phase5", "phase6/primed"):
            cand = C.SNAP / sub / snap
            if cand.exists():
                f = cand
                break
        if f is None:
            continue
        tape = np.asarray(N.read_light(str(f))["tokens"], np.int32)
        for g in gl:
            k = hashlib.sha1(tape[:g["position"] + 1].tobytes()).hexdigest()
            if k in census_key:
                joined.append((census_key[k], g))
    res["gate_join"]["gate_records"] = len(gp)
    res["gate_join"]["joined_positions"] = len(joined)
    if joined:
        K = np.load(CC.DATA / "historical.ple25_kept16.npy", mmap_mode="r")
        idx = np.array([j[0] for j in joined])
        Gm = np.array([j[1]["gate"] for j in joined])
        kb = np.unpackbits(np.asarray(K[idx]).view(np.uint8).reshape(-1, 2), axis=1, bitorder="little").astype(bool)
        nmiss = 16 - kb.sum(1)
        reg = st["arr"]["region"][idx]
        scaf = np.isin(reg, CC.SCAFFOLD_CODES)
        rows = np.asarray(st["rows"][idx])
        # census-wide event counts of each joined position's trigram row (head 8) as a frequency proxy
        allr = np.concatenate([np.asarray(ST.store(s)["rows"][:, 8]) for s in STORES])
        u, c = np.unique(allr, return_counts=True)
        freq = c[np.searchsorted(u, rows[:, 8])]
        out = {}
        for nm, sel in (("all", np.ones(len(idx), bool)), ("scaffold", scaf), ("content", ~scaf),
                        ("ple25_all16_retained", nmiss == 0), ("ple25_ge8_missing", nmiss >= 8),
                        ("trigram_row_freq_top_decile", freq >= np.percentile(freq, 90)),
                        ("trigram_row_freq_singleton", freq == 1)):
            if sel.sum():
                out[nm] = {"n": int(sel.sum()), "gate_median_by_stream": np.median(Gm[sel], 0).tolist()}
        out["spearman_log_gate_vs_log_freq_by_stream"] = [
            float(np.corrcoef(np.argsort(np.argsort(np.log(Gm[:, s]))), np.argsort(np.argsort(np.log(freq))))[0, 1]) for s in range(4)]
        res["gate_join"]["summary"] = out
        print("gates joined", len(joined), {k: (v["n"], np.round(v["gate_median_by_stream"], 4).tolist()) for k, v in out.items() if isinstance(v, dict)})
    res["notes"] = ["token-only quantities exclude the context gate; gates appear only where recovered natively",
                    "hyp_* replacements are hypothetical controls, not reproductions of PLE25's method",
                    "the conv input is RMS-normalised, so a replacement changes its direction, not its magnitude"]
    CC.write_json(CC.RESULTS / "geometry.json", res, script=__file__)


if __name__ == "__main__":
    main()
