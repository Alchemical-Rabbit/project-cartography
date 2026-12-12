"""Stage F: Engram representation qualification (PROTOCOL.md §3, §4). Exploratory; no Engram row is replaced.

Seven populations x 64 physical rows of per_layer_token_embd (BF16), from the Cartography II census stores:
  frequent_bigram     geometry.class_rows 'frequent_shared' (>= 4 task categories), bigram heads, top by count
  rare_trigram        geometry.class_rows 'rare_specific' (seen once), trigram heads, seeded
  ple25_retained      addressed assay rows whose PLE25 bit is set, 4 per head
  ple25_omitted       addressed assay rows whose PLE25 bit is clear, 4 per head
  binding_python      rows at list_state alias/copy binding statements, python raw renderings, top by count
  matched_random_used addressed assay rows, head distribution matched to binding_python, seeded
  lexical_variant_js  rows at the same binding statements in javascript raw renderings, not used by python
Each row is a (1 x 128) tensor in its own window (isolated). Controls: zero vs embed_tokens LAPE, batched
context (64 rows as one 64 x 128 tensor), decoder reconstruction.
Writes results/stage_f_engram.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402

sys.path.insert(0, str(W.CARTO / "engram_census" / "scripts"))
import theta_runtime as TR  # noqa: E402
import atlas_lib as AL  # noqa: E402
import features as F  # noqa: E402
import lape_rules as LR  # noqa: E402
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import geometry as GEO  # noqa: E402
import groups as G  # noqa: E402
import engram as EN  # noqa: E402  (Cartography I/II Engram helpers, read-only)

EXTRA = {"protocol_sha256": AL.PROTOCOL_SHA}
N = 64
SEED = 20261211


def populations() -> dict:
    rng = np.random.default_rng(SEED)
    cls, _ = GEO.class_rows(np.random.default_rng(GEO.SEED))
    head = GEO.head_of
    P = {}
    fs = np.asarray(cls["frequent_shared"]); P["frequent_bigram"] = fs[head(fs) < 8][:N]
    rs = np.asarray(cls["rare_specific"]); rs = rs[head(rs) >= 8]
    P["rare_trigram"] = np.sort(rng.choice(rs, N, replace=False))
    st = ST.store("assays")
    rows = np.asarray(st["rows"])
    used = np.unique(rows.ravel())
    bits = np.unpackbits(np.frombuffer((CC.EXTERNAL / "ple25" / "donor-tool-prompts-25.bits").read_bytes(), np.uint8), bitorder="little")
    hu = head(used)
    for name, keep in (("ple25_retained", 1), ("ple25_omitted", 0)):
        sel = [rng.choice(used[(hu == h) & (bits[used] == keep)], N // 16, replace=False) for h in range(16)]
        P[name] = np.sort(np.concatenate(sel))
    bmask = G.binding_mask()
    lang = np.zeros(bmask.size, np.int8)
    for r in st["recs"]:
        if r["family"] == "list_state" and r.get("channel") == "raw":
            lang[r["offset"]:r["offset"] + r["n"]] = 1 if r["language"] == "python" else 2
    py_rows = rows[bmask & (lang == 1)].ravel(); js_rows = rows[bmask & (lang == 2)].ravel()
    up, cp = np.unique(py_rows, return_counts=True)
    P["binding_python"] = up[np.argsort(-cp, kind="stable")[:N]]
    uj, cj = np.unique(js_rows, return_counts=True)
    m = ~np.isin(uj, up)
    P["lexical_variant_js"] = uj[m][np.argsort(-cj[m], kind="stable")[:N]]
    hb = head(P["binding_python"])
    taken = np.concatenate(list(P.values()))
    pool = used[~np.isin(used, taken)]
    hp = head(pool)
    P["matched_random_used"] = np.sort(np.concatenate([rng.choice(pool[hp == h], int((hb == h).sum()), replace=False) for h in range(16)]))
    for k, v in P.items():
        assert v.size == N, (k, v.size)
    return {k: np.asarray(v, np.int64) for k, v in P.items()}


def loo_centroid_acc(X, lab):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    ok = 0
    for i in range(len(Z)):
        m = np.ones(len(Z), bool); m[i] = False
        cents = {c: Z[m & (lab == c)].mean(0) for c in np.unique(lab)}
        ok += min(cents, key=lambda c: np.linalg.norm(Z[i] - cents[c])) == lab[i]
    return ok / len(Z)


def main(full: bool = False):
    """full=False (default): contract-only qualification of the tensor class (PROTOCOL §8 baseline stop after P1 —
    no conditional extension): 16 frequent-bigram + 16 rare-trigram rows. full=True: the 7 x 64 population atlas."""
    P = populations()
    names = list(P)
    rows = np.concatenate([P[k] for k in names]); lab = np.repeat(np.arange(len(names)), N)
    if not full:
        keep = (lab <= 1) & (np.tile(np.arange(N), len(names)) < 16)
        rows, lab = rows[keep], lab[keep]
    heads = GEO.head_of(rows)
    V = CC.C.tensor_rows_f32("per_layer_token_embd.weight", rows, "bf16").astype(np.float32)   # (448, 128)
    th = TR.Theta("200M")
    zero = th.zero_lape()
    emb = th.lape_vector(LR.engram_string())
    Z0, ZE, conv, rp = [], [], [], []
    path = W.CACHE / th.tag / f"engram_isolated_{'full' if full else 'contract'}.npz"
    if path.exists():
        z = np.load(path); Z0, ZE = z["Z0"], z["ZE"]
    else:
        for i in range(len(rows)):
            Z0.append(th.encode([("r", V[i:i + 1])], {"r": zero}).pooled(0))
            if i % 4 == 0:      # LAPE sensitivity on every 4th row
                ZE.append(th.encode([("r", V[i:i + 1])], {"r": emb}).pooled(0))
            else:
                ZE.append(np.full(128, np.nan))
        Z0, ZE = np.array(Z0, np.float64), np.array(ZE, np.float64)
        np.savez_compressed(path, Z0=Z0, ZE=ZE, rows=rows)
    raw = V.astype(np.float64)
    rp = np.array([F.random_projection(V[i:i + 1]) for i in range(len(rows))])
    stats = np.array([[r.mean(), r.std(), np.abs(r).max(), np.linalg.norm(r), *np.quantile(r, [0.05, 0.5, 0.95]),
                       float(((r - r.mean()) ** 3).mean() / r.std() ** 3), float(((r - r.mean()) ** 4).mean() / r.std() ** 4)] for r in raw])
    res = {"mode": "full 7 x 64 atlas" if full else "contract-only (PROTOCOL §8 baseline stop): 16 frequent-bigram + 16 rare-trigram rows",
           "populations_defined": {k: {"n": N, "heads": np.bincount(GEO.head_of(v), minlength=16).tolist(), "rows_first8": v[:8].tolist()} for k, v in P.items()},
           "geometry": "isolated: each row its own (1x128) tensor and window; zero LAPE primary"}
    # static projected value of each row: its head's 128-column block of ple_value (BF16) applied to the row
    Wv = EN.weights("bf16")["value"].astype(np.float64)                        # (2048, 2048) over the 16 x 128 concat
    pv = np.stack([Wv[:, h * 128:(h + 1) * 128] @ r for h, r in zip(heads, raw)])
    hm = np.load(W.CARTO / "engram_census" / "data" / "head_stats.npz")["mean"].astype(np.float64)
    raw_hc = raw - hm[heads]                                                  # common head-mean component removed
    bucket = ((rows - CC.OFFSETS[heads]) / CC.SIZES[heads].astype(np.float64))[:, None]
    feats = {"theta": Z0, "raw_row": raw, "raw_head_centred": raw_hc, "projected_value": pv, "random_projection": rp,
             "row_stats": stats, "row_norm_only": np.linalg.norm(raw, axis=1)[:, None], "bucket_position_only(control)": bucket}
    res["rows_encoded"] = {names[i]: rows[lab == i].tolist() for i in np.unique(lab)}
    # population discrimination (exploratory; full mode only)
    disc = {} if not full else {f: {"7way_loo_centroid_acc(chance 0.143)": loo_centroid_acc(X, lab)} for f, X in feats.items()}
    for a, b in (() if not full else (("ple25_retained", "ple25_omitted"), ("binding_python", "matched_random_used"),
                 ("binding_python", "lexical_variant_js"), ("frequent_bigram", "rare_trigram"))):
        ha = set(heads[lab == names.index(a)]); hb = set(heads[lab == names.index(b)])
        m = np.isin(lab, [names.index(a), names.index(b)]) & np.isin(heads, list(ha & hb))   # head-matched
        for f, X in feats.items():
            disc[f][f"{a}_vs_{b}(shared heads only, n={int(m.sum())}, chance~0.5)"] = loo_centroid_acc(X[m], lab[m])
    for f, X in (feats.items() if full else ()):
        disc[f]["head_identity_16way(chance 0.0625)"] = loo_centroid_acc(X, heads)
    if full:
        res["discrimination_loo_nearest_centroid"] = disc
    # is theta a monotone re-description of raw geometry?
    iu = np.triu_indices(len(rows), 1)
    def pd(X):
        return np.linalg.norm(X[:, None] - X[None], axis=-1)[np.triu_indices(len(X), 1)]
    craw = 1 - (raw / np.linalg.norm(raw, axis=1, keepdims=True)) @ (raw / np.linalg.norm(raw, axis=1, keepdims=True)).T
    res["pairwise_distance_spearman"] = {"theta_vs_raw_euclid": W.spearman(pd(Z0), pd(raw)), "theta_vs_raw_cosine": W.spearman(pd(Z0), craw[iu]),
                                         "theta_vs_raw_head_centred": W.spearman(pd(Z0), pd(raw_hc)),
                                         "theta_vs_projected_value": W.spearman(pd(Z0), pd(pv)),
                                         "raw_vs_projected_value": W.spearman(pd(raw), pd(pv)),
                                         "rp_vs_raw_euclid": W.spearman(pd(rp), pd(raw))}
    # within-head versions (removes head identity / n-gram order from the comparison)
    wh = {"theta_vs_raw": [], "theta_vs_projected_value": [], "raw_vs_projected_value": []}
    for h in range(16):
        m = heads == h
        if m.sum() < 8:
            continue
        iu_h = np.triu_indices(int(m.sum()), 1)
        dd = lambda X: np.linalg.norm(X[m][:, None] - X[m][None], axis=-1)[iu_h]  # noqa: E731
        wh["theta_vs_raw"].append(W.spearman(dd(Z0), dd(raw)))
        wh["theta_vs_projected_value"].append(W.spearman(dd(Z0), dd(pv)))
        wh["raw_vs_projected_value"].append(W.spearman(dd(raw), dd(pv)))
    res["pairwise_distance_spearman_within_head_median"] = {k: (float(np.median(v)) if v else None) for k, v in wh.items()}
    res["theta_norm_vs_row_norm_spearman"] = W.spearman(np.linalg.norm(Z0, axis=1), np.linalg.norm(raw, axis=1))
    # theta predictable from raw row (cross-validated linear R2 per latent dim, grouped by population)
    if full:
        pr = [F.r2(Z0[:, d], F.cv_predict([raw], Z0[:, d], lab, lab, k=16)) for d in range(0, 128, 8)]
        res["theta_dims_r2_from_raw_row_pca16_cv"] = W.q(pr, (0, 50, 100))
    # LAPE sensitivity (every 4th row)
    m = ~np.isnan(ZE[:, 0])
    dbr = np.median(pd(Z0[m]))
    res["lape_zero_vs_embed_tokens"] = {"string": LR.engram_string(), "median_displacement_over_median_between_row": float(np.median(np.linalg.norm(ZE[m] - Z0[m], axis=1)) / dbr)}
    # context control: one population's rows as a single (n x 128) tensor (n tokens in one window). These rows are
    # not adjacent hash buckets and the joint latent is never interpreted as an association.
    ctx = {}
    rec = {}
    for k in ("frequent_bigram", "rare_trigram"):
        i = names.index(k)
        Vk = V[lab == i]
        e = th.encode([("rows", Vk)], {"rows": zero})
        tl = e.token_latents(0).astype(np.float64)
        iso = Z0[lab == i]
        ctx[k] = float(np.median(np.linalg.norm(tl - iso, axis=1)) / np.median(pd(iso)))
        recb, _ = th.decode(e, [("rows", Vk)], {"rows": zero})
        rec[f"{k}_batched"] = TR.recon_metrics(Vk, recb[0])
    res["context_batched_vs_isolated_displacement_over_between_row"] = ctx
    # reconstruction of isolated rows (first 16 of frequent_bigram)
    iso_rec = []
    for j in np.flatnonzero(lab == 0)[:16]:
        e = th.encode([("r", V[j:j + 1])], {"r": zero})
        rr, _ = th.decode(e, [("r", V[j:j + 1])], {"r": zero})
        iso_rec.append(TR.recon_metrics(V[j:j + 1], rr[0])["r2"])
    rec["frequent_bigram_isolated_r2"] = W.q(iso_rec, (0, 50, 100))
    res["reconstruction"] = rec
    # quantization control: the stock IQ4_NL table rows of the first population
    j0 = np.flatnonzero(lab == 0)
    Vq = CC.C.tensor_rows_f32("per_layer_token_embd.weight", rows[j0], "q4").astype(np.float32)
    Zq = np.array([th.encode([("r", Vq[i:i + 1])], {"r": zero}).pooled(0) for i in range(len(j0))], np.float64)
    res["quantization_iq4nl_vs_bf16"] = {"theta_displacement_over_between_row": float(np.median(np.linalg.norm(Zq - Z0[j0], axis=1)) / np.median(pd(Z0[j0]))),
                                         "raw_rel_err_median": float(np.median(np.linalg.norm(Vq - V[j0], axis=1) / np.linalg.norm(V[j0], axis=1)))}
    W.write_json("stage_f_engram.json", res, __file__, EXTRA)


if __name__ == "__main__":
    main(full="--full" in sys.argv)
