"""Stage G (PROTOCOL.md §G) and §TS: GDN temporal co-adaptation after post-training, with Cartography IV's frozen,
precision-robust conventional instruments (aug = conv_nonzf + geo; no exact-zero feature), and the five registered
timescale-dependence comparisons.

Writes results/gdn_temporal.json, results/gdn_temporal_heads.json, results/timescale_dependence.json.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import anatomy as A  # noqa: E402

sys.path.insert(0, str(P.TCD / "scripts"))
import tc_common as TC  # noqa: E402,F401  (pins Cartography IV geometry module before other imports)
import geometry as G  # noqa: E402
import features as F  # noqa: E402
import tc_stats as S  # noqa: E402
import tc_data as TD  # noqa: E402
import acquire as Q  # noqa: E402
import metrics as M  # noqa: E402

np = P.np
FCACHE = P.CACHE / "gdn_features"
IDX = {n: G.MAT_NAMES.index(n) for n in ("spec_aniso_log_l1_over_median", "colcorr_top_share", "rowenergy_gini")}


def gdn_arrays(key: str, L: int):
    pre = A.gdn_prefix(L)
    if key == "stock":
        qkv, z = P.stock_raw(pre + "in_proj_qkv.weight"), P.stock_raw(pre + "in_proj_z.weight")
    else:
        qkv, z = Q.deriv_u16(key, pre + "in_proj_qkv.weight"), Q.deriv_u16(key, pre + "in_proj_z.weight")
    return P.bf16_f32(qkv), P.bf16_f32(z)


def layer_features(args):
    key, L = args
    path = FCACHE / key / f"L{L}.npz"
    if path.exists():
        z = np.load(path)
        return L, {k: z[k] for k in z.files}
    with F.threadpool_limits(2):
        qkv, zz = gdn_arrays(key, L)
        ts = A.gdn_head_slices(qkv, zz)
        out = {f"conv:{n}": F.conventional(a) for n, a in ts}
        geo = G.layer_geometry(ts)
        for n in geo["mat"]:
            out[f"geo:{n}"] = geo["mat"][n]
        for j in range(A.NV):
            out[f"cross:v{j}"] = G.head_cross(geo, j, j % A.NK)
        for n, a in ts:
            s = np.linalg.svd(np.asarray(a, np.float64), compute_uv=False)
            out[f"stable_rank:{n}"] = np.array((s ** 2).sum() / s[0] ** 2)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **out)
    return L, out


def assemble(key: str, meta: dict) -> dict:
    with ProcessPoolExecutor(6) as ex:
        feats = dict(ex.map(layer_features, [(key, L) for L in A.GDN_LAYERS]))
    X = {"conv_nonzf": [], "geo": [], "sr_v": [], "sr_z": []}
    mats = {r: [] for r in ("v", "z")}
    for L, j, g in zip(meta["layer"], meta["head"], meta["g"]):
        s = feats[int(L)]
        sel = [f"q{g}", f"k{g}", f"v{j}", f"z{j}"]
        X["conv_nonzf"].append(np.concatenate([s[f"conv:{n}"][:-1] for n in sel]))
        X["geo"].append(np.concatenate([s[f"geo:{n}"] for n in sel] + [s[f"cross:v{j}"]]))
        X["sr_v"].append(float(s[f"stable_rank:v{j}"]))
        X["sr_z"].append(float(s[f"stable_rank:z{j}"]))
        for r in ("v", "z"):
            mats[r].append(s[f"geo:{r}{j}"])
    out = {k: np.asarray(v) for k, v in X.items()}
    out.update({f"geo_{r}": np.asarray(v) for r, v in mats.items()})
    return out


def log10_h0(key: str) -> tuple[np.ndarray, dict]:
    ys, eq = [], {}
    for L in A.GDN_LAYERS:
        pre = A.gdn_prefix(L)
        if key == "stock":
            au, du = P.stock_raw(pre + "A_log"), P.stock_raw(pre + "dt_bias")
        else:
            au, du = Q.deriv_u16(key, pre + "A_log"), Q.deriv_u16(key, pre + "dt_bias")
            eq[L] = {"A_log_identical_heads": int((au == P.stock_raw(pre + "A_log")).sum()),
                     "dt_bias_identical_heads": int((du == P.stock_raw(pre + "dt_bias")).sum())}
        a, d = M.f64(au), M.f64(du)
        h0 = np.log(2) / (np.exp(a) * np.logaddexp(0, d))
        ys += [float(np.log10(h0[A.hf_value_head(j)])) for j in range(A.NV)]
    return np.asarray(ys), eq


def within_layer_spearmans(y, p, layer):
    return np.array([F.spearman(y[layer == L], p[layer == L]) for L in np.unique(layer)])


def boot_mean(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, np.float64)
    v = [x[rng.integers(0, x.size, x.size)].mean() for _ in range(n)]
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))]


def main():
    t0 = time.time()
    meta = TD.heads_meta("qwen4")
    layer, outer = meta["layer"], meta["outer"]
    ys, _ = log10_h0("stock")
    iv_y = meta["y"]
    Xs = assemble("stock", meta)
    Xiv = TD.assemble("qwen4", "bf16", theta_conds=())
    checks = {"stock_y_hf_vs_iv_max_abs": float(np.abs(ys - iv_y).max()),
              "stock_aug_features_vs_iv_cache_max_abs": float(max(np.abs(Xs["conv_nonzf"] - Xiv["conv_nonzf"]).max(),
                                                                  np.abs(Xs["geo"] - Xiv["geo"]).max()))}
    aug_s = [Xs["conv_nonzf"], Xs["geo"]]
    # stock held-layer OOF with the IV pipeline (reproduces IV stage C 'heldout_pred_aug')
    p_s_oof = F.cv_predict(aug_s, ys, outer, layer)
    ivh = {(h["layer"], h["value_head_gguf"]): h["heldout_pred_aug"] for h in TC.read_json("stage_c_heads.json")["heads"]}
    checks["stock_oof_vs_iv_stage_c_max_abs"] = float(np.abs(p_s_oof - np.array([ivh[(int(L), int(j))] for L, j in zip(layer, meta["head"])])).max())
    frozen_all = S.FrozenRidge().fit(aug_s, ys, layer)
    p_s_all = frozen_all.predict(aug_s)
    resid_sd = float(np.std(ys - p_s_oof))
    out = {"checks": checks, "stock": {**S.summary(ys, p_s_oof, layer), "oof_residual_sd": resid_sd}}
    heads_out = []
    ts_out = {}
    pvals = {}
    for di, d in enumerate(P.DERIVS):
        need = [A.gdn_prefix(L) + s for L in A.GDN_LAYERS for s in ("in_proj_qkv.weight", "in_proj_z.weight", "out_proj.weight", "A_log", "dt_bias")]
        if not all(Q.tensor_complete(d, n) for n in need):
            out[d] = {"status": "insufficient coverage: GDN tensors not fully known"}
            continue
        yd, eq = log10_h0(d)
        Xd = assemble(d, meta)
        aug_d = [Xd["conv_nonzf"], Xd["geo"]]
        temporal_unchanged = all(v["A_log_identical_heads"] == A.NV and v["dt_bias_identical_heads"] == A.NV for v in eq.values())
        geom_unchanged = bool(np.array_equal(Xd["geo"], Xs["geo"]) and np.array_equal(Xd["conv_nonzf"], Xs["conv_nonzf"]))
        # G3: frozen stock predictor per outer fold, applied to held stock and derivative heads
        p_d_frozen = np.empty_like(ys)
        for g in np.unique(outer):
            tr, te = outer != g, outer == g
            fr = S.FrozenRidge().fit([B[tr] for B in aug_s], ys[tr], layer[tr])
            p_d_frozen[te] = fr.predict([B[te] for B in aug_d])
        rho_s = within_layer_spearmans(ys, p_s_oof, layer)
        rho_d = within_layer_spearmans(yd, p_d_frozen, layer)
        dr = rho_d - rho_s
        ci = boot_mean(dr, seed=801 + di)
        outcome_de = "D_weakens" if ci[1] < 0 else ("E_strengthens" if ci[0] > 0 else "no_detectable_change")
        p_d_all = frozen_all.predict(aug_d)
        # G4: within-derivative held-layer refit
        p_dd_oof = F.cv_predict(aug_d, yd, outer, layer)
        # G5: shared-q/k pairs (GGUF j, j+16)
        a_idx = np.where(meta["head"] < 16)[0]
        b_idx = np.array([np.where((layer == layer[i]) & (meta["head"] == meta["head"][i] + 16))[0][0] for i in a_idx])
        pl = layer[a_idx]

        def pair_rho(y, p):
            return F.spearman(y[a_idx] - y[b_idx], p[a_idx] - p[b_idx])
        pr_s, pr_d = pair_rho(ys, p_s_oof), pair_rho(yd, p_d_frozen)
        rng = np.random.default_rng(803 + di)
        ul = np.unique(pl)
        bs = []
        for _ in range(2000):
            pick = rng.choice(ul, ul.size, replace=True)
            ii = np.concatenate([np.where(pl == L)[0] for L in pick])
            ya, yb, pa, pb = ys[a_idx][ii], ys[b_idx][ii], p_s_oof[a_idx][ii], p_s_oof[b_idx][ii]
            yda, ydb, pda, pdb = yd[a_idx][ii], yd[b_idx][ii], p_d_frozen[a_idx][ii], p_d_frozen[b_idx][ii]
            bs.append(F.spearman(yda - ydb, pda - pdb) - F.spearman(ya - yb, pa - pb))
        # G1/G2 head table
        stock_rel = {}
        for k, (L, j) in enumerate(zip(layer, meta["head"])):
            row = {"unit_id": f"qwen4.blk.{int(L)}.gdn.vhead.{int(j)}", "subject": d, "layer": int(L), "value_head_gguf": int(j),
                   "value_head_hf": int(A.hf_value_head(int(j))), "key_head": int(j % 16),
                   "log10_h0_stock": float(ys[k]), "log10_h0_released": float(yd[k]), "delta_log10_h0": float(yd[k] - ys[k]),
                   "frozen_pred_stock_oof": float(p_s_oof[k]), "frozen_pred_released_oof": float(p_d_frozen[k]),
                   "frozen_allstock_pred_stock": float(p_s_all[k]), "frozen_allstock_pred_released": float(p_d_all[k]),
                   "delta_frozen_pred_in_stock_resid_sd": float((p_d_all[k] - p_s_all[k]) / resid_sd),
                   "residual_stock": float(ys[k] - p_s_oof[k]), "residual_released": float(yd[k] - p_d_frozen[k]),
                   "within_derivative_refit_oof": float(p_dd_oof[k]),
                   "stable_rank_v_stock": float(Xs["sr_v"][k]), "stable_rank_v_released": float(Xd["sr_v"][k]),
                   "stable_rank_z_stock": float(Xs["sr_z"][k]), "stable_rank_z_released": float(Xd["sr_z"][k])}
            for r in ("v", "z"):
                for nm, ix in IDX.items():
                    row[f"{nm}_{r}_stock"] = float(Xs[f"geo_{r}"][k][ix])
                    row[f"{nm}_{r}_released"] = float(Xd[f"geo_{r}"][k][ix])
            heads_out.append(row)
        out[d] = {"G1_decay": {"temporal_parameters_bitwise_unchanged_all_heads": temporal_unchanged, "per_layer_identity": eq,
                               "delta_log10_h0": {**M.q(np.abs(yd - ys), (0.5, 0.9, 1.0)), "n_heads_changed": int((yd != ys).sum())}},
                  "G2_geometry_bitwise_unchanged": geom_unchanged,
                  "outcome_ABC": ("A" if temporal_unchanged and geom_unchanged else "B" if temporal_unchanged else "C" if not geom_unchanged else "temporal_only"),
                  "G3_frozen_stock_predictor": {"mean_within_layer_spearman_stock": float(rho_s.mean()),
                                                "mean_within_layer_spearman_released": float(rho_d.mean()),
                                                "delta_rho_mean": float(dr.mean()), "delta_rho_ci95_layer_bootstrap": ci,
                                                "outcome_DE": outcome_de,
                                                "r2_stock_oof": F.r2(ys, p_s_oof), "r2_released_frozen": F.r2(yd, p_d_frozen),
                                                "pooled_within_spearman_stock": S.within_spearman(ys, p_s_oof, layer),
                                                "pooled_within_spearman_released": S.within_spearman(yd, p_d_frozen, layer),
                                                "delta_prediction_allstock_model_in_resid_sd": M.q(np.abs(p_d_all - p_s_all) / resid_sd, (0.5, 0.9, 1.0)),
                                                "residual_change": M.q(np.abs((yd - p_d_frozen) - (ys - p_s_oof)), (0.5, 0.9, 1.0))},
                  "G4_within_derivative_refit": {**S.summary(yd, p_dd_oof, layer), "stock_reference": S.summary(ys, p_s_oof, layer)["within_layer_spearman_pooled"]},
                  "G5_shared_qk_pairs": {"spearman_dy_dp_stock": float(pr_s), "spearman_dy_dp_released": float(pr_d),
                                         "delta": float(pr_d - pr_s), "delta_ci95_layer_bootstrap": [float(np.quantile(bs, 0.025)), float(np.quantile(bs, 0.975))]}}
        # §TS: five registered comparisons
        hd = {(h["layer"], h["value_head_gguf"]): h for h in P.read_json("gdn_head_deltas.json")[d]}
        rel_v = np.array([hd[(int(L), int(j))]["rel_v"] for L, j in zip(layer, meta["head"])])
        rel_z = np.array([hd[(int(L), int(j))]["rel_z"] for L, j in zip(layer, meta["head"])])
        rel_o = np.array([hd[(int(L), int(j))]["rel_out"] for L, j in zip(layer, meta["head"])])
        n0 = {r: np.log(np.array([hd[(int(L), int(j))][f"fro_w0_{r}"] for L, j in zip(layer, meta["head"])])) for r in ("v", "z", "out")}
        dsr = Xd["sr_v"] - Xs["sr_v"]
        dcc = Xd["geo_v"][:, IDX["colcorr_top_share"]] - Xs["geo_v"][:, IDX["colcorr_top_share"]]

        def resid(x, c):
            r = np.empty_like(x)
            for L in np.unique(layer):
                m = layer == L
                X1 = np.c_[np.ones(m.sum()), c[m]]
                b = np.linalg.lstsq(X1, x[m], rcond=None)[0]
                r[m] = x[m] - X1 @ b
            return r
        tests = {"T1_rel_v_displacement": resid(rel_v, n0["v"]), "T2_rel_z_displacement": resid(rel_z, n0["z"]),
                 "T3_rel_out_displacement": resid(rel_o, n0["out"]), "T4_delta_v_stable_rank": dsr,
                 "T5_delta_v_colcorr_top_share": dcc}
        raw = {"T1_rel_v_displacement": rel_v, "T2_rel_z_displacement": rel_z, "T3_rel_out_displacement": rel_o}
        ts = {}
        for ti, (k, x) in enumerate(tests.items()):
            if np.allclose(x, 0) and (k not in raw or np.allclose(raw[k], 0)):
                ts[k] = {"undefined": "metric identically zero (unchanged)"}
                continue
            wl = within_layer_spearmans(x, ys, layer)
            obs = float(np.nanmean(wl))
            rng = np.random.default_rng(901 + ti + 10 * di)
            null = np.empty(5000)
            idx = {L: np.where(layer == L)[0] for L in np.unique(layer)}
            for b in range(5000):
                yp = ys.copy()
                for ii in idx.values():
                    yp[ii] = ys[ii][rng.permutation(ii.size)]
                null[b] = np.nanmean(within_layer_spearmans(x, yp, layer))
            p2 = (1 + int((np.abs(null) >= abs(obs)).sum())) / 5001
            pair = F.spearman(x[a_idx] - x[b_idx], ys[a_idx] - ys[b_idx])
            ts[k] = {"mean_within_layer_spearman": obs, "ci95_layer_bootstrap": boot_mean(wl[~np.isnan(wl)], seed=950 + ti + 10 * di),
                     "p_two_sided_within_layer_permutation": p2, "n_perm": 5000, "pairs_spearman_descriptive": float(pair),
                     "unresidualised_mean_within_layer_spearman": float(np.nanmean(within_layer_spearmans(raw[k], ys, layer))) if k in raw else None}
            pvals[f"{d}:{k}"] = p2
        ts_out[d] = ts
        print(d, out[d]["outcome_ABC"], outcome_de, f"{time.time() - t0:.0f}s", flush=True)
    adj = S.holm(pvals) if pvals else {}
    for key, p in adj.items():
        d, k = key.split(":")
        ts_out[d][k]["p_holm_10"] = p
    P.write_json("gdn_temporal.json", out, __file__)
    P.write_json("gdn_temporal_heads.json", {"heads": heads_out}, __file__)
    P.write_json("timescale_dependence.json", {"tests": ts_out, "family_size": len(pvals),
                                               "controls": "within-layer statistics (depth); T1-T3 residualised within layer on log stock Frobenius norm (magnitude); rounding floors reported in delta atlas",
                                               "note": "No semantic roles are assigned to short- or long-lived heads."}, __file__)


if __name__ == "__main__":
    main()
