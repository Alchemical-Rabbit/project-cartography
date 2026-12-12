"""Stage F (PROTOCOL.md §F): frozen Qwen4 -> Qwen3-Next transfer of the timescale predictors (no refit).

Writes results/stage_f_transfer.json, results/stage_f_heads.json and results/stage_f_frozen_models.npz.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tc_common as T  # noqa: E402
import tc_data as TD  # noqa: E402
import tc_stats as S  # noqa: E402
import features as F  # noqa: E402


def sets_for(X: dict, Xn: dict, meta: dict) -> dict:
    aug = [X["conv_nonzf"], X["geo"]]
    s = {"rel_depth": [meta["rel_depth"][:, None]], "conv": [X["conv"]], "aug": aug, "theta": [X["theta_P"]], "rp": [X["rp"]],
         "conv+theta": [X["conv"], X["theta_P"]], "aug+theta": aug + [X["theta_P"]]}
    for sd in TD.RP_SEEDS:
        s[f"aug+rp{sd}"] = aug + [X[f"rp{sd}"]]
    s["aug+rp"] = aug + [X["rp"]]
    # prespecified sensitivity: z excluded (z gate is sigmoid in Qwen4, silu in Qwen3-Next)
    augn = [Xn["conv_nonzf"], Xn["geo_qkv"]]
    s["aug_noz"] = augn
    s["theta_noz"] = [Xn["theta_P"]]
    s["aug+theta_noz"] = augn + [Xn["theta_P"]]
    return s


def assemble_all(subject):
    import geometry as G
    X = TD.assemble(subject, "bf16", theta_conds=("P",))
    Xn = TD.assemble(subject, "bf16", theta_conds=("P",), roles=("q", "k", "v"))
    # geo for q,k,v only: per-matrix features of q,k,v plus cross features not involving z
    keep_cross = [i for i, c in enumerate(G.CROSS_NAMES) if "z" not in c.split("_")[1]]
    n_mat = 3 * len(G.MAT_NAMES)
    Xn["geo_qkv"] = np.hstack([Xn["geo"][:, :n_mat], Xn["geo"][:, n_mat:][:, keep_cross]])
    return X, Xn, [G.CROSS_NAMES[i] for i in keep_cross]


def calib(y, p) -> dict:
    b, a = np.polyfit(p, y, 1)
    return {"mean_bias_pred_minus_true": float(np.mean(p - y)), "slope_y_on_pred": float(b), "intercept_y_on_pred": float(a),
            "pred_sd_over_true_sd": float(p.std() / y.std())}


def main():
    m4, m3 = TD.heads_meta("qwen4"), TD.heads_meta("qwen3next")
    X4, X4n, kept = assemble_all("qwen4")
    X3, X3n, _ = assemble_all("qwen3next")
    s4, s3 = sets_for(X4, X4n, m4), sets_for(X3, X3n, m3)
    y4, y3, L4, L3 = m4["y"], m3["y"], m4["layer"], m3["layer"]
    res = {"train": {"subject": "qwen4", "n_heads": int(y4.size)}, "test": {"subject": "qwen3next", "n_heads": int(y3.size)},
           "z_excluded_cross_features_kept": kept,
           "frozen": ["feature extraction", "LAPE string", "orientation", "window geometry (P)", "standardization", "PCA",
                      "ridge alpha and coefficients", "target units log10 tokens", "prediction procedure"],
           "target_side_standardization_on_test": False}
    # sanity: FrozenRidge reproduces Cartography III fit_predict on stacked arrays (train = Qwen4, test = Qwen3-Next)
    fr = S.FrozenRidge().fit(s4["aug+theta"], y4, L4)
    stacked = [np.vstack([a, b]) for a, b in zip(s4["aug+theta"], s3["aug+theta"])]
    ys = np.concatenate([y4, np.zeros_like(y3)])
    gs = np.concatenate([L4, L3 + 1000])
    with F.threadpool_limits(1):
        ref = F.fit_predict(stacked, ys, np.arange(y4.size), np.arange(y4.size, ys.size), gs)
    res["check_frozenridge_equals_fit_predict_max_abs"] = float(np.abs(fr.predict(s3["aug+theta"]) - ref).max())
    models, preds, out = {}, {}, {}
    for name in s4:
        m = S.FrozenRidge().fit(s4[name], y4, L4)
        models.update(m.arrays(name))
        p = m.predict(s3[name])
        preds[name] = p
        out[name] = {"alpha": m.alpha, **S.summary(y3, p, L3), **calib(y3, p),
                     "spearman_ci95_layer_bootstrap": S.boot(y3, [p], L3, lambda yy, pp: S.SPEAR(yy, pp[0]))}
    res["frozen_transfer"] = out
    f1 = {"F1a_aug": S.frozen_assoc(y3, preds["aug"], L3, 10000, seed=601),
          "F1b_aug+theta": S.frozen_assoc(y3, preds["aug+theta"], L3, 10000, seed=602)}
    adj = S.holm({k: v["p_value"] for k, v in f1.items()})
    for k, nm in (("F1a_aug", "aug"), ("F1b_aug+theta", "aug+theta")):
        f1[k]["p_holm"] = adj[k]
        f1[k]["within_spearman_ci95_layer_bootstrap"] = out[nm]["within_spearman_ci95_layer_bootstrap"]
        f1[k]["transfers_in_ranking"] = bool(adj[k] < 0.05 and out[nm]["within_spearman_ci95_layer_bootstrap"][0] > 0)
    res["F1_registered"] = f1
    res["F2_theta_increment_in_transfer"] = {"delta_r2": S.paired_delta(y3, preds["aug"], preds["aug+theta"], L3),
                                             "delta_within_spearman": S.paired_delta(y3, preds["aug"], preds["aug+theta"], L3, "within"),
                                             "z_excluded_delta_within_spearman": S.paired_delta(y3, preds["aug_noz"], preds["aug+theta_noz"], L3, "within")}
    # descriptive N4 for every other set (no Holm)
    n4 = {}
    for i, (k, p) in enumerate(preds.items()):
        if np.allclose(S.center_by(p, L3), 0):
            n4[k] = {"p_value": None, "note": "undefined: predictor is constant within layer (no within-layer ranking)"}
        else:
            a = S.frozen_assoc(y3, p, L3, 2000, seed=650 + i)
            n4[k] = {"observed": a["observed"], "p_value": a["p_value"], "at_permutation_floor": a["at_permutation_floor"]}
    res["N4_all_sets_descriptive"] = n4
    # F-recal: separately labelled target-model recalibration (affine, held-layer CV on Qwen3-Next)
    rec = {}
    outer3 = m3["outer"]
    for name in ("conv", "aug", "theta", "aug+theta", "aug_noz", "aug+theta_noz"):
        pr = np.empty_like(y3)
        for g in np.unique(outer3):
            tr, te = outer3 != g, outer3 == g
            b, a = np.polyfit(preds[name][tr], y3[tr], 1)
            pr[te] = a + b * preds[name][te]
        rec[name] = {"r2_recalibrated": F.r2(y3, pr), "label": "target-model recalibration (not zero-shot)"}
    res["F_recal_separately_labelled"] = rec
    # per-layer error (aug+theta, aug)
    res["per_layer"] = {int(L): {k: {"mean_error": float(np.mean(preds[k][L3 == L] - y3[L3 == L])),
                                      "rmse": float(np.sqrt(np.mean((preds[k][L3 == L] - y3[L3 == L]) ** 2))),
                                      "spearman_within": float(S.SPEAR(y3[L3 == L], preds[k][L3 == L]))} for k in ("aug", "aug+theta")}
                        for L in np.unique(L3)}
    np.savez_compressed(T.RESULTS / "stage_f_frozen_models.npz", **models)
    T.write_json("stage_f_transfer.json", res, __file__)
    rows = [{"unit_id": f"qwen3next.blk.{int(L)}.gdn.vhead.{int(h)}", "layer": int(L), "value_head": int(h), "log10_h0": float(yy),
             **{f"frozen_pred_{k}": float(preds[k][n]) for k in ("aug", "aug+theta", "conv", "theta", "aug_noz", "aug+theta_noz")}}
            for n, (L, h, yy) in enumerate(zip(L3, m3["head"], y3))]
    T.write_json("stage_f_heads.json", {"heads": rows}, __file__)


if __name__ == "__main__":
    main()
