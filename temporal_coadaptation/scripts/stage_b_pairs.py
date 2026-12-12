"""Stage B (PROTOCOL.md §B): value heads sharing one q/k head; head index; channel ordering.

  python stage_b_pairs.py qwen4        registered B1 (500 perms), B2-B4, registered B5   -> results/stage_b_pairs_qwen4.json
  (Qwen3-Next pair statistics are computed in stage_e_replication.py with 200 permutations.)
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


def pair_arrays(X: dict, meta: dict):
    """Rows of the (i=0, i=1) members of every (layer, g) pair, native sharing map."""
    idx0, idx1 = [], []
    for L in np.unique(meta["layer"]):
        for g in range(TD.NK):
            a = np.where((meta["layer"] == L) & (meta["g"] == g) & (meta["i"] == 0))[0]
            b = np.where((meta["layer"] == L) & (meta["g"] == g) & (meta["i"] == 1))[0]
            assert a.size == 1 and b.size == 1
            idx0.append(a[0]); idx1.append(b[0])
    idx0, idx1 = np.array(idx0), np.array(idx1)
    d = lambda A: A[idx0] - A[idx1]  # noqa: E731
    return idx0, idx1, d


def pair_analysis(subject: str, n_perm: int, X: dict | None = None) -> dict:
    meta = TD.heads_meta(subject)
    X = X or TD.assemble(subject, "bf16", theta_conds=("P",))
    y = meta["y"]
    idx0, idx1, d = pair_arrays(X, meta)
    dy = d(y)
    lay = meta["layer"][idx0]
    out = {"n_pairs": int(dy.size), "pairing": "native sharing map: heads (g, i=0) and (g, i=1) read key head g",
           "dy_definition": "log10 h0(i=0) - log10 h0(i=1)", "dy_abs_median": float(np.median(np.abs(dy)))}
    blocks = {"B1a_delta_aug_vside": [d(X["conv_vside"]), d(X["geo_vside"])],
              "B1b_delta_theta_vside": [d(X["theta_P_vside"])]}
    fam, preds = {}, {}
    for k, (name, bl) in enumerate(blocks.items()):
        fam[name], preds[name] = S.pair_test(bl, dy, lay, n_perm=n_perm, seed=200 + k)
    adj = S.holm({k: v["p_value"] for k, v in fam.items()})
    for k in fam:
        fam[k]["p_holm"] = adj[k]
        fam[k]["predicts"] = bool(adj[k] < 0.05 and fam[k]["spearman_ci95_layer_bootstrap"][0] > 0)
    out["B1"] = fam
    # B2 secondary: theta on top of aug (difference in out-of-fold Spearman, paired layer bootstrap)
    p_both = S.pair_cv(blocks["B1a_delta_aug_vside"] + blocks["B1b_delta_theta_vside"], dy, lay)
    f = lambda yy, pp: S.SPEAR(yy, pp[1]) - S.SPEAR(yy, pp[0])  # noqa: E731
    out["B2_theta_over_aug_vside"] = {"spearman_aug": fam["B1a_delta_aug_vside"]["observed"],
                                      "spearman_aug+theta": S.SPEAR(dy, p_both),
                                      "delta_spearman": S.SPEAR(dy, p_both) - fam["B1a_delta_aug_vside"]["observed"],
                                      "ci95_layer_bootstrap": S.boot(dy, [preds["B1a_delta_aug_vside"], p_both], lay, f)}
    rp_v = X["rp"][:, 256:]
    p_rp = S.pair_cv([d(rp_v)], dy, lay)
    out["delta_rp_vside_descriptive"] = {"spearman": S.SPEAR(dy, p_rp)}
    # B3 systematic ordering within pairs
    per_layer = [float(dy[lay == L].mean()) for L in np.unique(lay)]
    out["B3_within_pair_asymmetry"] = {**S.wilcoxon_over_layers(per_layer),
                                       "pooled_mean_dy": float(dy.mean()),
                                       "pooled_mean_ci95_layer_bootstrap": S.boot(dy, [dy], lay, lambda yy, pp: float(yy.mean())),
                                       "fraction_pairs_i0_longer": float(np.mean(dy > 0))}
    out["pairs"] = [{"layer": int(lay[n]), "key_head": int(meta["g"][idx0[n]]), "head_i0": int(meta["head"][idx0[n]]),
                     "head_i1": int(meta["head"][idx1[n]]), "dy": float(dy[n]),
                     "pred_dy_aug_vside": float(preds["B1a_delta_aug_vside"][n]),
                     "pred_dy_theta_vside": float(preds["B1b_delta_theta_vside"][n])} for n in range(dy.size)]
    return out


def main():
    subject = "qwen4"
    meta = TD.heads_meta(subject)
    y, layer, outer = meta["y"], meta["layer"], meta["outer"]
    X = TD.assemble(subject, "bf16", theta_conds=("P", "R"))
    res = {"subject": subject, "n_heads": int(y.size)}
    res.update(pair_analysis(subject, 500, X))
    # B4 head-index comparators
    hidx = np.eye(32)[meta["hf"]]
    gidx = np.eye(16)[meta["g"]]
    ipos = meta["i"][:, None].astype(np.float64)
    conv, thP, thR = X["conv"], X["theta_P"], X["theta_R"]
    comp = {}
    for name, bl in (("hidx", [hidx]), ("gidx", [gidx]), ("i_position", [ipos]), ("conv", [conv]),
                     ("conv+theta", [conv, thP]), ("conv+hidx", [conv, hidx]), ("conv+theta+hidx", [conv, thP, hidx])):
        p = F.cv_predict(bl, y, outer, layer)
        comp[name] = {"r2": F.r2(y, p), "spearman": F.spearman(y, p), "within_layer_spearman": S.within_spearman(y, p, layer)}
        comp[name]["_p"] = p
    comp["theta_increment_given_hidx"] = S.paired_delta(y, comp["conv+hidx"]["_p"], comp["conv+theta+hidx"]["_p"], layer)
    comp["theta_increment_without_hidx"] = S.paired_delta(y, comp["conv"]["_p"], comp["conv+theta"]["_p"], layer)
    for v in comp.values():
        v.pop("_p", None)
    res["B4_head_index"] = comp
    # B5 channel ordering (registered): condition R
    b5 = S.inc_test([conv], thR, y, outer, layer, "N2", 500, seed=205)
    p_c = F.cv_predict([conv], y, outer, layer)
    p_P = F.cv_predict([conv, thP], y, outer, layer)
    p_R = F.cv_predict([conv, thR], y, outer, layer)
    dP, dR = F.r2(y, p_P) - F.r2(y, p_c), F.r2(y, p_R) - F.r2(y, p_c)
    drop = S.paired_delta(y, p_R, p_P, layer)          # R2(P) - R2(R): the drop caused by permuting channels
    disp = {}
    for r in TD.ROLES:
        a, b = TD.role_theta(subject, "R", r), TD.role_theta(subject, "P", r)
        unit = np.ones(y.size, bool) if r in "vz" else (meta["i"] == 0)
        vals = np.concatenate([np.linalg.norm(a[(layer == L) & unit] - b[(layer == L) & unit], axis=1) / T.dbetween(b[(layer == L) & unit])
                               for L in np.unique(layer)])
        disp[r] = {"median": float(np.median(vals)), "max": float(vals.max())}
    res["B5_channel_ordering"] = {"registered_test_theta_R_over_conv": b5, "delta_r2_P": dP, "delta_r2_R": dR,
                                  "drop_P_minus_R": drop, "displacement_R_vs_P_over_D_between": disp,
                                  "ordering_explains_signal": bool(b5["p_value"] >= 0.05 or (dR < 0.5 * dP and drop["ci95_layer_bootstrap"][0] > 0))}
    T.write_json("stage_b_pairs_qwen4.json", res, __file__)


if __name__ == "__main__":
    main()
