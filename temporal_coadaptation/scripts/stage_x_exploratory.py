"""EXPLORATORY (not registered; PROTOCOL §H 'everything else ... exploratory and labelled'): where does the
conventional/geometric signal live, and which parts of it transfer between checkpoints?

No new features and no search. The frozen aug set is only partitioned into prespecified, interpretable groups:
  roles:    q/k-side vs v/z-side
  families: scale (6 log-magnitude conventional features), conv-shape (the other 30 conventional), and the
            geometry.py families S, E, RR, RC, CA, N, plus value-side cross features
For each group it reports the within-checkpoint held-layer CV within-layer Spearman (Qwen4, Qwen3-Next) and the
frozen Qwen4->Qwen3-Next transfer within-layer Spearman, plus single-feature within-layer Spearman in both models.
No p-values are reported, and nothing here selects or reweights a registered predictor.
Writes results/exploratory_signal_location.json.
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
import geometry as G  # noqa: E402

CONV = [n for n in F.CONV_NAMES if n != "near_zero_frac"]            # 36 per role (conv_nonzf)
SCALE = ["std_log", "absmean_log", "fro_log", "spec_log", "rownorm_mean_log", "colnorm_mean_log"]
FAMS = {"S": G.MAT_NAMES[0:6], "E": G.MAT_NAMES[6:9], "RR": G.MAT_NAMES[9:12], "RC": G.MAT_NAMES[12:14],
        "CA": G.MAT_NAMES[14:20], "N": G.MAT_NAMES[20:22]}


def columns(X):
    """Named per-head columns (role:feature) from the frozen assembly."""
    cols, names = [], []
    for ri, r in enumerate(TD.ROLES):
        cols.append(X["conv_nonzf"][:, 36 * ri:36 * (ri + 1)]); names += [f"{r}:{n}" for n in CONV]
        cols.append(X["geo"][:, 22 * ri:22 * (ri + 1)]); names += [f"{r}:{n}" for n in G.MAT_NAMES]
    cols.append(X["geo"][:, 88:]); names += [f"cross:{n}" for n in G.CROSS_NAMES]
    return np.hstack(cols), names


def groups(names):
    out = {}
    sel = lambda f: [i for i, n in enumerate(names) if f(n)]  # noqa: E731
    out["qk_side_all"] = sel(lambda n: n.split(":")[0] in ("q", "k") or n.split(":")[1] in ("ovl16_qk", "align_qk", "chancos_qk_mean", "chancos_qk_sd"))
    out["vz_side_all"] = sel(lambda n: n.split(":")[0] in ("v", "z") or n.split(":")[1] in G.VALUE_SIDE_CROSS)
    for r in ("v", "z"):
        out[f"{r}_scale"] = sel(lambda n, r=r: n.split(":")[0] == r and n.split(":")[1] in SCALE)
        out[f"{r}_conv_shape"] = sel(lambda n, r=r: n.split(":")[0] == r and n.split(":")[1] in CONV and n.split(":")[1] not in SCALE)
        for fam, fn in FAMS.items():
            out[f"{r}_geo_{fam}"] = sel(lambda n, r=r, fn=fn: n.split(":")[0] == r and n.split(":")[1] in fn)
    out["vz_cross"] = sel(lambda n: n.split(":")[1] in G.VALUE_SIDE_CROSS)
    out["vz_all_minus_scale"] = [i for i in out["vz_side_all"] if i not in out["v_scale"] + out["z_scale"]]
    return out


def main():
    m4, m3 = TD.heads_meta("qwen4"), TD.heads_meta("qwen3next")
    A4, names = columns(TD.assemble("qwen4", "bf16", theta_conds=()))
    A3, names3 = columns(TD.assemble("qwen3next", "bf16", theta_conds=()))
    assert names == names3
    gr = groups(names)
    res = {"label": "EXPLORATORY: descriptive partition of the frozen aug set; no p-values; no predictor selection",
           "groups": {k: [names[i] for i in v] for k, v in gr.items()}, "by_group": {}}
    for k, idx in gr.items():
        b4, b3 = [A4[:, idx]], [A3[:, idx]]
        p4 = F.cv_predict(b4, m4["y"], m4["outer"], m4["layer"])
        p3 = F.cv_predict(b3, m3["y"], m3["outer"], m3["layer"])
        pt = S.FrozenRidge().fit(b4, m4["y"], m4["layer"]).predict(b3)
        res["by_group"][k] = {"n_features": len(idx),
                              "qwen4_cv_within_spearman": S.within_spearman(m4["y"], p4, m4["layer"]), "qwen4_cv_r2": F.r2(m4["y"], p4),
                              "qwen3next_cv_within_spearman": S.within_spearman(m3["y"], p3, m3["layer"]), "qwen3next_cv_r2": F.r2(m3["y"], p3),
                              "frozen_transfer_within_spearman": S.within_spearman(m3["y"], pt, m3["layer"]),
                              "frozen_transfer_r2": F.r2(m3["y"], pt)}
    uni = []
    for i, n in enumerate(names):
        r4 = S.within_spearman(m4["y"], A4[:, i], m4["layer"])
        r3 = S.within_spearman(m3["y"], A3[:, i], m3["layer"])
        uni.append({"feature": n, "qwen4_within_spearman": r4, "qwen3next_within_spearman": r3,
                    "same_sign": bool(np.sign(r4) == np.sign(r3)), "min_abs": float(min(abs(r4), abs(r3)))})
    uni.sort(key=lambda d: -d["min_abs"] if d["same_sign"] else 0)
    res["single_feature_within_layer_spearman_top20_same_sign"] = [u for u in uni if u["same_sign"]][:20]
    res["single_feature_sign_agreement"] = {"n": len(uni), "same_sign": int(sum(u["same_sign"] for u in uni)),
                                            "same_sign_among_abs_gt_0.2_in_both": int(sum(u["same_sign"] for u in uni
                                                                                         if abs(u["qwen4_within_spearman"]) > 0.2 and abs(u["qwen3next_within_spearman"]) > 0.2)),
                                            "abs_gt_0.2_in_both": int(sum(1 for u in uni if abs(u["qwen4_within_spearman"]) > 0.2 and abs(u["qwen3next_within_spearman"]) > 0.2))}
    res["single_feature_all"] = uni
    T.write_json("exploratory_signal_location.json", res, __file__)


if __name__ == "__main__":
    main()
