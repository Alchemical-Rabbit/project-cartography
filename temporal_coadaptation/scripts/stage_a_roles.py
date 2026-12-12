"""Stage A (PROTOCOL.md §A): independent projection encoding of Qwen4 GDN roles (Theta-200M, BF16, 960 heads).

Requires encode_all.py theta qwen4 I,Z,S (and repro). Writes results/stage_a_roles.json.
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

SUBJ = "qwen4"
CONDS = ("P", "I", "Z", "S")


def main():
    meta = TD.heads_meta(SUBJ)
    y, layer, head, outer, i_pos = meta["y"], meta["layer"], meta["head"], meta["outer"], meta["i"]
    X = TD.assemble(SUBJ, "bf16", theta_conds=CONDS)
    conv = X["conv"]
    th = {(r, c): TD.role_theta(SUBJ, c, r) for r in TD.ROLES for c in CONDS}
    res = {"subject": SUBJ, "n_heads": int(y.size), "n_layers": int(np.unique(layer).size), "conditions": list(CONDS)}

    # ---- A-D displacement vs P (per role; q/k counted once per key head)
    disp = {}
    for r in TD.ROLES:
        unit = np.ones(y.size, bool) if r in "vz" else (i_pos == 0)
        for c in ("I", "Z", "S"):
            vals = []
            for L in np.unique(layer):
                m = (layer == L) & unit
                vals.append(np.linalg.norm(th[(r, c)][m] - th[(r, "P")][m], axis=1) / T.dbetween(th[(r, "P")][m]))
            v = np.concatenate(vals)
            disp[f"{r}_{c}"] = {"median": float(np.median(v)), "q90": float(np.quantile(v, 0.9)), "max": float(v.max()), "n": int(v.size)}
    res["A_D_displacement_over_D_between"] = disp

    # ---- A-R single-role increments over conv, every role x condition
    p_conv = F.cv_predict([conv], y, outer, layer)
    preds = {}
    single = {}
    for r in TD.ROLES:
        for c in CONDS:
            p = F.cv_predict([conv, th[(r, c)]], y, outer, layer)
            preds[(r, c)] = p
            single[f"{r}_{c}"] = {"r2": F.r2(y, p), "delta_r2_over_conv": S.paired_delta(y, p_conv, p, layer)}
    res["r2_conv"] = F.r2(y, p_conv)
    res["A_R_single_role_delta_r2"] = single
    allc = {c: np.hstack([th[(r, c)] for r in TD.ROLES]) for c in CONDS}
    p_all = {c: F.cv_predict([conv, allc[c]], y, outer, layer) for c in CONDS}
    res["all_roles_delta_r2_over_conv"] = {c: S.paired_delta(y, p_conv, p_all[c], layer) for c in CONDS}
    res["check_P_all_roles_equals_cartography_III_P3_strict"] = float(F.r2(y, p_all["P"]))

    # ---- registered family A (N2, 500 permutations, Holm over 3)
    fam = {"A1_theta_v_I": S.inc_test([conv], th[("v", "I")], y, outer, layer, "N2", 500, seed=101),
           "A2_theta_z_I": S.inc_test([conv], th[("z", "I")], y, outer, layer, "N2", 500, seed=102),
           "A3_all_roles_I": S.inc_test([conv], allc["I"], y, outer, layer, "N2", 500, seed=103)}
    adj = S.holm({k: v["p_value"] for k, v in fam.items()})
    for k in fam:
        fam[k]["p_holm"] = adj[k]
    res["registered_family_A"] = fam

    # ---- readings
    def ratio(r):
        dI = single[f"{r}_I"]["delta_r2_over_conv"]["point"]
        dP = single[f"{r}_P"]["delta_r2_over_conv"]["point"]
        return dI, dP, (dI / dP if dP > 0 else None)
    read = {}
    for r, key in (("v", "A1_theta_v_I"), ("z", "A2_theta_z_I")):
        dI, dP, rr = ratio(r)
        ok = fam[key]["p_holm"] < 0.05
        read[r] = {"delta_I": dI, "delta_P": dP, "ratio_I_over_P": rr,
                   "reading": ("preserves" if ok and rr is not None and rr >= 0.5 else "partially preserves" if ok else "does not preserve")}
    dA3 = res["all_roles_delta_r2_over_conv"]["I"]["point"]
    dP3 = res["all_roles_delta_r2_over_conv"]["P"]["point"]
    read["combined"] = {"delta_I_all": dA3, "delta_P_all": dP3, "ratio": dA3 / dP3 if dP3 > 0 else None,
                        "preserved": bool(fam["A3_all_roles_I"]["p_holm"] < 0.05 and dP3 > 0 and dA3 >= 0.5 * dP3),
                        "difference_I_minus_P": S.paired_delta(y, p_all["P"], p_all["I"], layer)}
    res["readings"] = read

    # ---- shared-window conditioning c_r = 1 - dI/dP (and Z analogue), layer bootstrap
    cond_est = {}
    for r in ("v", "z"):
        for c in ("I", "Z"):
            def f(yy, pp):
                b, a, pr = (F.r2(yy, q) for q in pp)
                return 1 - (a - b) / (pr - b) if (pr - b) != 0 else np.nan
            point = f(y, [p_conv, preds[(r, c)], preds[(r, "P")]])
            ci = S.boot(y, [p_conv, preds[(r, c)], preds[(r, "P")]], layer, f)
            cond_est[f"{r}_{c}"] = {"c_point": float(point), "ci95_layer_bootstrap": ci}
    res["shared_window_conditioning"] = cond_est

    # ---- leakage under S: does the slot latent carry the window neighbour's (within-layer centred) target?
    yc = S.center_by(y, layer)
    base_idx = np.arange(y.size) - head            # row of head 0 in the same layer
    nbr = {"v": base_idx + (head + 1) % 32, "z": base_idx + (head - 1) % 32}
    leak = {}
    for r in ("v", "z"):
        yn = yc[nbr[r]]
        pS = F.cv_predict([th[(r, "S")]], yn, outer, layer)
        pP = F.cv_predict([th[(r, "P")]], yn, outer, layer)
        leak[r] = {"neighbour_target_r2_S": F.r2(yn, pS), "neighbour_target_r2_P": F.r2(yn, pP),
                   "leak_delta_r2_S_minus_P": S.paired_delta(yn, pP, pS, layer),
                   "own_target_delta_r2_over_conv_S": single[f"{r}_S"]["delta_r2_over_conv"],
                   "own_target_delta_r2_over_conv_P": single[f"{r}_P"]["delta_r2_over_conv"]}
        lo = leak[r]["leak_delta_r2_S_minus_P"]["ci95_layer_bootstrap"]
        leak[r]["attributable_to_own_matrix"] = bool(lo[0] <= 0 <= lo[1] and disp[f"{r}_S"]["median"] < 0.5 and disp[f"{r}_Z"]["median"] < 0.5)
    res["S_neighbour_leakage"] = leak

    # ---- stop rule S2
    rep = T.read_json("stage_a_reproducibility.json")
    res["stop_rule_S2"] = {"bit_identical_repeats": rep["bit_identical"],
                           "median_I_displacement_v": disp["v_I"]["median"], "median_I_displacement_z": disp["z_I"]["median"],
                           "triggered": bool(not rep["bit_identical"] or (disp["v_I"]["median"] > 1.0 and disp["z_I"]["median"] > 1.0))}
    T.write_json("stage_a_roles.json", res, __file__)


if __name__ == "__main__":
    main()
