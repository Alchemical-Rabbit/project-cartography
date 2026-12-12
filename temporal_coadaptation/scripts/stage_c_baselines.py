"""Stage C (PROTOCOL.md §C) and the registered §12 re-analysis R12, on Qwen4 (BF16, 960 heads).

Writes results/stage_c_baselines.json.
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


def feature_sets(X: dict, meta: dict) -> dict:
    aug = [X["conv_nonzf"], X["geo"]]
    sets = {"depth": [meta["depth"][:, None]], "hidx": [np.eye(32)[meta["hf"]]], "gidx": [np.eye(16)[meta["g"]]],
            "conv": [X["conv"]], "aug": aug, "theta": [X["theta_P"]], "rp": [X["rp"]],
            "conv+theta": [X["conv"], X["theta_P"]], "aug+theta": aug + [X["theta_P"]], "aug+rp": aug + [X["rp"]]}
    for s in TD.RP_SEEDS:
        sets[f"aug+rp{s}"] = aug + [X[f"rp{s}"]]
    return sets


def describe(sets: dict, y, outer, layer) -> tuple[dict, dict]:
    preds, out = {}, {}
    for name, bl in sets.items():
        preds[name] = F.cv_predict(bl, y, outer, layer)
        out[name] = S.summary(y, preds[name], layer)
    return out, preds


def main():
    subject = "qwen4"
    meta = TD.heads_meta(subject)
    y, layer, outer = meta["y"], meta["layer"], meta["outer"]
    X = TD.assemble(subject, "bf16", theta_conds=("P",))
    sets = feature_sets(X, meta)
    res = {"subject": subject, "n_heads": int(y.size),
           "feature_counts": {"conv": X["conv"].shape[1], "conv_nonzf": X["conv_nonzf"].shape[1], "geo": X["geo"].shape[1],
                              "theta": X["theta_P"].shape[1], "rp": X["rp"].shape[1]}}
    res["C1_descriptive"], preds = describe(sets, y, outer, layer)
    res["C1_aug_minus_conv"] = S.paired_delta(y, preds["conv"], preds["aug"], layer)
    res["C1_aug_minus_conv_within_spearman"] = S.paired_delta(y, preds["conv"], preds["aug"], layer, stat="within")
    aug = sets["aug"]
    c2 = S.inc_test(aug, X["theta_P"], y, outer, layer, "N2", 500, seed=301)
    c2_n1 = S.inc_test(aug, X["theta_P"], y, outer, layer, "N1", 500, seed=302)
    rnd = {}
    for k, s in enumerate(("rp",) + tuple(f"rp{s}" for s in TD.RP_SEEDS)):
        rnd[s] = S.inc_test(aug, X[s], y, outer, layer, "N2", 200, seed=310 + k)
    max_rnd = max(v["delta_r2"] for v in rnd.values())
    res["C2_registered_theta_over_aug"] = {"N2": c2, "N1_for_comparability": c2_n1, "random_controls_N2_200": rnd,
                                           "max_random_delta_r2": max_rnd}
    retains = bool(c2["p_value"] < 0.05 and c2["delta_r2_ci95_layer_bootstrap"][0] > 0 and c2["delta_r2"] > max_rnd)
    res["C2_reading"] = {"theta_retains_incremental_value": retains,
                         "stop_rule_S4_triggered": not retains,
                         "text": "Theta retains incremental value over the stronger baseline" if retains
                         else "stronger conventional features account for the increment"}
    # R12: Cartography III P3 strict increment (theta over conv) re-tested under N2; original preserved
    orig = json_orig = T.W.RESULTS / "stage_d_gdn.json"
    import json
    o = json.loads(json_orig.read_text())["P3_strict"]["increment_theta_over_conventional"]
    r12 = S.inc_test([X["conv"]], X["theta_P"], y, outer, layer, "N2", 500, seed=399)
    res["R12_reanalysis_cartography_III_P3_strict"] = {
        "original_cartography_III_N1": {k: o[k] for k in ("delta_r2", "p_value", "n_perm", "null_q95", "null_median")},
        "original_source": str(orig.relative_to(T.CARTO)),
        "N2_within_layer": r12,
        "reproduces_original_delta": bool(abs(r12["delta_r2"] - o["delta_r2"]) < 1e-9),
        "stop_rule_S3_triggered": bool(r12["p_value"] >= 0.05)}
    T.write_json("stage_c_baselines.json", res, __file__)
    rows = [{"unit_id": f"qwen4.blk.{int(L)}.gdn.vhead.{int(j)}", "layer": int(L), "value_head_gguf": int(j),
             "value_head_hf": int(h), "key_head": int(g), "log10_h0": float(yy),
             **{f"heldout_pred_{k}": float(preds[k][n]) for k in ("conv", "aug", "theta", "aug+theta", "depth")}}
            for n, (L, j, h, g, yy) in enumerate(zip(layer, meta["head"], meta["hf"], meta["g"], y))]
    T.write_json("stage_c_heads.json", {"heads": rows}, __file__)


if __name__ == "__main__":
    main()
