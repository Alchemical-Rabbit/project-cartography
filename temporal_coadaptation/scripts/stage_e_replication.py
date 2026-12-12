"""Stage E (PROTOCOL.md §E): within-checkpoint replication on Qwen3-Next-80B-A3B-Instruct (BF16, 1152 heads).

Writes results/stage_e_replication.json and results/stage_e_heads.json (per-head out-of-fold predictions).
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
import stage_c_baselines as C  # noqa: E402
import stage_b_pairs as B  # noqa: E402

SUBJ = "qwen3next"


def target_description(y, layer) -> dict:
    lm = np.array([y[layer == L].mean() for L in layer])
    return {"log10_h0_quantiles": T.W.q(y, (1, 5, 25, 50, 75, 95, 99)),
            "h0_tokens_quantiles": T.W.q(10 ** y, (1, 5, 25, 50, 75, 95, 99)),
            "between_layer_variance_fraction": float(np.var(lm) / np.var(y)),
            "spearman_depth_vs_layer_median": T.W.spearman(np.unique(layer), [np.median(y[layer == L]) for L in np.unique(layer)])}


def main():
    meta = TD.heads_meta(SUBJ)
    y, layer, outer = meta["y"], meta["layer"], meta["outer"]
    X = TD.assemble(SUBJ, "bf16", theta_conds=("P",))
    sets = C.feature_sets(X, meta)
    res = {"subject": SUBJ, "n_heads": int(y.size), "n_layers": int(np.unique(layer).size), "target": target_description(y, layer),
           "qwen4_reference": target_description(*[TD.heads_meta("qwen4")[k] for k in ("y", "layer")])}
    res["descriptive_all_sets"], preds = C.describe(sets, y, outer, layer)
    # registered E1 (N3, 500 perms, Holm over 2)
    e1 = {}
    e1["E1a_aug"], _ = S.assoc_test(sets["aug"], y, outer, layer, 500, seed=501)
    e1["E1b_aug+theta"], _ = S.assoc_test(sets["aug+theta"], y, outer, layer, 500, seed=502)
    adj = S.holm({k: v["p_value"] for k, v in e1.items()})
    for k in e1:
        e1[k]["p_holm"] = adj[k]
        e1[k]["passes"] = bool(adj[k] < 0.05 and e1[k]["r2_ci95_layer_bootstrap"][0] > 0)
    res["E1_registered"] = e1
    res["E1_replicates"] = bool(any(v["passes"] for v in e1.values()))
    # registered E2: Theta increment over aug
    res["E2_registered_theta_over_aug"] = S.inc_test(sets["aug"], X["theta_P"], y, outer, layer, "N2", 500, seed=503)
    # secondary: Stage B pairs on Qwen3-Next (200 perms) and single-role increments over conv (P latents)
    res["secondary_pairs"] = B.pair_analysis(SUBJ, 200, X)
    p_conv = preds["conv"]
    roles = {}
    for r in TD.ROLES:
        p = F.cv_predict([X["conv"], TD.role_theta(SUBJ, "P", r)], y, outer, layer)
        roles[r] = S.paired_delta(y, p_conv, p, layer)
    res["secondary_single_role_delta_r2_over_conv"] = roles
    res["secondary_theta_over_conv"] = S.paired_delta(y, p_conv, preds["conv+theta"], layer)
    T.write_json("stage_e_replication.json", res, __file__)
    rows = [{"unit_id": f"qwen3next.blk.{int(L)}.gdn.vhead.{int(h)}", "layer": int(L), "value_head": int(h), "key_head": int(g),
             "log10_h0": float(yy), **{f"heldout_pred_{k}": float(preds[k][n]) for k in ("conv", "aug", "theta", "aug+theta", "depth")}}
            for n, (L, h, g, yy) in enumerate(zip(layer, meta["head"], meta["g"], y))]
    T.write_json("stage_e_heads.json", {"heads": rows}, __file__)


if __name__ == "__main__":
    main()
