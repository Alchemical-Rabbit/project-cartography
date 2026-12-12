"""Stage G (PROTOCOL.md §G): prospective numerical robustness of the precision-robust (aug) feature set.

Qwen4: all 30 GDN layers, BF16 / stock q4 (Q8_0 GDN) / rq_Q4_K (Theta P latents from Cartography III caches).
Qwen3-Next: common roster GDN_LAYERS[::3] (12 layers), BF16 / rq_Q8_0 / rq_Q4_K; Theta arm only if C2 passed (S4).
Writes results/stage_g_precision.json.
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

THRESH = 0.034      # A2 threshold: half of the Cartography III BF16 increment 0.069


def transfer(blocks_bf, blocks_q, y, outer, layer) -> np.ndarray:
    """Cartography III A2 scheme: fold trained on BF16 training layers, predicts held-out layers from quantized features."""
    p = np.empty_like(y)
    for g in np.unique(outer):
        tr, te = np.where(outer != g)[0], np.where(outer == g)[0]
        mixed = []
        for Bb, Bq in zip(blocks_bf, blocks_q):
            M = Bb.copy()
            M[te] = Bq[te]
            mixed.append(M)
        with F.threadpool_limits(1):
            p[te] = F.fit_predict(mixed, y, tr, te, layer)
    return p


def blocks(X, name):
    aug = [X["conv_nonzf"], X["geo"]]
    if name == "aug":
        return aug
    if name == "conv":
        return [X["conv"]]
    return {"aug+theta": lambda: aug + [X["theta_P"]], "conv+theta": lambda: [X["conv"], X["theta_P"]]}[name]()


def run(subject: str, precs: tuple, layers, with_theta: bool, sets: tuple) -> dict:
    conds = ("P",) if with_theta else ()
    Xs = {p: TD.assemble(subject, p, theta_conds=conds, layers=layers) for p in precs}
    meta = Xs[precs[0]]["meta"]
    y, layer, outer = meta["y"], meta["layer"], meta["outer"]
    out = {"layers": sorted(int(x) for x in np.unique(layer)), "n_heads": int(y.size)}
    sd = {k: Xs["bf16"][k].std(0) + 1e-12 for k in ("conv_nonzf", "geo")}
    ref = {s: transfer(blocks(Xs["bf16"], s), blocks(Xs["bf16"], s), y, outer, layer) for s in sets}
    out["bf16_reference_r2"] = {s: F.r2(y, p) for s, p in ref.items()}
    for p in precs:
        X = Xs[p]
        e = {"exact_zero_fraction_diagnostic": {"median": float(np.median(X["exact_zero"])), "max": float(X["exact_zero"].max()),
                                                "label": "numerical diagnostic only; never a predictor"}}
        if p != "bf16":
            e["aug_feature_shift_median_in_bf16_sd"] = {k: float(np.median(np.abs(X[k] - Xs["bf16"][k]) / sd[k])) for k in sd}
            e["aug_feature_shift_max_in_bf16_sd"] = {k: float(np.max(np.median(np.abs(X[k] - Xs["bf16"][k]) / sd[k], axis=0))) for k in sd}
        within = {}
        for s in sets:
            within[s] = {"r2": F.r2(y, F.cv_predict(blocks(X, s), y, outer, layer))}
        if with_theta:
            within["theta_over_aug_N2_200"] = S.inc_test(blocks(X, "aug"), X["theta_P"], y, outer, layer, "N2", 200,
                                                         seed=700 + precs.index(p))
        e["G1_within_precision"] = within
        if p != "bf16":
            tr = {}
            for s in sets:
                pt = transfer(blocks(Xs["bf16"], s), blocks(X, s), y, outer, layer)
                tr[s] = {"r2": F.r2(y, pt), "loss_vs_bf16_reference": F.r2(y, ref[s]) - F.r2(y, pt),
                         "loss_ci95_layer_bootstrap": [-v for v in S.paired_delta(y, ref[s], pt, layer)["ci95_layer_bootstrap"]][::-1]}
            e["G2_frozen_bf16_to_precision_transfer"] = tr
        out[p] = e
    return out


def main():
    res = {}
    q4 = run("qwen4", ("bf16", "q4", "rq_Q4_K"), None, True, ("aug", "aug+theta", "conv", "conv+theta"))
    res["qwen4"] = q4
    t = q4["q4"]["G2_frozen_bf16_to_precision_transfer"]
    res["G3_registered_qwen4_bf16_to_stock_q4"] = {
        "aug+theta_loss": t["aug+theta"]["loss_vs_bf16_reference"], "aug_loss": t["aug"]["loss_vs_bf16_reference"],
        "threshold": THRESH,
        "prevents_failure_prospectively": bool(t["aug+theta"]["loss_vs_bf16_reference"] < THRESH and t["aug"]["loss_vs_bf16_reference"] < THRESH),
        "reference_cartography_III_conv+theta_loss_here": t["conv+theta"]["loss_vs_bf16_reference"],
        "note": "Cartography III Addendum A2 F2c remains a registered failure; this is a prospective test of the revised feature set."}
    c2 = T.read_json("stage_c_baselines.json")["C2_reading"]
    with_theta = not c2["stop_rule_S4_triggered"]
    import q3n_source as Q
    res["qwen3next_roster"] = run("qwen3next", ("bf16", "rq_Q8_0", "rq_Q4_K"), Q.GDN_LAYERS[::3], with_theta,
                                  ("aug", "aug+theta") if with_theta else ("aug",))
    res["qwen3next_theta_arm"] = "run" if with_theta else "skipped (stop rule S4: C2 failed)"
    T.write_json("stage_g_precision.json", res, __file__)


if __name__ == "__main__":
    main()
