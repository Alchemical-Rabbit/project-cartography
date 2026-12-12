"""P4 uncertainty supplement (PROTOCOL §6: "Uncertainty is a bootstrap over the stated independent units").

stage_e_hc.py reported the leave-one-family-out point estimates but no intervals. This script recomputes the
identical held-out predictions from the saved units (results/stage_e_hc.json; no re-encoding), asserts they
reproduce the stored R², and bootstraps paired differences between predictors.

Resampling unit: the 9 quantization levels (clusters). Every family's units at one level share the matched
norm ‖Δ‖, so units within a level are not independent. A plain unit bootstrap is reported as secondary.
Writes results/stage_e_uncertainty.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import features as F  # noqa: E402

EXTRA = {"protocol_sha256": W.sha256_file(W.WSA / "PROTOCOL.md")}
COMPARE = [("theta_pooled", "log_rel_err"), ("theta_pooled", "angular_err"), ("theta_pooled", "conventional_disp"),
           ("theta_token_frob", "log_rel_err"), ("theta_token_frob", "angular_err"), ("theta_pooled", "random_projection_disp")]


def main(n_boot: int = 2000):
    src = json.loads((W.RESULTS / "stage_e_hc.json").read_text())
    rows = src["units"]
    fam = np.array([r["family"] for r in rows])
    lev = np.array([r["level"] for r in rows])
    y = np.log10([r["target_mean_abs_dw"] for r in rows])

    def col(k, log=True):
        v = np.array([r[k] for r in rows], np.float64)
        return (np.log10(v + 1e-30) if log else v)[:, None]
    preds = {"log_rel_err": [col("log_rel_err", False)], "angular_err": [col("angular_err")],
             "conventional_disp": [col("conv_disp")], "theta_token_frob": [col("theta_tok_frob")],
             "theta_pooled": [col("theta_pooled")], "random_projection_disp": [col("rp_disp")]}
    P = {}
    for name, blocks in preds.items():
        P[name] = F.cv_predict(blocks, y, fam, fam, k=2)
        stored = src["P4_leave_one_family_out"][name]["r2"]
        assert abs(F.r2(y, P[name]) - stored) < 1e-9, (name, F.r2(y, P[name]), stored)
    rng = np.random.default_rng(0)
    levels = np.unique(lev)
    idx = {l_: np.where(lev == l_)[0] for l_ in levels}
    res = {"n_units": len(rows), "n_levels": int(levels.size), "n_boot": n_boot,
           "note": "held-out predictions identical to stage_e_hc.json (asserted); intervals are percentile 95%"}
    for scheme in ("level_cluster", "unit"):
        out = {}
        draws = []
        for _ in range(n_boot):
            if scheme == "level_cluster":
                draws.append(np.concatenate([idx[l_] for l_ in rng.choice(levels, levels.size, replace=True)]))
            else:
                draws.append(rng.integers(0, len(rows), len(rows)))
        for a, b in COMPARE:
            dr2, dsp = [], []
            for s in draws:
                dr2.append(F.r2(y[s], P[a][s]) - F.r2(y[s], P[b][s]))
                dsp.append(F.spearman(y[s], P[a][s]) - F.spearman(y[s], P[b][s]))
            out[f"{a}_minus_{b}"] = {"delta_r2": F.r2(y, P[a]) - F.r2(y, P[b]),
                                     "delta_r2_ci95": [float(np.quantile(dr2, .025)), float(np.quantile(dr2, .975))],
                                     "delta_spearman": F.spearman(y, P[a]) - F.spearman(y, P[b]),
                                     "delta_spearman_ci95": [float(np.quantile(dsp, .025)), float(np.quantile(dsp, .975))]}
        res[scheme] = out
    W.write_json("stage_e_uncertainty.json", res, __file__, EXTRA)


if __name__ == "__main__":
    main()
