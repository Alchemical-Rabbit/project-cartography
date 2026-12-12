"""Priority 4 — static recurrent timescales of the 30 Gated DeltaNet layers and their realised values.

Native formulas (src/models/qwen4exp.cpp:1099-1160):
    [beta_raw | alpha] = W_ba x            x = hyper-connection mixed input of the block (no extra norm)
    g    = softplus(alpha + dt_bias) * ssm_a          ssm_a = -exp(A_log) < 0   (log retention)
    a    = exp(g)   (retention per token),   b = sigmoid(beta_raw)   (update gate)
    S_t  = a S_{t-1} - a b (S_{t-1} k) k^T + b v k^T

Static tendencies (input-independent):
    g0  = softplus(dt_bias) * ssm_a      a0 = exp(g0)      half-life h0 = ln 2 / -g0  (tokens, alpha = 0)
    sensitivity dg/dalpha at alpha=0 = sigmoid(dt_bias) * ssm_a;  ||W_alpha[h]||, ||W_beta[h]||
Realised (input-dependent), from exact captured residuals via the verified HC read reconstruction:
    blocks 8, 20, 32 (Phase III l_last-7/19/31) and block 24 (Phase VII-O l_last-23), all GDN.
Native comparison: Phase VII-O sentinel records (native g and b, layers 14 and 30; 48 layer-frames,
    four bases) — used descriptively, per head, never as a population probe.
State magnitude: per-head ||S||_F across prefix depths p1..p2048 in the Phase V p-series snapshots.

Output: results/recurrent_timescales.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402
import hc_pathways as H  # noqa: E402
import native_state as N  # noqa: E402
import streams_structure as S  # noqa: E402

NV = 32
REC = [il for il in range(40) if (il + 1) % 4 != 0]


def softplus(x):
    return np.logaddexp(0, x)


def static_layer(il, source="q4"):
    a = C.tensor_f32(f"blk.{il}.ssm_a", source).astype(np.float64)
    dt = C.tensor_f32(f"blk.{il}.ssm_dt.bias", source).astype(np.float64)
    ba = C.tensor_f32(f"blk.{il}.ssm_beta_alpha.weight", source).astype(np.float64)   # (64, 2048)
    Wb, Wa = ba[:NV], ba[NV:]
    g0 = softplus(dt) * a
    return {"a": a, "dt": dt, "Wa": Wa, "Wb": Wb, "g0": g0, "a0": np.exp(g0), "h0": np.log(2) / -g0,
            "sens": (1 / (1 + np.exp(-dt))) * a,
            "alpha_row_norm": np.linalg.norm(Wa, axis=1), "beta_row_norm": np.linalg.norm(Wb, axis=1)}


def q(a, ps=(5, 25, 50, 75, 95)):
    return {str(p): float(np.quantile(np.asarray(a), p / 100)) for p in ps}


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def realised(mixed, st):
    alpha = mixed @ st["Wa"].T
    beta = 1 / (1 + np.exp(-(mixed @ st["Wb"].T)))
    g = softplus(alpha + st["dt"]) * st["a"]
    return {"alpha": alpha, "g": g, "a": np.exp(g), "b": beta}


def realised_summary(r, st):
    a, b, alpha = r["a"], r["b"], r["alpha"]
    hl = np.log(2) / np.maximum(-r["g"], 1e-12)
    med_hl = np.median(hl, axis=0)
    return {
        "n": len(a),
        "retention_median_by_head": np.median(a, axis=0).round(5).tolist(),
        "retention_p05_by_head": np.quantile(a, 0.05, axis=0).round(5).tolist(),
        "retention_p95_by_head": np.quantile(a, 0.95, axis=0).round(5).tolist(),
        "beta_median_by_head": np.median(b, axis=0).round(4).tolist(),
        "alpha_std_by_head": alpha.std(0).round(4).tolist(),
        "alpha_mean_by_head": alpha.mean(0).round(4).tolist(),
        "halflife_median_by_head": med_hl.round(3).tolist(),
        "spearman_static_h0_vs_realised_halflife": spearman(st["h0"], med_hl),
        "spearman_static_a0_vs_realised_retention": spearman(st["a0"], np.median(a, axis=0)),
        "median_abs_shift_log_halflife": float(np.median(np.abs(np.log(med_hl) - np.log(st["h0"])))),
        "fraction_positions_retention_below_0.5_by_head": (a < 0.5).mean(0).round(4).tolist(),
        "within_head_iqr_log10_halflife_median": float(np.median(
            np.quantile(np.log10(hl), 0.75, axis=0) - np.quantile(np.log10(hl), 0.25, axis=0))),
    }


def main():
    res = {"static": {}, "realised": {}, "sentinel": {}, "state_norms": {}}
    st = {il: static_layer(il) for il in REC}
    stb = {il: static_layer(il, "bf16") for il in REC}
    allh0 = np.stack([st[il]["h0"] for il in REC])                 # [30, 32]
    for il in REC:
        s = st[il]
        res["static"][il] = {
            "ssm_a": s["a"].round(6).tolist(), "dt_bias": s["dt"].round(6).tolist(),
            "retention_at_alpha0": s["a0"].round(6).tolist(), "halflife_at_alpha0": s["h0"].round(4).tolist(),
            "dg_dalpha_at_alpha0": s["sens"].round(6).tolist(),
            "alpha_row_norm": s["alpha_row_norm"].round(4).tolist(), "beta_row_norm": s["beta_row_norm"].round(4).tolist(),
            "alpha_beta_rows_q8_vs_bf16_rel_err_median": float(np.median(
                np.linalg.norm(np.vstack([s["Wa"], s["Wb"]]) - np.vstack([stb[il]["Wa"], stb[il]["Wb"]]), axis=1) /
                np.linalg.norm(np.vstack([stb[il]["Wa"], stb[il]["Wb"]]), axis=1))),
            "a_dt_max_abs_diff_q4_vs_bf16": float(max(np.abs(s["a"] - stb[il]["a"]).max(), np.abs(s["dt"] - stb[il]["dt"]).max())),
            "dead_alpha_heads_bf16": [int(h) for h in np.nonzero(stb[il]["alpha_row_norm"] < 1e-3 * np.median(stb[il]["alpha_row_norm"]))[0]],
            "dead_beta_heads_bf16": [int(h) for h in np.nonzero(stb[il]["beta_row_norm"] < 1e-3 * np.median(stb[il]["beta_row_norm"]))[0]],
        }
    lg = np.log10(allh0)
    res["static_summary"] = {
        "halflife_quantiles_all_heads": q(allh0, (1, 5, 25, 50, 75, 95, 99)),
        "per_layer_median_halflife": {il: float(np.median(st[il]["h0"])) for il in REC},
        "per_layer_max_halflife": {il: float(np.max(st[il]["h0"])) for il in REC},
        "per_layer_min_halflife": {il: float(np.min(st[il]["h0"])) for il in REC},
        "variance_log10_halflife_between_layers_fraction": float(np.var(lg.mean(1)) / np.var(lg)),
        "spearman_depth_vs_layer_median_halflife": spearman(np.array(REC), np.median(allh0, axis=1)),
        "n_heads_halflife_gt_100": int(np.sum(allh0 > 100)), "n_heads_halflife_lt_1": int(np.sum(allh0 < 1)),
        "n_heads_total": int(allh0.size),
        "longest_heads": sorted([(float(allh0[i, h]), REC[i], h) for i in range(len(REC)) for h in range(NV)], reverse=True)[:12],
        "shortest_heads": sorted([(float(allh0[i, h]), REC[i], h) for i in range(len(REC)) for h in range(NV)])[:12],
        "memoryless_heads_retention_at_alpha0_below_0.01": [(REC[i], h, float(st[REC[i]]["a0"][h])) for i in range(len(REC)) for h in range(NV) if st[REC[i]]["a0"][h] < 0.01],
        "dead_alpha_heads": [(il, h) for il in REC for h in np.nonzero(stb[il]["alpha_row_norm"] < 1e-3 * np.median(stb[il]["alpha_row_norm"]))[0].tolist()],
        "sensitivity_vs_halflife_spearman_note": "near -1 by construction (both are functions of dt_bias and ssm_a)",
        "sensitivity_vs_halflife_spearman": spearman(allh0.ravel(), np.abs(np.stack([st[il]["sens"] for il in REC])).ravel()),
    }
    print("static", {k: v for k, v in res["static_summary"].items() if k not in ("per_layer_median_halflife", "per_layer_max_halflife", "per_layer_min_halflife", "longest_heads", "shortest_heads")})

    # ---- realised gates from reconstructed block inputs
    X3, meta3 = S.load_phase3()
    for L in (7, 19, 31):
        blk = L + 1
        r = H.read(X3[L], H.hc_weights(f"blk.{blk}.hc_attn", "attn"))
        res["realised"][f"blk{blk}_phase3"] = realised_summary(realised(r["mixed"], st[blk]), st[blk])
    del X3
    for split in ("discovery", "validation"):
        X7, meta7 = S.load_phase7o(split)
        r = H.read(X7[23], H.hc_weights("blk.24.hc_attn", "attn"))
        rr = realised(r["mixed"], st[24])
        summ = realised_summary(rr, st[24])
        stages = np.array([m["stage"] for m in meta7])
        summ["retention_median_by_stage_layer_mean"] = {s: float(np.median(rr["a"][stages == s].mean(1))) for s in sorted(set(stages))}
        summ["beta_median_by_stage_layer_mean"] = {s: float(np.median(rr["b"][stages == s].mean(1))) for s in sorted(set(stages))}
        res["realised"][f"blk24_phase7o_{split}"] = summ
        del X7, r, rr
    for k, v in res["realised"].items():
        print(k, "spearman h0 vs realised", round(v["spearman_static_h0_vs_realised_halflife"], 3),
              "median |dlog hl|", round(v["median_abs_shift_log_halflife"], 3),
              "within-head IQR log10", round(v["within_head_iqr_log10_halflife_median"], 3))

    # ---- native sentinel records (layers 14, 30)
    for L in (14, 30):
        G, B = [], []
        for split in ("discovery", "validation"):
            for l in open(C.VIV / "phase7o" / "native" / "architecture" / split / "rows.jsonl"):
                r = json.loads(l)
                if r["layer"] == L:
                    G.append(r["native_log_decay"]); B.append(r["native_beta"])
        G, B = np.array(G), np.array(B)
        a = np.exp(G)
        hl = np.log(2) / np.maximum(-G, 1e-12)
        res["sentinel"][L] = {
            "n_layer_frames": len(G),
            "retention_median_by_head": np.median(a, 0).round(5).tolist(),
            "beta_median_by_head": np.median(B, 0).round(4).tolist(),
            "spearman_static_h0_vs_native_median_halflife": spearman(st[L]["h0"], np.median(hl, 0)),
            "median_abs_shift_log_halflife": float(np.median(np.abs(np.log(np.median(hl, 0)) - np.log(st[L]["h0"])))),
            "static_retention_at_alpha0": st[L]["a0"].round(5).tolist(),
            "note": "48 sentinel layer-frames from four independent bases; descriptive per-head comparison only",
        }
        print("sentinel", L, "spearman", round(res["sentinel"][L]["spearman_static_h0_vs_native_median_halflife"], 3))

    # ---- per-head state norms across prefix depth (Phase V p-series)
    depths = [1, 256, 512, 768, 1024, 1280, 1536, 1792, 2048]
    traj = sorted({f.name.rsplit("-p", 1)[0] for f in (C.SNAP / "phase5").glob("*-p*.llama")})
    per_q = collections.defaultdict(list)
    for t in traj:
        per_q[t.split("-")[0]].append(t)
    chosen = [t for qn in sorted(per_q) for t in sorted(per_q[qn])[:6]]
    norms = np.full((len(chosen), len(depths), len(REC), NV), np.nan)
    for i, t in enumerate(chosen):
        for j, p in enumerate(depths):
            f = C.SNAP / "phase5" / f"{t}-p{p}.llama"
            if not f.exists():
                continue
            d = N.read_light(str(f), want_states=True)
            for k, il in enumerate(REC):
                norms[i, j, k] = np.linalg.norm(d["gdn_state"][il].reshape(NV, -1), axis=1)
        print("state norms", t, flush=True)
    med = np.nanmedian(norms, axis=0)                               # [depth, layer, head]
    growth = np.log(med[-1] / med[1])                               # p2048 vs p256
    res["state_norms"] = {
        "trajectories": chosen, "depths": depths,
        "median_norm_by_depth_layer_head": med.round(4).tolist(),
        "median_over_heads_by_depth_layer": np.median(med, axis=2).round(4).tolist(),
        "spearman_h0_vs_norm_at_p2048_all_heads": spearman(allh0.ravel(), med[-1].ravel()),
        "spearman_h0_vs_log_growth_p256_to_p2048_all_heads": spearman(allh0.ravel(), growth.ravel()),
        "spearman_h0_vs_norm_at_p2048_within_layer_median": float(np.median(
            [spearman(allh0[k], med[-1, k]) for k in range(len(REC))])),
        "cv_across_trajectories_at_p2048_median": float(np.nanmedian(np.nanstd(norms[:, -1], 0) / np.nanmean(norms[:, -1], 0))),
    }
    print("state norms", {k: v for k, v in res["state_norms"].items() if k.startswith("spearman") or k.startswith("cv")})
    C.write_json(C.RESULTS / "recurrent_timescales.json", res, __file__)


if __name__ == "__main__":
    main()
