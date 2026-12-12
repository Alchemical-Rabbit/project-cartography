"""Addendum A2 (PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md): GDN timescale follow-up at Theta-200M.

  python gdn_followup.py roles    F1: which projection (q, k, v, z) carries the P3 strict increment (existing BF16 latents)
  python gdn_followup.py encode   F2 encodes: stock q4 (Q8_0 GDN tensors) and plain requant Q4_K, all 30 GDN layers
  python gdn_followup.py quant    F2: displacement, within-precision P3 re-run, BF16 -> quantized transfer
Writes results/gdn_followup_roles.json and results/gdn_followup_quant.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import features as F  # noqa: E402
import stage_d_gdn as D  # noqa: E402
import size_gdn as S  # noqa: E402

ADD = W.WSA / "PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md"
EXTRA = {"protocol_sha256_at_run": W.sha256_file(W.WSA / "PROTOCOL.md"), "addendum_a2_sha256": W.sha256_file(ADD)}
ROLES = ("q", "k", "v", "z")
PRECS = ("q4", "rq_Q4_K")
BF16_INCREMENT = 0.06865382219221716        # P3 strict, results/stage_d_gdn.json (frozen in A2 as 0.069)


def load(size: str, precision: str = "bf16") -> dict:
    return {L: dict(np.load(W.CACHE / size / "gdn" / f"L{L}_{precision}.npz")) for L in D.GDN_LAYERS}


def feats(lay: dict, layer, head, kind: str, roles) -> np.ndarray:
    return np.array([D.head_features(lay[L], j, kind, roles) for L, j in zip(layer, head)])


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def roles():
    y, layer, head, _ = D.targets()
    outer = layer % 5
    res = {"addendum": "A2", "part": "F1", "variant": "strict", "n_heads": int(y.size)}
    for size, with_perm in (("200M", True), ("1B", False)):
        lay = load(size)
        conv = feats(lay, layer, head, "conv", D.STRICT)
        th_all = feats(lay, layer, head, "theta", D.STRICT)
        p_conv = F.cv_predict([conv], y, outer, layer)
        p_full = F.cv_predict([conv, th_all], y, outer, layer)
        out = {"r2_conventional": F.r2(y, p_conv), "r2_conv+theta_all": F.r2(y, p_full), "single_role": {}, "leave_one_out": {}}
        pvals = {}
        for i, r in enumerate(ROLES):
            th_r = feats(lay, layer, head, "theta", (r,))
            p_r = F.cv_predict([conv, th_r], y, outer, layer)
            e = {"r2_conv+theta_r": F.r2(y, p_r), "delta_r2_point": F.r2(y, p_r) - F.r2(y, p_conv),
                 "delta_r2_ci95_layer_bootstrap": S.paired_boot(y, p_conv, p_r, layer, F.r2)}
            if with_perm:
                rp_r = feats(lay, layer, head, "rp", (r,))
                e["increment_test"] = F.increment_test([conv], th_r, y, outer, layer, n_perm=500, seed=10 + i)
                e["rp_control_increment_test(200 perms)"] = F.increment_test([conv], rp_r, y, outer, layer, n_perm=200, seed=20 + i)
                pvals[r] = e["increment_test"]["p_value"]
            out["single_role"][r] = e
            rest = tuple(x for x in ROLES if x != r)
            p_drop = F.cv_predict([conv, feats(lay, layer, head, "theta", rest)], y, outer, layer)
            out["leave_one_out"][r] = {"r2_without_r": F.r2(y, p_drop), "delta_r2_full_minus_without": F.r2(y, p_full) - F.r2(y, p_drop),
                                       "ci95_layer_bootstrap": S.paired_boot(y, p_drop, p_full, layer, F.r2)}
        if with_perm:
            adj = holm(pvals)
            reading = {}
            for r in ROLES:
                out["single_role"][r]["p_holm"] = adj[r]
                f1a = adj[r] < 0.05
                f1b = out["leave_one_out"][r]["ci95_layer_bootstrap"][0] > 0
                reading[r] = "carries" if (f1a and f1b) else ("redundant carrier" if f1a else "uninformative")
            out["reading(A2 rule)"] = reading
        res[size if with_perm else f"{size}_secondary_point_estimates"] = out
    W.write_json("gdn_followup_roles.json", res, __file__, EXTRA)


def encode():
    th = TR.Theta("200M")
    out = {"addendum": "A2", "part": "F2 encodes", "precisions": {}}
    for prec in PRECS:
        sec = win = 0
        for L in D.GDN_LAYERS:
            lay = D.encode_layer(th, L, precision=prec)
            sec += float(lay["seconds"]); win += int(lay["n_windows"])
        out["precisions"][prec] = {"encode_seconds": sec, "windows": win, "s_per_window": sec / win}
    W.write_json("gdn_followup_encode.json", out, __file__, EXTRA)


def transfer(blocks_bf, blocks_q, y, outer, layer) -> np.ndarray:
    """Train each fold on BF16 features of the training layers; predict held-out layers from quantized features."""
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


def quant():
    y, layer, head, _ = D.targets()
    outer = layer % 5
    res = {"addendum": "A2", "part": "F2", "variant": "strict", "n_heads": int(y.size)}
    # recorded fact: stock q4 GDN bytes vs plain Q8_0 requant of BF16 (layer 0, q/k/v/z rows)
    a = {n: x for n, x in D.layer_tensors(0, "q4") if n not in ("beta", "alpha")}
    b = {n: x for n, x in D.layer_tensors(0, "rq_Q8_0") if n not in ("beta", "alpha")}
    res["stock_q4_gdn_equals_plain_Q8_0_requant_layer0"] = bool(all(np.array_equal(a[n], b[n]) for n in a))
    bf = load("200M", "bf16")
    Xb = {k: feats(bf, layer, head, k, D.STRICT) for k in ("theta", "conv", "rp")}
    sd = Xb["conv"].std(0) + 1e-12
    p_ref = transfer([Xb["conv"], Xb["theta"]], [Xb["conv"], Xb["theta"]], y, outer, layer)
    res["bf16_reference_r2_conv+theta(fold loop)"] = F.r2(y, p_ref)
    for prec in PRECS:
        q = load("200M", prec)
        Xq = {k: feats(q, layer, head, k, D.STRICT) for k in ("theta", "conv", "rp")}
        e = {"ggml_type": "Q8_0 (stock UD-Q4_K_M GDN tensors)" if prec == "q4" else "Q4_K (plain requant of BF16, imatrix=NULL)"}
        # F2a displacement / D_between (per layer, BF16 geometry)
        disp = {}
        for k, scale in (("theta", None), ("conv_standardized", sd), ("conv_raw", None), ("rp", None)):
            kk = k.split("_")[0]
            r = []
            for L in D.GDN_LAYERS:
                m = layer == L
                B0, Bq = Xb[kk][m], Xq[kk][m]
                if scale is not None:
                    B0, Bq = B0 / scale, Bq / scale
                r.append(np.linalg.norm(Bq - B0, axis=1) / S.dbetween(B0))
            r = np.concatenate(r)
            disp[k] = {"median": float(np.median(r)), "max": float(r.max())}
        e["F2a_displacement_over_D_between"] = disp
        # F2b within-precision P3
        pc = F.cv_predict([Xq["conv"]], y, outer, layer)
        pt = F.cv_predict([Xq["theta"]], y, outer, layer)
        pf = F.cv_predict([Xq["conv"], Xq["theta"]], y, outer, layer)
        e["F2b_within_precision"] = {"r2_conventional": F.r2(y, pc), "r2_theta": F.r2(y, pt), "r2_conv+theta": F.r2(y, pf),
                                     "increment_theta_over_conventional": F.increment_test([Xq["conv"]], Xq["theta"], y, outer, layer,
                                                                                           n_perm=500, seed=31)}
        # F2c transfer BF16 -> quantized
        p_tr = transfer([Xb["conv"], Xb["theta"]], [Xq["conv"], Xq["theta"]], y, outer, layer)
        p_trc = transfer([Xb["conv"]], [Xq["conv"]], y, outer, layer)
        e["F2c_transfer_bf16_to_quantized"] = {"r2_conv+theta": F.r2(y, p_tr), "r2_conventional": F.r2(y, p_trc),
                                               "delta_vs_bf16_reference": F.r2(y, p_tr) - F.r2(y, p_ref),
                                               "ci95_layer_bootstrap": S.paired_boot(y, p_ref, p_tr, layer, F.r2)}
        inc = e["F2b_within_precision"]["increment_theta_over_conventional"]
        loss = -e["F2c_transfer_bf16_to_quantized"]["delta_vs_bf16_reference"]
        e["stable(A2 rule)"] = bool(inc["delta_r2"] > 0 and inc["p_value"] < 0.05 and loss < 0.5 * BF16_INCREMENT)
        res[prec] = e
    res["decision_stock_q4"] = res["q4"]["stable(A2 rule)"]
    W.write_json("gdn_followup_quant.json", res, __file__, EXTRA)


def diagnose():
    """POST HOC (not in Addendum A2): explain the stock-q4 F2c failure. Q8_0 is symmetric, so small weights round to
    exact zeros and the conventional `near_zero_frac` feature jumps ~10x; Q4_K (affine, with min) rarely yields exact
    zeros. Reports the per-feature shift, a Theta-only transfer, and transfers with near_zero_frac removed.
    The frozen A2 decision is unchanged by this diagnostic."""
    y, layer, head, _ = D.targets()
    outer = layer % 5
    names = [f"{r}.{n}" for r in D.STRICT for n in F.CONV_NAMES]
    keep = np.array([not n.endswith("near_zero_frac") for n in names])
    bf = load("200M", "bf16")
    Xb = {k: feats(bf, layer, head, k, D.STRICT) for k in ("theta", "conv")}
    sd = Xb["conv"].std(0) + 1e-12
    res = {"label": "post-hoc diagnostic; not a pre-registered test", "removed_features": [n for n, k in zip(names, keep) if not k]}
    ref = {"theta": transfer([Xb["theta"]], [Xb["theta"]], y, outer, layer),
           "conv_no_nzf+theta": transfer([Xb["conv"][:, keep], Xb["theta"]], [Xb["conv"][:, keep], Xb["theta"]], y, outer, layer),
           "conv_no_nzf": transfer([Xb["conv"][:, keep]], [Xb["conv"][:, keep]], y, outer, layer)}
    res["bf16_reference_r2"] = {k: F.r2(y, v) for k, v in ref.items()}
    for prec in PRECS:
        q = load("200M", prec)
        Xq = {k: feats(q, layer, head, k, D.STRICT) for k in ("theta", "conv")}
        shift = np.median(np.abs(Xq["conv"] - Xb["conv"]) / sd, axis=0)
        top = np.argsort(-shift)[:6]
        e = {"conv_feature_median_shift_in_bf16_sd_top6": {names[i]: float(shift[i]) for i in top}}
        tr = {"theta": transfer([Xb["theta"]], [Xq["theta"]], y, outer, layer),
              "conv_no_nzf+theta": transfer([Xb["conv"][:, keep], Xb["theta"]], [Xq["conv"][:, keep], Xq["theta"]], y, outer, layer),
              "conv_no_nzf": transfer([Xb["conv"][:, keep]], [Xq["conv"][:, keep]], y, outer, layer)}
        e["transfer_bf16_to_quantized"] = {k: {"r2": F.r2(y, v), "delta_vs_bf16_reference": F.r2(y, v) - F.r2(y, ref[k]),
                                              "ci95_layer_bootstrap": S.paired_boot(y, ref[k], v, layer, F.r2)} for k, v in tr.items()}
        res[prec] = e
    W.write_json("gdn_followup_quant_diagnostic.json", res, __file__, EXTRA)


if __name__ == "__main__":
    {"roles": roles, "encode": encode, "quant": quant, "diagnose": diagnose}[sys.argv[1]]()
