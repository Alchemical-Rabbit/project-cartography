"""Addendum A1 (PROTOCOL_ADDENDUM_1B_GDN.md): Theta-1B vs Theta-200M on the GDN heads.

  python size_gdn.py qualify 200M|1B   Q1 reproducibility, Q2 function-preserving permutations, Q3 zero metadata
                                       (layers 8, 24), Q4 cost; 1B starts with the two-window timing gate
  python size_gdn.py compare           R2/R3 paired size effects (layer bootstrap) and Q2 prediction shifts,
                                       after `stage_d_gdn.py 1B` has produced R1
Writes results/size_gdn_qualify_<size>.json and results/size_comparison.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import features as F  # noqa: E402
import gguf_adapter as A  # noqa: E402
import lape_rules as LR  # noqa: E402
import stage_d_gdn as D  # noqa: E402
import carto_common as C  # noqa: E402

ADD = W.WSA / "PROTOCOL_ADDENDUM_1B_GDN.md"
EXTRA = {"protocol_sha256": W.sha256_file(W.WSA / "PROTOCOL.md"), "addendum_sha256": W.sha256_file(ADD)}
QL = (8, 24)
PERM_K = np.random.default_rng(81).permutation(128)
PERM_V = np.random.default_rng(82).permutation(128)


def strict(lay: dict, kind: str = "theta") -> np.ndarray:
    return np.array([D.head_features(lay, j, kind, D.STRICT) for j in range(D.NV)])


def dbetween(X: np.ndarray) -> float:
    d = np.linalg.norm(X[:, None] - X[None], axis=-1)
    return float(np.median(d[np.triu_indices(len(X), 1)]))


def delta_rule_invariance(L: int = 8, j: int = 0, T: int = 64) -> dict:
    """float64 gated delta-rule reference on real weights of one head: output unchanged under PERM_K / PERM_V."""
    qk = {s.role: a.astype(np.float64) for s, a in A.gdn_key_head(L, j % D.NK)}
    vz = {s.role: a.astype(np.float64) for s, a in A.gdn_value_head(L, j)}
    ba = {s.role: a.astype(np.float64) for s, a in A.gdn_beta_alpha(L)}
    a = C.tensor_f32(f"blk.{L}.ssm_a", "bf16").astype(np.float64)[j]
    dt = C.tensor_f32(f"blk.{L}.ssm_dt.bias", "bf16").astype(np.float64)[j]
    wn = C.tensor_f32(f"blk.{L}.ssm_norm.weight", "bf16").astype(np.float64)               # (128,), shared by heads
    Wo = C.tensor_f32(f"blk.{L}.ssm_out.weight", "bf16").astype(np.float64)[:, j * 128:(j + 1) * 128]  # any (2048 x 128) block
    X = np.random.default_rng(5).standard_normal((T, 2048))

    def run(Wq, Wk, Wv, Wz, wn_, Wo_):
        S = np.zeros((128, 128))
        ys = []
        for x in X:
            q = Wq @ x; q /= np.linalg.norm(q)
            k = Wk @ x; k /= np.linalg.norm(k)
            v = Wv @ x
            beta = 1 / (1 + np.exp(-(ba["beta"][j] @ x)))
            g = np.exp(np.logaddexp(0, ba["alpha"][j] @ x + dt) * a)
            S = g * S
            S = S + beta * np.outer(k, v - S.T @ k)
            o = S.T @ q
            zz = Wz @ x
            ys.append(Wo_ @ (o / np.sqrt(np.mean(o ** 2) + 1e-6) * wn_ * zz / (1 + np.exp(-zz))))
        return np.array(ys)
    y0 = run(qk["q"], qk["k"], vz["v"], vz["z"], wn, Wo)
    yk = run(qk["q"][PERM_K], qk["k"][PERM_K], vz["v"], vz["z"], wn, Wo)
    yv = run(qk["q"], qk["k"], vz["v"][PERM_V], vz["z"][PERM_V], wn[PERM_V], Wo[:, PERM_V])
    sc = np.abs(y0).max()
    return {"layer": L, "value_head": j, "tokens": T, "max_rel_diff_perm_k": float(np.abs(yk - y0).max() / sc),
            "max_rel_diff_perm_v": float(np.abs(yv - y0).max() / sc),
            "note": "conv1d (channel-wise) omitted: its q/k/v channels permute with the same pi; ssm_norm and ssm_out columns permuted with pi_v"}


def qualify(size: str):
    th = TR.Theta(size)
    out = {"size": size, "layers": list(QL), "n_params": th.n_params}
    # Q4 timing gate (1B): two windows
    tens = D.layer_tensors(8)
    strs = LR.gdn_strings()
    lp = {n: th.lape_vector(strs[n.rstrip("0123456789")]) for n, _ in tens}
    t0 = time.time(); e2 = th.encode(tens[:4], {n: lp[n] for n, _ in tens[:4]}); gate = (time.time() - t0) / e2.latents.shape[0]
    out["Q4_timing_gate_s_per_window"] = gate
    if gate > 4.0:
        out["stopped"] = "encode cost > 4 s/window (Addendum A1 budget rule)"
        W.write_json(f"size_gdn_qualify_{size}.json", out, __file__, EXTRA)
        raise SystemExit(out["stopped"])
    # Q1 reproducibility: two full encodes of layer 8
    t0 = time.time(); ea = th.encode(tens, lp); eb = th.encode(tens, lp); t_full = time.time() - t0
    sd = float(ea.latents[ea.valid].std())
    out["Q1_repeat_max_abs_diff_over_token_sd"] = float(np.abs(ea.latents - eb.latents).max()) / sd
    out["Q4_encode_s_per_window"] = t_full / (2 * ea.latents.shape[0])
    # Q2 / Q3 encodes (cached under external/cache/<size>/gdn/)
    q2 = {}
    q3 = {}
    for L in QL:
        base = D.encode_layer(th, L)
        pk = D.encode_layer(th, L, tag="_permk", tensors=D.layer_tensors(L, perm_k=PERM_K))
        pv = D.encode_layer(th, L, tag="_permv", tensors=D.layer_tensors(L, perm_v=PERM_V))
        zl = D.encode_layer(th, L, tag="_zerolape", zero_lape=True)
        B0 = strict(base); db = dbetween(B0)
        q2[L] = {"D_between_strict": db}
        for name, lay in (("perm_k", pk), ("perm_v", pv)):
            r = np.linalg.norm(strict(lay) - B0, axis=1) / db
            q2[L][name] = {"median_ratio": float(np.median(r)), "max_ratio": float(r.max())}
            # conventional and RP must be exactly invariant to row permutations (sanity)
            q2[L][name]["conv_max_abs_change"] = float(np.abs(strict(lay, "conv") - strict(base, "conv")).max())
        r = np.linalg.norm(strict(zl) - B0, axis=1) / db
        q3[L] = {"zero_lape_median_ratio": float(np.median(r)), "max_ratio": float(r.max())}
    out["Q2_symmetry"] = q2
    out["Q3_metadata_zero_vs_vproj"] = q3
    if size == "200M":
        out["Q2_function_preservation_float64"] = delta_rule_invariance()
    W.write_json(f"size_gdn_qualify_{size}.json", out, __file__, EXTRA)


def paired_boot(y, pa, pb, groups, fn, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        s = np.concatenate([idx[g] for g in rng.choice(ug, ug.size, replace=True)])
        vals.append(fn(y[s], pb[s]) - fn(y[s], pa[s]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def compare():
    y, layer, head, _ = D.targets()
    outer = layer % 5
    th = {s: {L: np.load(W.CACHE / s / "gdn" / f"L{L}_bf16.npz") for L in D.GDN_LAYERS} for s in ("200M", "1B")}
    res = {"addendum": "A1", "n_heads": int(y.size)}
    r1 = json.loads((W.RESULTS / "stage_d_gdn_1B.json").read_text())
    r0 = json.loads((W.RESULTS / "stage_d_gdn.json").read_text())
    for variant, roles in (("primary", D.PRIMARY), ("strict", D.STRICT)):
        feat = lambda s, kind: np.array([D.head_features(th[s][L], j, kind, roles) for L, j in zip(layer, head)])  # noqa: E731
        conv = feat("200M", "conv")
        T0, T1 = feat("200M", "theta"), feat("1B", "theta")
        p = {"conv+theta200M": F.cv_predict([conv, T0], y, outer, layer), "conv+theta1B": F.cv_predict([conv, T1], y, outer, layer),
             "theta200M": F.cv_predict([T0], y, outer, layer), "theta1B": F.cv_predict([T1], y, outer, layer),
             "conv+theta200M+theta1B": F.cv_predict([conv, T0, T1], y, outer, layer)}
        v = {k: {"r2": F.r2(y, x), "spearman": F.spearman(y, x)} for k, x in p.items()}
        v["R1_1B_increment_theta_over_conventional"] = r1[f"P3_{variant}"]["increment_theta_over_conventional"]
        v["200M_increment_theta_over_conventional"] = r0[f"P3_{variant}"]["increment_theta_over_conventional"]
        v["R2_delta_r2_conv+theta_1B_minus_200M"] = {"estimate": F.r2(y, p["conv+theta1B"]) - F.r2(y, p["conv+theta200M"]),
                                                    "ci95_layer_bootstrap": paired_boot(y, p["conv+theta200M"], p["conv+theta1B"], layer, F.r2)}
        v["R3_delta_r2_theta_alone_1B_minus_200M"] = {"estimate": F.r2(y, p["theta1B"]) - F.r2(y, p["theta200M"]),
                                                     "ci95_layer_bootstrap": paired_boot(y, p["theta200M"], p["theta1B"], layer, F.r2)}
        # Q2 prediction shifts (strict only): model fit on the other 29 layers' unpermuted heads
        if variant == "strict":
            shifts = {}
            for s, T in (("200M", T0), ("1B", T1)):
                for L in QL:
                    te = np.where(layer == L)[0]; tr = np.where(layer != L)[0]
                    sdy = float(y[te].std())
                    for pname in ("permk", "permv"):
                        lp_ = np.load(W.CACHE / s / "gdn" / f"L{L}_bf16_{pname}.npz")
                        Tp = T.copy(); Tp[te] = strict(lp_)
                        for bname, mk in (("theta", lambda TT: [TT]), ("conv+theta", lambda TT: [conv, TT])):
                            a0 = F.fit_predict(mk(T), y, tr, te, layer); a1 = F.fit_predict(mk(Tp), y, tr, te, layer)
                            shifts[f"{s}|L{L}|{pname}|{bname}"] = float(np.median(np.abs(a1 - a0)) / sdy)
            v["Q2_median_abs_prediction_shift_over_within_layer_sd"] = shifts
        res[variant] = v
    st = res["strict"]
    ci = st["R2_delta_r2_conv+theta_1B_minus_200M"]["ci95_layer_bootstrap"]
    rep = st["R1_1B_increment_theta_over_conventional"]
    res["decision_1B_materially_improves_P3"] = bool(ci[0] > 0 and rep["delta_r2"] > 0 and rep["p_value"] < 0.05)
    res["R1_replicates_strict"] = bool(rep["delta_r2"] > 0 and rep["p_value"] < 0.05)
    q = {s: json.loads((W.RESULTS / f"size_gdn_qualify_{s}.json").read_text()) for s in ("200M", "1B")}
    res["qualification"] = {s: {k: v for k, v in d.items() if k != "provenance"} for s, d in q.items()}
    W.write_json("size_comparison.json", res, __file__, EXTRA)


if __name__ == "__main__":
    if sys.argv[1] == "qualify":
        qualify(sys.argv[2])
    else:
        compare()
