"""Priority 3 — learned hyper-connection read/write pathways: static weights + CPU reconstruction.

Static (all 40 layers x {attn, ffn} + final head + MTP head):
  gamma_s      per-stream RMSNorm gain (folded 1+w) — scale of stream s in the read
  W_down       block norms by input stream — how much each stream drives the low-rank read gate
  W_up         block norms by output stream — gate logits per stream
  W_inject     4x4 block norms [output stream, input stream] — what decides each stream's write weight
Reconstruction (F64, from exact captured residuals; NOT bitwise native):
  l_last-L is the exact input of block L+1 (src/models/qwen4exp.cpp:507-563), so the attention read of
  block L+1 is recomputed for L in {7, 19, 23, 31, 34}, and the final head mixer from l_last-39:
      xn_s = RMSNorm(x_s) gamma_s;  gate = W_up silu(W_down xn / 4);  inject = W_inject xn / 4
      mixed = (1/4) sum_s sigmoid(gate_s) * xn_s  (exact per-stream decomposition), w_s = 2 sigmoid(inject_s)
  Verification: Phase III l_last-39 -> head mixer -> output.weight must reproduce the native top_id.
  Then: per-stream share of the read, per-stream decomposition of the native top-vs-runner-up logit
  margin, and a per-stream "lens" (rank of the native top token under each stream alone).

Output: results/hc_pathways.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402
import streams_structure as S  # noqa: E402

HC, D = 4, 2048
EPS = None


def eps():
    global EPS
    if EPS is None:
        EPS = float(C.fields("q4")["qwen4exp.attention.layer_norm_rms_epsilon"])
    return EPS


def hc_weights(prefix: str, kind: str):
    """prefix e.g. 'blk.8.hc_attn' or 'output_hc' or 'blk.40.nextn.hc_head'."""
    g = C.tensor_f32(f"{prefix}_norm.weight").reshape(HC, D).astype(np.float64)
    up = C.tensor_f32(f"{prefix}_up.weight").astype(np.float64)              # (8192, 256)
    idx = C.tensor_index("q4")
    if f"{prefix}_down_inject.weight" in idx:
        di = C.tensor_f32(f"{prefix}_down_inject.weight").astype(np.float64)  # (260, 8192)
        down, inj = di[:-HC], di[-HC:]
    else:
        down = C.tensor_f32(f"{prefix}_down.weight").astype(np.float64)
        inj = C.tensor_f32(f"{prefix}_inject.weight").astype(np.float64) if f"{prefix}_inject.weight" in idx else None
    return {"gamma": g, "down": down, "up": up, "inject": inj}


def static_summary(w):
    g, down, up, inj = w["gamma"], w["down"], w["up"], w["inject"]
    out = {
        "gamma_mean_abs_by_stream": np.mean(np.abs(g), axis=1).round(4).tolist(),
        "gamma_cos_between_streams": (g @ g.T / np.outer(np.linalg.norm(g, axis=1), np.linalg.norm(g, axis=1))).round(3).tolist(),
        "down_fro_by_input_stream": [float(np.linalg.norm(down[:, s * D:(s + 1) * D])) for s in range(HC)],
        "up_fro_by_output_stream": [float(np.linalg.norm(up[s * D:(s + 1) * D])) for s in range(HC)],
    }
    if inj is not None:
        out["inject_fro_out_by_in"] = [[float(np.linalg.norm(inj[o, s * D:(s + 1) * D])) for s in range(HC)] for o in range(HC)]
    return out


def read(X, w):
    """X [n, 4, 2048] -> dict of reconstructed read quantities (float64)."""
    Z = X.astype(np.float64)
    xn = Z / np.sqrt(np.mean(Z ** 2, axis=2, keepdims=True) + eps()) * w["gamma"]
    flat = xn.reshape(len(Z), -1)
    lo = flat @ w["down"].T / HC
    lo = lo / (1 + np.exp(-lo))
    gate = (lo @ w["up"].T).reshape(len(Z), HC, D)
    sg = 1 / (1 + np.exp(-gate))
    contrib = sg * xn / HC                                                    # [n, 4, 2048]
    mixed = contrib.sum(1)
    out = {"xn": xn, "sig_gate": sg, "contrib": contrib, "mixed": mixed}
    if w["inject"] is not None:
        inj = flat @ w["inject"].T / HC
        out["write_w"] = 2 / (1 + np.exp(-inj))
    return out


def q(a, ps=(5, 25, 50, 75, 95)):
    return {str(p): float(np.quantile(np.asarray(a), p / 100)) for p in ps}


def read_summary(r):
    m = r["mixed"]
    share = np.einsum("nsd,nd->ns", r["contrib"], m) / np.sum(m ** 2, axis=1, keepdims=True)
    out = {
        "mean_sigmoid_gate_by_stream": {s: q(r["sig_gate"][:, s].mean(1)) for s in range(HC)},
        "read_share_by_stream": {s: q(share[:, s]) for s in range(HC)},
        "contrib_rms_by_stream_median": np.median(np.sqrt(np.mean(r["contrib"] ** 2, axis=2)), axis=0).tolist(),
    }
    if "write_w" in r:
        out["write_weight_by_stream"] = {s: q(r["write_w"][:, s]) for s in range(HC)}
        out["write_weight_corr"] = np.corrcoef(r["write_w"].T).round(3).tolist()
    return out


def main():
    res = {"static": {}, "reconstruction": {}}
    # ---- static, all layers
    for il in range(40):
        for kind in ("attn", "ffn"):
            res["static"][f"blk.{il}.{kind}"] = static_summary(hc_weights(f"blk.{il}.hc_{kind}", kind))
    res["static"]["output_head"] = static_summary(hc_weights("output_hc", "head"))
    res["static"]["mtp_head"] = static_summary(hc_weights("blk.40.nextn.hc_head", "head"))
    print("static done")

    # ---- reconstruction on Phase III
    X3, meta3 = S.load_phase3()
    for L in (7, 19, 31):
        w = hc_weights(f"blk.{L + 1}.hc_attn", "attn")
        res["reconstruction"][f"phase3_attn_read_blk{L + 1}_from_l_last-{L}"] = read_summary(read(X3[L], w))
    wh = hc_weights("output_hc", "head")
    rh = read(X3[39], wh)
    res["reconstruction"]["phase3_final_head_from_l_last-39"] = read_summary(rh)
    W_out = C.tensor_f32("output.weight").astype(np.float32)                 # (248320, 2048)
    mixed = rh["mixed"].astype(np.float32)
    logits = mixed @ W_out.T                                                   # [n, V]
    top = np.array([m["top_id"] for m in meta3]); run = np.array([m["runner_up_id"] for m in meta3])
    margin_native = np.array([m["top_margin"] for m in meta3])
    am = logits.argmax(1)
    li = np.arange(len(top))
    margin_rec = logits[li, top] - logits[li, run]
    ver = {"n": len(top), "top_id_match": int(np.sum(am == top)),
           "margin_abs_err": q(np.abs(margin_rec - margin_native)),
           "margin_rel_err_median": float(np.median(np.abs(margin_rec - margin_native) / np.abs(margin_native)))}
    # exact per-stream decomposition of the native top-vs-runner-up margin
    dW = (W_out[top] - W_out[run]).astype(np.float64)                         # [n, 2048]
    per_stream = np.einsum("nsd,nd->ns", rh["contrib"], dW)
    share = per_stream / per_stream.sum(1, keepdims=True)
    ver["margin_share_by_stream"] = {s: q(share[:, s]) for s in range(HC)}
    ver["margin_contribution_by_stream"] = {s: q(per_stream[:, s]) for s in range(HC)}
    ver["fraction_frames_stream_alone_preserves_sign"] = (per_stream > 0).mean(0).tolist()
    del logits
    # per-stream lens: rank of the native top token when only stream s (gated) is read
    lens = {}
    for s in range(HC):
        ls = (rh["contrib"][:, s].astype(np.float32) * HC) @ W_out.T
        rank = (ls > ls[li, top][:, None]).sum(1)
        lens[s] = {"top1_fraction": float(np.mean(rank == 0)), "rank": q(rank, (25, 50, 75))}
        del ls
    ver["per_stream_lens"] = lens
    res["reconstruction"]["phase3_final_readout_verification"] = ver
    print("final readout verification", {k: v for k, v in ver.items() if k in ("n", "top_id_match", "margin_rel_err_median")})
    print("margin share", {s: round(v["50"], 3) for s, v in ver["margin_share_by_stream"].items()})
    print("lens", {s: v["top1_fraction"] for s, v in lens.items()})

    # stream-3 dominant direction at l_last-39: what does it covary with? (descriptive)
    Z3 = X3[39][:, 3].astype(np.float64)
    mu = Z3.mean(0)
    U, Sv, Vt = np.linalg.svd(Z3 - mu, full_matrices=False)
    pc1 = (Z3 - mu) @ Vt[0]
    rms3 = np.sqrt(np.mean(Z3 ** 2, axis=1))
    covar = {"var_fraction_pc1": float(Sv[0] ** 2 / np.sum(Sv ** 2)),
             "corr_pc1_with_stream3_rms": float(np.corrcoef(pc1, rms3)[0, 1]),
             "corr_pc1_with_top_margin": float(np.corrcoef(pc1, margin_native)[0, 1]),
             "cos_pc1_with_stream3_mean": float(Vt[0] @ mu / np.linalg.norm(mu)),
             "mean_sigmoid_head_gate_stream3": float(rh["sig_gate"][:, 3].mean())}
    offs = np.array([m["offset"] if m["offset"] is not None else 99 for m in meta3])
    covar["pc1_median_by_offset"] = {int(o): float(np.median(pc1[offs == o])) for o in np.unique(offs)}
    # projection of pc1 onto the unembedding: top tokens (descriptive)
    proj = W_out @ Vt[0].astype(np.float32)
    covar["unembedding_cos_pc1_extremes"] = {
        "max": float(proj.max() / np.linalg.norm(W_out[proj.argmax()])),
        "min": float(proj.min() / np.linalg.norm(W_out[proj.argmin()]))}
    res["reconstruction"]["phase3_stream3_l39_pc1"] = covar
    print("stream3 pc1", covar)

    # ---- reconstruction on Phase VII-O (layers 24, 35 attention reads)
    for split in ("discovery", "validation"):
        X7, meta7 = S.load_phase7o(split)
        for L in (23, 34):
            w = hc_weights(f"blk.{L + 1}.hc_attn", "attn")
            r = read(X7[L], w)
            summ = read_summary(r)
            # write weights by stage (descriptive)
            stages = np.array([m["stage"] for m in meta7])
            summ["write_weight_median_by_stage"] = {st: np.median(r["write_w"][stages == st], axis=0).round(4).tolist()
                                                    for st in sorted(set(stages))}
            summ["sigmoid_gate_mean_by_stage"] = {st: np.median(r["sig_gate"][stages == st].mean(2), axis=0).round(4).tolist()
                                                  for st in sorted(set(stages))}
            res["reconstruction"][f"phase7o_{split}_attn_read_blk{L + 1}_from_l_last-{L}"] = summ
            del r
        del X7
    for k, v in res["reconstruction"].items():
        if "read_share_by_stream" in v:
            print(k, "share", {s: round(x["50"], 3) for s, x in v["read_share_by_stream"].items()},
                  "gate", {s: round(x["50"], 3) for s, x in v["mean_sigmoid_gate_by_stream"].items()},
                  "w", {s: round(x["50"], 3) for s, x in v.get("write_weight_by_stream", {}).items()})
    C.write_json(C.RESULTS / "hc_pathways.json", res, __file__)


if __name__ == "__main__":
    main()
