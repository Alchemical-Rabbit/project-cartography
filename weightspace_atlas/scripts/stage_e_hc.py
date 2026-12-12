"""Stage E: HC block-0 routing / precision sensitivity, primary comparison P4 (PROTOCOL.md §6).

Units are independent static perturbations of the block-0 attention inject rows (4 x 8192), each a
bounded in-memory copy. Target: exact census-frequency-weighted mean |dw| with
w_s = 2 sigmoid(W_inject[s] . (RMSNorm([e,e,e,e]) * gamma) / 4)  (external_checkpoint xc_hc_precision).
No HC routing is modified anywhere; nothing is executed but this arithmetic and Theta's encoder.
Writes results/stage_e_hc.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import atlas_lib as AL  # noqa: E402
import features as F  # noqa: E402
import lape_rules as LR  # noqa: E402
import xc_hc_precision as XH  # noqa: E402  (external-checkpoint addendum, read-only import)
import urllib.request  # noqa: E402

EXTRA = {"protocol_sha256": AL.PROTOCOL_SHA}
QTYPES = ["Q8_0", "Q6_K", "Q5_K", "Q5_0", "Q4_K", "Q4_0", "IQ4_NL", "Q3_K", "Q2_K"]


def _no_network(*a, **k):
    raise RuntimeError("network disabled in Stage E: remote tensors must come from the local cache")


urllib.request.urlopen = _no_network
XH.X.urllib.request.urlopen = _no_network


def matched(delta: np.ndarray, norm: float) -> np.ndarray:
    return delta * (norm / np.linalg.norm(delta))


def main():
    C, X = XH.C, XH.X
    toks = np.concatenate([np.asarray(XH.ST.store(s)["arr"]["tokens"]) for s in ("assays", "historical", "reference")])
    u, c = np.unique(toks, return_counts=True)
    wt = c / c.sum()
    gamma = C.tensor_f32("blk.0.hc_attn_norm.weight", "bf16").reshape(4, 2048).astype(np.float64)
    emb = C.tensor_rows_f32("token_embd.weight", u, "bf16").astype(np.float32)
    inj_full = C.tensor_f32(XH.INJ, "bf16").astype(np.float32)
    W0 = inj_full[-4:].astype(np.float64)
    w_ref = XH.write_weights(emb, W0, gamma)

    # read input xn = RMSNorm([e,e,e,e]) * gamma (8192-d), frequency-weighted top-64 principal subspace
    x = np.tile(emb.astype(np.float64), (1, 4)).reshape(len(emb), 4, 2048)
    xn = (x / np.sqrt(np.mean(x ** 2, axis=2, keepdims=True) + XH.HP.eps()) * gamma).reshape(len(emb), -1)
    mu = wt @ xn
    cov = (xn - mu).T @ ((xn - mu) * wt[:, None])
    evals, evecs = np.linalg.eigh(cov)
    U64 = evecs[:, ::-1][:, :64]
    del x, cov

    def target(Wp):
        d = np.abs(XH.write_weights(emb, Wp, gamma) - w_ref)
        return float(wt @ d.mean(1))

    units = []
    for qt in QTYPES:
        raw = X.ggml_requant(inj_full.reshape(-1), qt, 8192)
        assert raw is not None, qt
        Wq = X.dequant(raw, qt).reshape(inj_full.shape)[-4:].astype(np.float64)
        dq = Wq - W0
        nrm = float(np.linalg.norm(dq))
        units.append({"family": "quantization", "level": qt, "seed": None, "delta": dq})
        for s in range(3):
            g = np.random.default_rng(1000 + 10 * QTYPES.index(qt) + s).standard_normal(W0.shape)
            units.append({"family": "gaussian", "level": qt, "seed": s, "delta": matched(g, nrm)})
        for r in (1, 4):
            for s in range(2):
                rg = np.random.default_rng(2000 + 100 * r + 10 * QTYPES.index(qt) + s)
                lr = rg.standard_normal((4, r)) @ rg.standard_normal((r, 8192))
                units.append({"family": "low_rank", "level": qt, "seed": s, "rank": r, "delta": matched(lr, nrm)})
        for side in ("in", "out"):
            for s in range(2):
                g = np.random.default_rng(3000 + (side == "out") * 500 + 10 * QTYPES.index(qt) + s).standard_normal(W0.shape)
                gp = g @ U64 @ U64.T
                units.append({"family": "orientation", "level": qt, "seed": s, "side": side,
                              "delta": matched(gp if side == "in" else g - gp, nrm)})

    th = TR.Theta("200M")
    lape = {"inject": th.lape_vector(LR.hc_string())}
    ref = th.encode([("inject", W0.astype(np.float32))], lape)
    ref_tok = ref.token_latents(0).astype(np.float64); ref_pool = ref.pooled(0).astype(np.float64)
    conv_ref = F.conventional(W0)
    rows = []
    for un in units:
        Wp = W0 + un["delta"]
        e = th.encode([("inject", Wp.astype(np.float32))], lape)
        tl = e.token_latents(0).astype(np.float64)
        cos_rows = np.sum(Wp * W0, 1) / (np.linalg.norm(Wp, axis=1) * np.linalg.norm(W0, axis=1))
        rows.append({k: v for k, v in un.items() if k != "delta"} | {
            "target_mean_abs_dw": target(Wp),
            "log_rel_err": float(np.log10(np.linalg.norm(un["delta"]) / np.linalg.norm(W0))),
            "angular_err": float(np.mean(np.arccos(np.clip(cos_rows, -1, 1)))),
            "conv_disp": float(np.linalg.norm(F.conventional(Wp) - conv_ref)),
            "theta_tok_frob": float(np.linalg.norm(tl - ref_tok)),
            "theta_pooled": float(np.linalg.norm(e.pooled(0) - ref_pool)),
            "rp_disp": float(np.linalg.norm(F.random_projection(Wp) - F.random_projection(W0))),
            "read_subspace_energy": float(np.linalg.norm(un["delta"] @ U64) / np.linalg.norm(un["delta"])),
        })
    fam = np.array([r["family"] for r in rows])
    y = np.log10([r["target_mean_abs_dw"] for r in rows])

    def col(k, log=True):
        v = np.array([r[k] for r in rows], np.float64)
        return (np.log10(v + 1e-30) if log else v)[:, None]
    preds = {"log_rel_err": [col("log_rel_err", False)],
             "angular_err": [col("angular_err")],
             "conventional_disp": [col("conv_disp")],
             "theta_token_frob": [col("theta_tok_frob")],
             "theta_pooled": [col("theta_pooled")],
             "random_projection_disp": [col("rp_disp")],
             "theta_tok+rel_err": [col("theta_tok_frob"), col("log_rel_err", False)],
             "conv+rel_err": [col("conv_disp"), col("log_rel_err", False)],
             "read_subspace_energy+rel_err(oracle: uses the embedding distribution)": [col("read_subspace_energy", False), col("log_rel_err", False)]}
    lofo = {}
    for name, blocks in preds.items():
        p = F.cv_predict(blocks, y, fam, fam, k=2)
        per = {f: F.spearman(y[fam == f], p[fam == f]) if (fam == f).sum() > 2 else None for f in np.unique(fam)}
        lofo[name] = {"r2": F.r2(y, p), "spearman": F.spearman(y, p), "spearman_within_heldout_family": per}
    # within-level analysis: at matched norm, does theta displacement rank perturbations by target?
    within = {}
    for k in ("theta_tok_frob", "theta_pooled", "conv_disp", "rp_disp", "angular_err", "read_subspace_energy"):
        s = []
        for qt in QTYPES:
            m = np.array([r["level"] == qt for r in rows])
            s.append(W.spearman(col(k, False)[m, 0], y[m]))
        within[k] = {"median_spearman_across_levels": float(np.median(s)), "by_level": dict(zip(QTYPES, s))}
    # checkpoint configurations: descriptive only
    ck = {}
    for name, Wc in (("stock_ud_q4km(Q8_0 inject)", C.tensor_f32(XH.INJ, "q4")[-4:].astype(np.float64)),):
        e = th.encode([("inject", Wc.astype(np.float32))], lape)
        ck[name] = {"target_mean_abs_dw": target(Wc), "theta_tok_frob": float(np.linalg.norm(e.token_latents(0) - ref_tok))}
    try:
        typ, raw = XH.remote_tensor("daslab_gsq_iq2s", XH.INJ)
        Wd = X.dequant(raw, typ).reshape(inj_full.shape)[-4:].astype(np.float64)
        e = th.encode([("inject", Wd.astype(np.float32))], lape)
        ck["daslab_gsq(published inject, cached bytes)"] = {"type": typ, "target_mean_abs_dw": target(Wd),
                                                           "theta_tok_frob": float(np.linalg.norm(e.token_latents(0) - ref_tok))}
    except RuntimeError as ex:
        ck["daslab_gsq"] = {"skipped": str(ex)}
    ck["note"] = "DavidAU Q4_K / Q8_0 injects are byte-identical to plain requant of BF16 (external-checkpoint payloads), i.e. the quantization units Q4_K and Q8_0 above."
    # zero-LAPE sensitivity on reference and one unit
    ez = th.encode([("inject", W0.astype(np.float32))], {"inject": th.zero_lape()})
    res = {"n_units": len(rows), "families": sorted(set(fam)), "levels": QTYPES, "census_tokens": int(u.size),
           "census_events": int(c.sum()), "read_subspace_top64_variance_share": float(evals[::-1][:64].sum() / evals.sum()),
           "P4_leave_one_family_out": lofo, "within_level_matched_norm": within, "checkpoint_configurations_descriptive": ck,
           "lape_sensitivity_zero_vs_lora_string_pooled_dist": float(np.linalg.norm(ez.pooled(0) - ref_pool)),
           "units": rows}
    W.write_json("stage_e_hc.json", res, __file__, EXTRA)


if __name__ == "__main__":
    main()
