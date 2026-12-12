"""Step 6 (exploratory, static): how each file's precision perturbs one exactly reconstructible
Cartography quantity -- the block-0 attention HC lane write weights.

At block 0 every stream holds the token embedding e, so the write weight of stream s is exactly
  w_s = 2 sigmoid( W_inject[s] . (RMSNorm(x) * gamma) / 4 ),  x = [e, e, e, e]
(qwen4exp.cpp:430-456; Cartography II engram_census/scripts/logebo_check.py). Only the
embedding row and the inject rows (last 4 rows of blk.0.hc_attn_down_inject) depend on the file.

Variants (token set and frequencies: the Cartography II census corpora):
  bf16            our immutable BF16 GGUF (reference)
  stock_ud_q4km   token_embd Q5_K, inject Q8_0 (local)
  davidau_q4km    token_embd Q4_K, inject Q4_K. The inject tensor is range-read whole (1.2 MB)
                  and checked to equal the runtime's no-imatrix Q4_K of BF16; embedding rows are
                  that re-quantization (payloads.json: token_embd window exact).
  davidau_q8_0    token_embd Q8_0, inject Q8_0 (re-quantization; exact per payloads.json)
  daslab_gsq      token_embd BF16 (exact), inject = the published GSQ Q8_0 tensor (range-read, 2.2 MB)
Output: results/hc_block0_precision.json
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402
import xc_headers as H  # noqa: E402
import census_stats as ST  # noqa: E402
import hc_pathways as HP  # noqa: E402

C = X.C
HC, D = 4, 2048
INJ = "blk.0.hc_attn_down_inject.weight"


def remote_tensor(lab: str, name: str) -> tuple[str, bytes]:
    k, p = H.MAIN_FULL[lab]
    hdr, _ = X.remote_header(k, p)
    t = X.tensor_map(hdr)[name]
    return t["type"], X.fetch(k, p, (t["abs_offset"], t["abs_offset"] + t["n_bytes"] - 1))


def write_weights(emb: np.ndarray, inj: np.ndarray, gamma: np.ndarray) -> np.ndarray:
    out = np.empty((len(emb), HC))
    for a in range(0, len(emb), 4096):
        e = emb[a:a + 4096].astype(np.float64)
        x = np.repeat(e[:, None, :], HC, axis=1)
        xn = x / np.sqrt(np.mean(x ** 2, axis=2, keepdims=True) + HP.eps()) * gamma
        logit = xn.reshape(len(e), -1) @ inj.T / HC
        out[a:a + 4096] = 2 / (1 + np.exp(-logit))
    return out


def requant_rows(rows: np.ndarray, typ: str) -> np.ndarray:
    raw = X.ggml_requant(rows.reshape(-1), typ, rows.shape[1])
    return X.dequant(raw, typ).reshape(rows.shape)


def main() -> None:
    toks = np.concatenate([np.asarray(ST.store(s)["arr"]["tokens"]) for s in ("assays", "historical", "reference")])
    u, c = np.unique(toks, return_counts=True)
    wt = c / c.sum()
    gamma = C.tensor_f32("blk.0.hc_attn_norm.weight", "bf16").reshape(HC, D).astype(np.float64)
    assert np.array_equal(gamma, C.tensor_f32("blk.0.hc_attn_norm.weight", "q4").reshape(HC, D))

    emb_bf = C.tensor_rows_f32("token_embd.weight", u, "bf16").astype(np.float32)
    inj_full_bf = C.tensor_f32(INJ, "bf16").astype(np.float32)            # (260, 8192)
    inj_bf = inj_full_bf[-HC:]

    v = {"bf16": (emb_bf, inj_bf)}
    v["stock_ud_q4km"] = (C.tensor_rows_f32("token_embd.weight", u, "q4"), C.tensor_f32(INJ, "q4")[-HC:])
    typ, raw = remote_tensor("davidau_q4km", INJ)
    rq = X.ggml_requant(inj_full_bf.reshape(-1), typ, inj_full_bf.shape[1])
    davidau_inject_exact = raw == rq
    v["davidau_q4km"] = (requant_rows(emb_bf, "Q4_K"), X.dequant(raw, typ).reshape(inj_full_bf.shape)[-HC:])
    v["davidau_q8_0"] = (requant_rows(emb_bf, "Q8_0"), X.dequant(X.ggml_requant(inj_full_bf.reshape(-1), "Q8_0", 8192),
                                                                 "Q8_0").reshape(inj_full_bf.shape)[-HC:])
    typ_d, raw_d = remote_tensor("daslab_gsq_iq2s", INJ)
    v["daslab_gsq"] = (emb_bf, X.dequant(raw_d, typ_d).reshape(inj_full_bf.shape)[-HC:])

    W = {k: write_weights(e, i, gamma) for k, (e, i) in v.items()}
    ref = W["bf16"]

    def wq(x, ps=(50, 95, 99, 99.9)):
        o = np.argsort(x)
        cw = np.cumsum(wt[o])
        return {str(p): float(x[o][min(len(x) - 1, np.searchsorted(cw, p / 100))]) for p in ps}

    res = {"tokens": int(u.size), "events": int(c.sum()), "davidau_inject_equals_requant_of_bf16": bool(davidau_inject_exact),
           "types": {"davidau_q4km_inject": typ, "daslab_inject": typ_d},
           "reference_freq_weighted_median_w": [wq(ref[:, s])["50"] for s in range(HC)], "variants": {}}
    for k, w in W.items():
        if k == "bf16":
            continue
        d = np.abs(w - ref)
        res["variants"][k] = {
            "abs_dw_freq_weighted_quantiles_by_stream": {s: wq(d[:, s]) for s in range(HC)},
            "max_abs_dw_by_stream": d.max(0).tolist(),
            "median_w_by_stream": [wq(w[:, s])["50"] for s in range(HC)],
            "event_fraction_abs_dw_gt_0.01_by_stream": [float(wt @ (d[:, s] > 0.01)) for s in range(HC)],
            "event_fraction_abs_dw_gt_0.05_by_stream": [float(wt @ (d[:, s] > 0.05)) for s in range(HC)],
            "closed_lane_opened_tokens": int(((ref < 0.05) & (w >= 0.25)).any(1).sum()),
            "top_tokens_by_abs_dw": [{"token": int(u[i]), "count": int(c[i]), "stream": int(np.argmax(d[i])),
                                      "w_ref": float(ref[i, np.argmax(d[i])]), "w": float(w[i, np.argmax(d[i])])}
                                     for i in np.argsort(-d.max(1))[:5]],
        }
    X.write_json("hc_block0_precision.json", {
        "quantity": "block-0 attention HC write weights w_s = 2 sigmoid(inject_s), exact from token embeddings",
        "evidence_class": "reconstructed_static_value",
        **res}, __file__)
    print({k: (round(v["max_abs_dw_by_stream"][3], 4), [round(x["99"], 4) for x in v["abs_dw_freq_weighted_quantiles_by_stream"].values()],
               v["closed_lane_opened_tokens"], v["top_tokens_by_abs_dw"][:2]) for k, v in res["variants"].items()}, res["davidau_inject_equals_requant_of_bf16"])


if __name__ == "__main__":
    main()
