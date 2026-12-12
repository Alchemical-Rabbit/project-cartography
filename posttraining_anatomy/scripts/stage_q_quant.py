"""§Q (PROTOCOL.md): quantisation and export controls on a fixed roster; plain matched requantisation with the pinned
ggml quantiser (no imatrix), in the GGUF export layout (out_proj columns in GGUF value-head order), plus the stock
UD-Q4_K_M as a reference magnitude. No quantised checkpoint is produced (per-tensor arrays in memory only).

Writes results/quant_controls.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import anatomy as A  # noqa: E402
import acquire as Q  # noqa: E402
import metrics as M  # noqa: E402

np = P.np
sys.path.insert(0, str(P.CARTO / "scripts"))
sys.path.insert(0, str(P.CARTO / "external_checkpoint" / "scripts"))
import carto_common as C  # noqa: E402
import xc_common as XC  # noqa: E402

TYPES = ("Q8_0", "Q4_K")
GDN_L, QSA_L = (0, 13, 26), (3, 19, 35)
PERM = np.array([A.hf_value_head(j) for j in range(A.NV)])
COLPERM = np.concatenate([np.arange(h * A.HD, (h + 1) * A.HD) for h in PERM])
INV_COLPERM = np.argsort(COLPERM)


def roster():
    out = []
    for L in GDN_L:
        for s in ("in_proj_qkv", "in_proj_z", "out_proj"):
            out.append(A.gdn_prefix(L) + s + ".weight")
    for L in QSA_L:
        for s in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append(f"model.language_model.layers.{L}.self_attn.{s}.weight")
    return out


def requant(name: str, W: np.ndarray, t: str) -> np.ndarray:
    """Dequantised plain requantisation in the GGUF layout, returned in HF layout."""
    is_out = name.endswith("out_proj.weight")
    Wg = W[:, COLPERM] if is_out else W
    raw = XC.ggml_requant(np.ascontiguousarray(Wg, np.float32), t, Wg.shape[1])
    D = XC.dequant(raw, t)[: Wg.size].reshape(Wg.shape).astype(np.float64)
    return D[:, INV_COLPERM] if is_out else D


def ud_stock(name: str):
    """Stock UD-Q4_K_M tensor (dequantised) in HF layout, and its GGUF type."""
    L = int(name.split(".layers.")[1].split(".")[0])
    if "linear_attn" in name:
        if name.endswith("out_proj.weight"):
            g = f"blk.{L}.ssm_out.weight"
            return C.tensor_f32(g, "q4").astype(np.float64)[:, INV_COLPERM], C.tensor_type(g, "q4")
        g = f"blk.{L}.attn_qkv_gate.weight"
        X = C.tensor_f32(g, "q4").astype(np.float64)
        inv = np.argsort(PERM)
        if name.endswith("in_proj_z.weight"):
            z = X[8192:12288].reshape(A.NV, A.HD, -1)
            return z[inv].reshape(4096, -1), C.tensor_type(g, "q4")
        v = X[4096:8192].reshape(A.NV, A.HD, -1)[inv].reshape(4096, -1)
        return np.concatenate([X[:4096], v], 0), C.tensor_type(g, "q4")
    m = {"q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v", "o_proj": "attn_output"}[name.split(".")[-2]]
    g = f"blk.{L}.{m}.weight"
    return C.tensor_f32(g, "q4").astype(np.float64), C.tensor_type(g, "q4")


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a.ravel() @ b.ravel()) / (na * nb)) if na and nb else None


def main():
    res = {}
    for name in roster():
        W0 = M.f64(P.stock_raw(name))
        q0 = {t: requant(name, W0, t) for t in TYPES}
        dq = {t: q0[t] - W0 for t in TYPES}
        ud, udt = ud_stock(name)
        dud = ud - W0
        row = {"stock": {"fro_w0": float(np.linalg.norm(W0)), **{f"fro_dquant_{t}": float(np.linalg.norm(dq[t])) for t in TYPES},
                         "cos_dq8_dq4": cos(dq["Q8_0"], dq["Q4_K"]), "ud_q4km_type": udt, "fro_d_ud": float(np.linalg.norm(dud)),
                         "cos_dud_dq4": cos(dud, dq["Q4_K"])}}
        for d in P.DERIVS:
            if not Q.tensor_complete(d, name):
                row[d] = {"status": "not fully known"}
                continue
            u1 = Q.deriv_u16(d, name)
            W1 = M.f64(u1)
            dl = W1 - W0
            if not dl.any():
                row[d] = {"status": "unchanged"}
                continue
            ch = u1 != P.stock_raw(name)
            U, s, Vt = M.svd_cached(d, name, dl)
            r = {"fro_dlearned": float(np.linalg.norm(dl)), "ratio_learned_over_ud": float(np.linalg.norm(dl) / np.linalg.norm(dud)),
                 "cos_learned_ud": cos(dl, dud)}
            for t in TYPES:
                q1 = requant(name, W1, t)
                ddel = q1 - q0[t]
                proj = np.einsum("ir,ir->r", U[:, :16], ddel @ Vt[:16].T) / s[:16]
                r[t] = {"ratio_learned_over_quant": float(np.linalg.norm(dl) / np.linalg.norm(dq[t])),
                        "cos_learned_quant": cos(dl, dq[t]),
                        "projection_retention": float((ddel * dl).sum() / (dl * dl).sum()),
                        "distortion": float(((ddel - dl) ** 2).sum() / (dl * dl).sum()),
                        "cos_delivered_learned": cos(ddel, dl),
                        "top16_direction_retention": proj.tolist(),
                        "equalised_fraction_of_changed": float((q1[ch] == q0[t][ch]).mean()),
                        "delivered_changed_fraction": float((ddel != 0).mean())}
            row[d] = r
        res[name] = row
        print(name, flush=True)
    summ = {}
    for d in P.DERIVS:
        for t in TYPES:
            vals = [v[d][t] for v in res.values() if t in v.get(d, {})]
            if vals:
                summ[f"{d}:{t}"] = {k: float(np.median([x[k] for x in vals])) for k in
                                    ("ratio_learned_over_quant", "cos_learned_quant", "projection_retention", "distortion",
                                     "cos_delivered_learned", "equalised_fraction_of_changed")}
                summ[f"{d}:{t}"]["n"] = len(vals)
                summ[f"{d}:{t}"]["median_top1_direction_retention"] = float(np.median([x["top16_direction_retention"][0] for x in vals]))
        vals = [v[d] for v in res.values() if "ratio_learned_over_ud" in v.get(d, {})]
        if vals:
            summ[f"{d}:UD-Q4_K_M_stock_reference"] = {"median_ratio_learned_over_ud": float(np.median([x["ratio_learned_over_ud"] for x in vals])),
                                                      "median_cos_learned_ud": float(np.median([x["cos_learned_ud"] for x in vals]))}
    P.write_json("quant_controls.json", {"roster": roster(), "types": TYPES, "tensors": res, "summary": summ,
                                         "ggml_library": str(C.LLAMA_CPP / "build/bin/libggml-base.so"),
                                         "note": "Plain requantisation without importance matrix; the stock UD-Q4_K_M is a commercial mixed allocation used only as a reference magnitude."}, __file__)


if __name__ == "__main__":
    main()
