"""Stage D (PROTOCOL.md §D): second-subject retrieval, layout/semantics verification and lineage diagnostics.

  python stage_d_subject.py fetch     pinned range reads of the 36 GDN layers' in_proj_qkvz, in_proj_ba, A_log, dt_bias
  python stage_d_subject.py verify    checks 1-5, per-tensor sha256 -> results/stage_d_subject.json
No model code is downloaded or executed. No target statistic (h0 distribution) is computed here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tc_common as T  # noqa: E402
import q3n_source as Q  # noqa: E402

PARTS = ("in_proj_qkvz.weight", "in_proj_ba.weight", "A_log", "dt_bias")
LLAMA = Path("/data/qwen4-shootout-fable/.build/llama.cpp")
SOURCES = {"src/models/qwen3next.cpp": "native GDN graph (grouped V order, repeat-interleave of q/k, silu gate)",
           "src/models/qwen4exp.cpp": "Qwen4 native GDN graph (sigmoid output gate)",
           "src/models/delta-net-base.cpp": "shared gated delta-rule recurrence",
           "conversion/qwen.py": "HF -> GGUF converter (Qwen3NextModel._split_qkvz)"}


def fetch():
    for L in Q.GDN_LAYERS:
        for s in PARTS:
            ti = Q.tensor_info(Q.P.format(L=L) + s)
            Q.fetch("qwen3next", ti["shard"], tuple(ti["abs_range"]), kind="tensor", label=ti["name"])
        print("fetched layer", L, "total tensor bytes", Q.fetched_tensor_bytes(), flush=True)


def best_abs_cos(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    a = A / np.linalg.norm(A, axis=1, keepdims=True)
    b = B / np.linalg.norm(B, axis=1, keepdims=True)
    return np.abs(a @ b.T).max(1)


def verify():
    import stage_d_gdn as D
    import gguf_adapter as A
    out = {"subject": {"repo": Q.REPOS["qwen3next"][0], "revision": Q.rev("qwen3next")},
           "native_sources": {"llama_cpp_commit": "f7c9e791ea1695e3c3ae5912e387d707d37284d3",
                              "files": {k: {"sha256": T.W.sha256_file(LLAMA / k), "role": v} for k, v in SOURCES.items()}}}
    cfg = Q.config()
    out["config"] = {k: cfg[k] for k in ("hidden_size", "num_hidden_layers", "full_attention_interval", "linear_num_key_heads",
                                         "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
                                         "linear_conv_kernel_dim", "vocab_size", "num_experts", "torch_dtype")}
    assert (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"], cfg["linear_key_head_dim"],
            cfg["linear_value_head_dim"], cfg["hidden_size"]) == (Q.NK, Q.NV, Q.HD, Q.HD, Q.D)
    checks = {}
    # 1. layout: HF reshape semantics and converter semantics vs the adapter's slicing, on every GDN layer
    ok_hf = ok_conv = ok_ba = ok_shape = ok_finite = True
    sha = {}
    for L in Q.GDN_LAYERS:
        Wq = Q.qkvz(L)
        ok_shape &= Wq.shape == (12288, 2048)
        g4 = Wq.reshape(Q.NK, Q.GROUP, Q.D)                                     # HF: view(..., 16, 768) on the output dim
        q_, k_, v_, z_ = np.split(g4, np.cumsum([Q.HD, Q.HD, Q.R * Q.HD])[:3], axis=1)
        v_h, z_h = v_.reshape(Q.NV, Q.HD, Q.D), z_.reshape(Q.NV, Q.HD, Q.D)    # value.reshape(..., -1, head_v_dim)
        cv = Wq.T.reshape(Q.D, Q.NK, Q.GROUP)                                    # converter: permute(1,0).view(-1, 16, 768)
        cq, ck, cvv, cz = np.split(cv, np.cumsum([Q.HD, Q.HD, Q.R * Q.HD])[:3], axis=2)
        cv_rows = cvv.reshape(Q.D, -1).T.reshape(Q.NV, Q.HD, Q.D)              # qkv = cat(q,k,v).T ; native v view [hd, nv]
        cz_rows = cz.reshape(Q.D, -1).T.reshape(Q.NV, Q.HD, Q.D)
        for h in range(Q.NV):
            vh = Q.value_head(L, h)
            ok_hf &= np.array_equal(vh["v"], v_h[h]) and np.array_equal(vh["z"], z_h[h])
            ok_conv &= np.array_equal(vh["v"], cv_rows[h]) and np.array_equal(vh["z"], cz_rows[h])
        for g in range(Q.NK):
            kh = Q.key_head(L, g)
            ok_hf &= np.array_equal(kh["q"], q_[g]) and np.array_equal(kh["k"], k_[g])
            ok_conv &= np.array_equal(kh["q"], cq[:, g].T) and np.array_equal(kh["k"], ck[:, g].T)
        ba = Q.tensor(Q.P.format(L=L) + "in_proj_ba.weight")
        b4 = ba.reshape(Q.NK, 2 * Q.R, Q.D)
        bb, aa = b4[:, :Q.R].reshape(Q.NV, Q.D), b4[:, Q.R:].reshape(Q.NV, Q.D)
        mine = Q.beta_alpha(L)
        ok_ba &= np.array_equal(mine["beta"], bb) and np.array_equal(mine["alpha"], aa)
        st = Q.static_layer(L)
        ok_finite &= bool(np.isfinite(st["A_log"]).all() and np.isfinite(st["dt_bias"]).all()
                          and (np.exp(st["A_log"]) > 0).all() and (np.logaddexp(0, st["dt_bias"]) > 0).all()
                          and np.isfinite(st["h0"]).all())
        for s in PARTS:
            sha[Q.P.format(L=L) + s] = {**{k: v for k, v in Q.tensor_info(Q.P.format(L=L) + s).items() if k != "name"},
                                         "sha256": Q.tensor_sha256(Q.P.format(L=L) + s)}
    checks["1_layout_hf_reshape_equals_adapter"] = bool(ok_hf)
    checks["1_layout_converter_split_equals_adapter"] = bool(ok_conv)
    checks["1_layout_ba_hf_reshape_equals_adapter"] = bool(ok_ba)
    # 2. sharing: ggml_repeat_4d [hd,1,nk] -> [hd,R,nk], merged head index = i + R*g  => value head h reads key head h // R
    merged = np.array([[i + Q.R * g for i in range(Q.R)] for g in range(Q.NK)])
    checks["2_native_value_head_reads_key_head_h_div_2"] = bool(all(Q.key_of(merged[g, i]) == g
                                                                    for g in range(Q.NK) for i in range(Q.R)))
    checks["3_shapes_dtypes"] = bool(ok_shape and all(v["dtype"] == "BF16" for v in sha.values()))
    checks["3_A_log_dt_finite_and_positive_factors"] = bool(ok_finite)
    out["checks"] = checks
    out["all_checks_1_to_3_pass"] = all(checks.values())
    out["semantics"] = {
        "recurrence": "S_t = a_t S_{t-1} + b_t k_t (v_t - S_{t-1}^T k_t)^T (gated delta rule, delta-net-base.cpp), q,k L2-normalised after conv1d+SiLU",
        "decay": "g_t = softplus(a_t + dt_bias) * ssm_a, ssm_a = -exp(A_log) (qwen3next.cpp: alpha_biased -> softplus -> mul ssm_a)",
        "static_half_life": "h0 = ln 2 / (exp(A_log) * softplus(dt_bias)) tokens at a_t = 0 (identical definition to Qwen4, recomputed from Qwen3-Next's own A_log/dt_bias)",
        "update_gate": "beta_t = sigmoid(b_t)",
        "z_gate": {"qwen3next": "RMSNorm(o) * w * silu(z)", "qwen4": "RMSNorm(o) * w * sigmoid(z) (qwen4exp.cpp build_norm_gated)",
                   "consequence": "z is a multiplicative output gate in both but with different nonlinearity; frozen transfers are also reported without z"},
        "sharing": "value head h (grouped order) reads key head h // 2 (Qwen4 GGUF: j % 16; HF: h // 2)",
        "orientation": "safetensors (n_out, n_in) = PyTorch Linear rows = Theta rows; no transpose",
        "quantization_format": "BF16 safetensors (exact); requants only in Stage G via pinned ggml, imatrix=NULL",
        "adapter_compatibility": "per-head q/k/v/z slices are 128 x 2048 like Qwen4; same Theta LAPE string and window geometry",
    }
    out["tensor_sha256"] = sha
    out["bytes_fetched_tensors"] = Q.fetched_tensor_bytes()
    # 4. lineage vs Qwen4 (GDN ordinals 0, 10, 20, 29; roles v and z; GGUF BF16 Qwen4 rows)
    rng = np.random.default_rng(0)
    lin = {}
    for o in (0, 10, 20, 29):
        L4, L3 = D.GDN_LAYERS[o], Q.GDN_LAYERS[o]
        t4 = dict((n, a) for n, a in D.layer_tensors(L4, "bf16") if n[0] in "vz")
        for r in ("v", "z"):
            A4 = np.vstack([t4[f"{r}{j}"] for j in range(Q.NV)]).astype(np.float64)
            A3 = np.vstack([Q.value_head(L3, h)[r] for h in range(Q.NV)]).astype(np.float64)
            ref = rng.standard_normal(A3.shape)
            lin[f"gdn{o}_{r}"] = {"qwen4_block": L4, "qwen3next_block": L3,
                                  "median_best_abs_cos": float(np.median(best_abs_cos(A4, A3))),
                                  "random_reference_median_best_abs_cos": float(np.median(best_abs_cos(A4, ref))),
                                  "flat_cosine": float((A4.ravel() @ A3.ravel()) / (np.linalg.norm(A4) * np.linalg.norm(A3)))}
    vals = [v["median_best_abs_cos"] for v in lin.values()]
    refs = [v["random_reference_median_best_abs_cos"] for v in lin.values()]
    out["lineage_qwen3next_vs_qwen4"] = {"per_block_role": lin,
                                         "reading": "descendant" if np.median(vals) > 0.5 else (
                                             "independent initialization" if max(vals) <= 3 * max(refs) else "inconclusive")}
    # 5. diagnostic: Qwen3.5-35B-A3B layer-0 in_proj_z vs Qwen4 layer-0 z
    name = "model.language_model.layers.0.linear_attn.in_proj_z.weight"
    try:
        z35 = Q.tensor(name, "qwen35moe").astype(np.float64)
        A4 = np.vstack([t for n, t in D.layer_tensors(0, "bf16") if n[0] == "z"]).astype(np.float64)
        hz = A.hf_slice("model.language_model.layers.0.linear_attn.in_proj_z.weight").astype(np.float64)
        same_order = float((hz.ravel() @ z35.ravel()) / (np.linalg.norm(hz) * np.linalg.norm(z35)))
        bc = float(np.median(best_abs_cos(A4, z35)))
        rf = float(np.median(best_abs_cos(A4, rng.standard_normal(z35.shape))))
        out["lineage_qwen35_35b_a3b_vs_qwen4_diagnostic"] = {
            "repo": Q.REPOS["qwen35moe"][0], "revision": Q.rev("qwen35moe"), "tensor": name,
            "sha256": Q.tensor_sha256(name, "qwen35moe"), "median_best_abs_cos": bc, "random_reference": rf,
            "flat_cosine_same_hf_order": same_order,
            "reading": "descendant" if bc > 0.5 else ("independent initialization" if bc <= 3 * rf else "inconclusive")}
    except Exception as e:  # pragma: no cover
        out["lineage_qwen35_35b_a3b_vs_qwen4_diagnostic"] = {"error": repr(e)}
    out["bytes_fetched_tensors_incl_diagnostic"] = Q.fetched_tensor_bytes()
    T.write_json("stage_d_subject.json", out, __file__)
    print("checks", checks, out["lineage_qwen3next_vs_qwen4"]["reading"],
          out["lineage_qwen35_35b_a3b_vs_qwen4_diagnostic"].get("reading"))


if __name__ == "__main__":
    {"fetch": fetch, "verify": verify}[sys.argv[1]]()
