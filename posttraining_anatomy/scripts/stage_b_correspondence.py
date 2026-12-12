"""Stage B: canonical tensor correspondence and verification of the stock reference against known BF16 values.

(1) TENSOR_CORRESPONDENCE.json: for every one of the 1,466 HF tensors, its logical component (anatomy.py),
    physical location in each subject (file, absolute byte range), the corresponding tensor of the local BF16 GGUF
    used by Cartography I-IV and the declared transform (identity, value-head permutation, fusion, F32 upcast,
    converter-computed), plus the GDN head map and MRI join keys.
(2) Verification (results/stage_b_verification.json): the local stock HF BF16 values reproduce the Cartography
    GGUF values exactly under the declared transforms (bitwise for BF16 / exact upcast for F32; tolerance only for the
    converter-computed ssm_a = -exp(A_log)); experts and Engram rows are checked on frozen deterministic samples;
    the Cartography IV per-head static features recomputed from HF-sliced stock tensors equal the cached Cartography IV
    features; static log10 h0 from HF A_log/dt_bias equals the Cartography IV target. Also: config vs the
    Cartography I inventory.
No payload is fetched here.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import anatomy as A  # noqa: E402

np = P.np
sys.path.insert(0, str(P.CARTO / "scripts"))
import carto_common as C  # noqa: E402

PERM = np.array([A.hf_value_head(j) for j in range(A.NV)])           # GGUF value head j <- HF head PERM[j]
RNG_SEED = 20261212


def gg(name: str):
    """GGUF tensor as numpy array in numpy (reversed-ne) shape: uint16 view for BF16, float32 for F32."""
    _, t = C.tensor_index("bf16")[name]
    data = np.asarray(t.data)
    shp = C.numpy_shape(t)
    tt = t.tensor_type.name
    if tt == "BF16":
        return data.view(np.uint16).reshape(shp), tt
    if tt == "F32":
        return data.view(np.float32).reshape(shp), tt
    raise ValueError(tt)


def hf(name: str) -> np.ndarray:
    assert P.tensor_loc("stock_local", name)["dtype"] == "BF16"
    return P.stock_raw(name)                 # zero-copy view: only touched pages are read


def f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def eq_bf16(h: np.ndarray, g: np.ndarray, gt: str) -> bool:
    if gt == "BF16":
        return bool(np.array_equal(h, g))
    return bool(np.array_equal(f32(h), g))                              # exact BF16 -> F32 upcast


def vperm_rows(x: np.ndarray, base: int = 0) -> np.ndarray:
    """Rows of HF value-head blocks (128 each, starting at base) reordered into GGUF head order."""
    blocks = [x[base + h * A.HD: base + (h + 1) * A.HD] for h in PERM]
    return np.concatenate(blocks, 0)


def gguf_map(name: str) -> dict:
    """Declared GGUF counterpart and transform for an HF tensor name (None for tensors absent from the GGUF)."""
    c = A.classify(name)
    L = c["layer"]
    blk = f"blk.{40 if c['mtp'] else L}."
    leaf = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
    hcs = {"attn": "hc_attn_", "mlp": "hc_ffn_"}
    if c["component"] == "vision":
        return {"gguf": None, "transform": "vision tower not in the local text GGUF"}
    if name == "model.language_model.embed_tokens.weight":
        return {"gguf": "token_embd.weight", "transform": "identity"}
    if name == "lm_head.weight":
        return {"gguf": "output.weight", "transform": "identity"}
    if "hyper_connection_mixer" in name:
        pre = "blk.40.nextn.hc_head_" if c["mtp"] else "output_hc_"
        m = {"hc_norm": "norm", "input_mix_weight_down": "down", "input_mix_weight_up": "up"}[leaf]
        return {"gguf": pre + m + ".weight", "transform": "F32 upcast, +1 (converter stores 1+w)" if m == "norm" else "identity"}
    if "_hyper_connection." in name:
        side = "attn" if "attn_hyper" in name else "mlp"
        p = blk + hcs[side]
        if leaf == "hc_norm":
            return {"gguf": p + "norm.weight", "transform": "F32 upcast, +1 (converter stores 1+w)"}
        if leaf == "input_mix_weight_up":
            return {"gguf": p + "up.weight", "transform": "identity"}
        if leaf == "input_mix_weight_down":
            return {"gguf": p + "down_inject.weight", "transform": "fused: rows [0,256) of down_inject"}
        if leaf == "block_inject_weight":
            return {"gguf": p + "down_inject.weight", "transform": "fused: rows [256,260) of down_inject"}
    comp = c["component"] if not c["mtp"] else c["sub"]
    if comp == "gdn_qkv" or comp == "gdn_z":
        return {"gguf": blk + "attn_qkv_gate.weight", "transform": "fused attn_qkv_gate rows [q|k|v|z]; v and z blocks in GGUF value-head order j <- HF head 2(j%16)+j//16"}
    if comp == "gdn_ab":
        return {"gguf": blk + "ssm_beta_alpha.weight", "transform": "fused ssm_beta_alpha rows [beta(b)|alpha(a)], value-head permuted"}
    if name.endswith("A_log"):
        return {"gguf": blk + "ssm_a", "transform": "converter-computed ssm_a = -exp(A_log) (F32), value-head permuted"}
    if name.endswith("dt_bias"):
        return {"gguf": blk + "ssm_dt.bias", "transform": "F32 upcast, value-head permuted"}
    if comp == "gdn_conv":
        return {"gguf": blk + "ssm_conv1d.weight", "transform": "F32 upcast, [8192,1,4]->[8192,4]; v channels value-head permuted"}
    if comp == "gdn_norm":
        return {"gguf": blk + "ssm_norm.weight", "transform": "F32 upcast"}
    if comp == "gdn_out":
        return {"gguf": blk + "ssm_out.weight", "transform": "columns in GGUF value-head order"}
    q = {"qsa_q": "attn_q", "qsa_k": "attn_k", "qsa_v": "attn_v", "qsa_o": "attn_output"}
    if comp in q:
        return {"gguf": blk + q[comp] + ".weight", "transform": "identity"}
    if comp == "qsa_qk_norm":
        return {"gguf": blk + ("attn_q_norm" if "q_norm" in name else "attn_k_norm") + ".weight", "transform": "F32 upcast, +1 (converter stores 1+w)"}
    if comp == "qsa_indexer":
        if "index_qk_proj" in name:
            return {"gguf": blk + "indexer.q_proj.weight + indexer.k_proj.weight", "transform": "split: rows [0,512) q_proj, [512,640) k_proj"}
        return {"gguf": blk + ("indexer.q_norm" if "q_layernorm" in name else "indexer.k_norm") + ".weight", "transform": "F32 upcast, +1 (converter stores 1+w)"}
    if comp == "moe_routed":
        if "gate_up" in name:
            return {"gguf": blk + "ffn_gate_exps.weight + ffn_up_exps.weight", "transform": "split per expert: rows [0,512) gate, [512,1024) up"}
        return {"gguf": blk + "ffn_down_exps.weight", "transform": "identity per expert"}
    if comp == "moe_router":
        return {"gguf": blk + "ffn_gate_inp.weight", "transform": "F32 upcast"}
    if comp == "moe_shared_gate":
        return {"gguf": blk + "ffn_gate_inp_shexp.weight", "transform": "F32 upcast"}
    if comp == "moe_shared":
        r = {"gate_proj": "gate", "up_proj": "up", "down_proj": "down"}[leaf]
        return {"gguf": blk + f"ffn_{r}_shexp.weight", "transform": "identity"}
    if comp == "engram_table":
        i = int(name.split("shard_")[1].split(".")[0])
        return {"gguf": "per_layer_token_embd.weight", "transform": f"rows [{i * 1250028},{(i + 1) * 1250028}) of the single GGUF table"}
    if comp == "engram_meta":
        return {"gguf": None, "transform": "I64 addressing metadata (GGUF stores addressing in KV metadata; checked against config)"}
    if comp == "engram_proj":
        return {"gguf": blk + ("ple_key" if "key_proj" in name else "ple_value") + ".weight", "transform": "identity"}
    if comp == "engram_conv":
        return {"gguf": blk + "ple_conv1d.weight", "transform": "[8192,1,4]->[8192,4]"}
    if comp == "engram_norm":
        return {"gguf": blk + "ple_" + leaf + ".weight", "transform": "F32 upcast, +1 (converter stores 1+w)"}
    if c["mtp"]:
        if "fc_embedding" in name or "fc_hidden" in name:
            return {"gguf": "blk.40.nextn.eh_proj.weight", "transform": "fused eh_proj columns [fc_embedding | fc_hidden] (order verified)"}
        if "pre_fc_norm_embedding" in name:
            return {"gguf": "blk.40.nextn.enorm.weight", "transform": "F32 upcast, +1 (converter stores 1+w)"}
        if "pre_fc_norm_hidden" in name:
            return {"gguf": "blk.40.nextn.hnorm.weight", "transform": "F32 upcast, +1 (converter stores 1+w)"}
    return {"gguf": None, "transform": "unmapped"}


def check(name: str, rng) -> dict:
    """Exact comparison of the HF stock tensor with its GGUF counterpart under the declared transform."""
    c = A.classify(name)
    m = gguf_map(name)
    if m["gguf"] is None:
        return {"checked": False, **m}
    comp = c["component"] if not c["mtp"] else c["sub"]
    leaf = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
    out = {"checked": True, **m}
    try:
        if comp in ("gdn_qkv", "gdn_z"):
            g, gt = gg(m["gguf"])
            h = hf(name)
            if comp == "gdn_qkv":
                ok = np.array_equal(h[:4096], g[:4096]) and np.array_equal(vperm_rows(h, 4096), g[4096:8192])
            else:
                ok = np.array_equal(vperm_rows(h), g[8192:12288])
            out["exact"] = bool(ok)
        elif comp == "gdn_ab":
            g, gt = gg(m["gguf"])
            h = hf(name)
            part = g[:32] if name.endswith("in_proj_b.weight") else g[32:]
            out["exact"] = bool(np.array_equal(h[PERM], part))
        elif name.endswith("A_log"):
            g, _ = gg(m["gguf"])
            a = f32(hf(name)).astype(np.float64)
            rel = np.abs(g.astype(np.float64) + np.exp(a[PERM])) / np.abs(g.astype(np.float64))
            out.update({"exact": None, "max_rel_err_vs_minus_exp": float(rel.max()), "within_f32_tol": bool(rel.max() < 1e-6)})
        elif name.endswith("dt_bias"):
            g, _ = gg(m["gguf"])
            out["exact"] = bool(np.array_equal(f32(hf(name))[PERM], g))
        elif comp == "gdn_conv":
            g, _ = gg(m["gguf"])
            h = f32(hf(name)).reshape(8192, 4)
            hh = np.concatenate([h[:4096], vperm_rows(h, 4096)], 0)
            out["exact"] = bool(np.array_equal(hh, g))
        elif comp == "gdn_out":
            g, _ = gg(m["gguf"])
            h = hf(name)
            hh = np.concatenate([h[:, p * A.HD:(p + 1) * A.HD] for p in PERM], 1)
            out["exact"] = bool(np.array_equal(hh, g))
        elif comp == "qsa_indexer" and "index_qk_proj" in name:
            gq, _ = gg(name_blk(c) + "indexer.q_proj.weight")
            gk, _ = gg(name_blk(c) + "indexer.k_proj.weight")
            h = hf(name)
            out["exact"] = bool(np.array_equal(h[:512], gq) and np.array_equal(h[512:], gk))
        elif comp == "moe_routed":
            L = c["layer"] if not c["mtp"] else 40
            es = np.sort(rng.choice(A.N_EXP, 8, replace=False))
            h = hf(name)
            if "gate_up" in name:
                gq, _ = gg(f"blk.{L}.ffn_gate_exps.weight")
                gu, _ = gg(f"blk.{L}.ffn_up_exps.weight")
                ok = all(np.array_equal(h[e, :512], gq[e]) and np.array_equal(h[e, 512:], gu[e]) for e in es)
            else:
                gd, _ = gg(f"blk.{L}.ffn_down_exps.weight")
                ok = all(np.array_equal(h[e], gd[e]) for e in es)
            out.update({"exact": bool(ok), "sampled_experts": es.tolist()})
        elif comp == "engram_table":
            i = int(name.split("shard_")[1].split(".")[0])
            g, _ = gg("per_layer_token_embd.weight")
            rows = np.sort(rng.choice(1250028, 4096, replace=False))
            h = hf(name)
            out.update({"exact": bool(np.array_equal(h[rows], g[i * 1250028 + rows])), "sampled_rows": 4096})
        elif "_hyper_connection." in name and leaf in ("input_mix_weight_down", "block_inject_weight"):
            g, _ = gg(m["gguf"])
            h = hf(name)
            part = g[:256] if leaf == "input_mix_weight_down" else g[256:260]
            out["exact"] = bool(np.array_equal(h, part))
        elif c["mtp"] and ("fc_embedding" in name or "fc_hidden" in name):
            g, _ = gg(m["gguf"])
            h = hf(name)
            a, b = g[:, :2048], g[:, 2048:]
            out["exact_first_half"] = bool(np.array_equal(h, a))
            out["exact_second_half"] = bool(np.array_equal(h, b))
            out["exact"] = out["exact_first_half"] or out["exact_second_half"]
        else:
            g, gt = gg(m["gguf"])
            h = hf(name)
            if h.ndim == 3 and h.shape[1] == 1:
                h = h.reshape(h.shape[0], h.shape[2])
            if g.shape != h.shape and g.size == h.size:
                g = g.reshape(h.shape)
            if "+1" in m["transform"]:
                out["exact"] = bool(np.array_equal(f32(h) + np.float32(1), g))
            else:
                out["exact"] = eq_bf16(h, g, gt)
            if not out["exact"] and gt == "F32":
                d = np.abs(f32(h).astype(np.float64) - g.astype(np.float64))
                out["max_abs_diff"] = float(d.max())
    except KeyError as e:
        out.update({"checked": False, "error": f"missing GGUF tensor {e}"})
    return out


def name_blk(c: dict) -> str:
    return f"blk.{40 if c['mtp'] else c['layer']}."


def features_reproduce_iv(layers=(0, 13, 28)) -> dict:
    """Cartography IV strict per-head features recomputed from HF-sliced stock tensors vs IV's cached GGUF features."""
    sys.path.insert(0, str(P.TCD / "scripts"))
    import tc_common as TC  # noqa: F401  (pins Cartography IV geometry module)
    import geometry as G
    import features as F
    out = {}
    for L in layers:
        cache = np.load(TC.CACHE / "static" / "qwen4" / f"L{L}_bf16.npz", allow_pickle=False)
        ts = A.gdn_head_slices(f32(hf(A.gdn_prefix(L) + "in_proj_qkv.weight")), f32(hf(A.gdn_prefix(L) + "in_proj_z.weight")))
        geo = G.layer_geometry(ts)
        mx_conv = max(float(np.max(np.abs(F.conventional(a) - cache[f"conv:{n}"]))) for n, a in ts)
        mx_geo = max(float(np.max(np.abs(geo["mat"][n] - cache[f"geo:{n}"]))) for n, _ in ts)
        mx_cross = max(float(np.max(np.abs(G.head_cross(geo, j, j % 16) - cache[f"cross:v{j}"]))) for j in range(A.NV))
        out[L] = {"max_abs_diff_conv": mx_conv, "max_abs_diff_geo": mx_geo, "max_abs_diff_cross": mx_cross}
    return out


def targets_reproduce_iv() -> dict:
    sys.path.insert(0, str(P.TCD / "scripts"))
    import tc_common as TC
    hd = TC.read_json("stage_c_heads.json")["heads"] if (TC.RESULTS / "stage_c_heads.json").exists() else None
    rows = []
    for L in A.GDN_LAYERS:
        a = f32(hf(A.gdn_prefix(L) + "A_log")).astype(np.float64)
        d = f32(hf(A.gdn_prefix(L) + "dt_bias")).astype(np.float64)
        h0 = np.log(2) / (np.exp(a) * np.log1p(np.exp(d)))
        for j in range(A.NV):
            rows.append((L, j, float(np.log10(h0[PERM[j]]))))
    ref = {}
    if hd:
        for r in hd:
            if "log10_h0" in r:
                ref[(int(r["layer"]), int(r.get("value_head_gguf", r.get("value_head", -1))))] = float(r["log10_h0"])
    diffs = [abs(v - ref[(L, j)]) for L, j, v in rows if (L, j) in ref]
    return {"n_heads": len(rows), "n_matched_to_iv": len(diffs), "max_abs_diff_log10_h0_vs_iv": max(diffs) if diffs else None}


def main():
    rng = np.random.default_rng(RNG_SEED)
    names = sorted(P.weight_map("stock_local"))
    corr, ver = [], {}
    for n in names:
        c = A.classify(n)
        row = {"name": n, **{k: c[k] for k in ("component", "family", "layer", "mtp", "sub")}}
        for key in ("stock_local", "swift", "tc"):
            t = P.tensor_loc(key, n)
            row[{"stock_local": "stock", "swift": "swift", "tc": "tc"}[key]] = {"file": t["file"], "start": t["start"], "end": t["end"]}
        t = P.tensor_loc("stock_local", n)
        row.update({"dtype": t["dtype"], "shape": t["shape"], "elements": int(np.prod(t["shape"])), **gguf_map(n)})
        corr.append(row)
        ver[n] = check(n, rng)
        if c["component"] in ("gdn_qkv",) and not c["mtp"]:
            row["logical_slices"] = {"q": [0, 2048], "k": [2048, 4096], "v": [4096, 8192], "key_heads": 16, "value_heads": 32, "head_dim": 128}
    gdn_heads = [{"unit_id": f"qwen4.blk.{L}.gdn.vhead.{j}", "layer": L, "value_head_gguf": j, "value_head_hf": int(PERM[j]),
                  "key_head": j % A.NK, "pair_partner_gguf": (j + 16) % 32} for L in A.GDN_LAYERS for j in range(A.NV)]
    checked = {k: v for k, v in ver.items() if v.get("checked")}
    exact_fail = sorted(k for k, v in checked.items() if v.get("exact") is False)
    ssm_a = [v["max_rel_err_vs_minus_exp"] for v in checked.values() if "max_rel_err_vs_minus_exp" in v]
    by_comp = {}
    for k, v in ver.items():
        c = A.classify(k)
        key = c["component"] if not c["mtp"] else "mtp:" + str(c["sub"])
        b = by_comp.setdefault(key, {"n": 0, "checked": 0, "exact": 0, "not_exact": 0, "unchecked_reason": set()})
        b["n"] += 1
        if v.get("checked"):
            b["checked"] += 1
            b["exact"] += v.get("exact") is True
            b["not_exact"] += v.get("exact") is False
        else:
            b["unchecked_reason"].add(v.get("transform") or v.get("error"))
    for b in by_comp.values():
        b["unchecked_reason"] = sorted(x for x in b["unchecked_reason"] if x)
    cfg = json.loads((P.STOCK_LOCAL / "config.json").read_text())["text_config"]
    inventory = {"num_hidden_layers": cfg["num_hidden_layers"] == 40, "full_attention_interval": cfg["full_attention_interval"] == 4,
                 "gdn_layers_30": len(A.GDN_LAYERS) == 30, "qsa_layers": A.QSA_LAYERS,
                 "linear_heads_16k_32v_128": (cfg["linear_num_key_heads"], cfg["linear_num_value_heads"], cfg["linear_key_head_dim"]) == (16, 32, 128),
                 "experts_256_top8": (cfg["num_experts"], cfg["num_experts_per_tok"]) == (256, 8), "hc_count_4_lowrank_256": (cfg["hc_count"], cfg["hc_lowrank"]) == (4, 256),
                 "ngram_3_heads_8_parts_128": (cfg["ngram_size"], cfg["heads_per_ngram"], cfg["split_ngram_parts"]) == (3, 8, 128),
                 "output_gate_sigmoid": cfg["output_gate_type"] == "sigmoid", "vocab_248320_untied": (cfg["vocab_size"], cfg["tie_word_embeddings"]) == (248320, False),
                 "ple_layer_ids": cfg["ple_layer_ids"], "mtp_layers": cfg["mtp_num_hidden_layers"]}
    res = {"n_tensors": len(names), "n_checked_against_gguf": len(checked),
           "all_checked_bf16_exact": not exact_fail, "not_exact": exact_fail,
           "ssm_a_max_rel_err": max(ssm_a) if ssm_a else None,
           "by_component": by_comp, "per_tensor": ver,
           "config_inventory_checks": inventory,
           "iv_features_from_hf_slices": features_reproduce_iv(),
           "iv_targets_from_hf_A_log_dt_bias": targets_reproduce_iv(),
           "gguf_file": str(C.BF16_GGUF).replace(str(Path.home()), "~"), "gguf_sha256_note": "local Cartography BF16 GGUF; read-only"}
    P.write_json("stage_b_verification.json", res, __file__)
    P.write_json("TENSOR_CORRESPONDENCE.json", {"schema": "cartography.posttraining_anatomy.tensor_correspondence/1",
                                               "subjects": {k: {"repo": v[0], "revision": v[1]} for k, v in P.REPOS.items()},
                                               "conventions": {"gguf_value_head_to_hf": "h = 2 (j % 16) + j // 16", "hf_value_head_reads_key_head": "h // 2",
                                                               "gguf_value_head_reads_key_head": "j % 16", "byte_ranges": "absolute [start, end) in the named file",
                                                               "unit_id": "qwen4.blk.<L>.gdn.vhead.<GGUF j> (Cartography IV convention)"},
                                               "tensors": corr, "gdn_heads": gdn_heads}, __file__, results_dir=P.PA)


if __name__ == "__main__":
    main()
