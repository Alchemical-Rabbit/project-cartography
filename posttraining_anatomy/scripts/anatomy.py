"""Architecture-aware component taxonomy and logical slices for Qwen4-35B-A3B HF tensors (Cartography V, Stage B).

Every HF tensor name maps to one logical component (fine) and one family (coarse). Physical identity (name, file,
byte range) and logical identity (component, layer, logical slice) are kept separately. Logical slices used here
(verified against the local BF16 GGUF in stage_b_correspondence.py):
  GDN in_proj_qkv [8192, 2048]: rows [0,2048) q (16 key heads x 128), [2048,4096) k, [4096,8192) v (32 HF value heads x 128)
  GDN in_proj_z   [4096, 2048]: 32 HF value heads x 128 rows
  GDN out_proj    [2048, 4096]: columns = 32 HF value heads x 128
  GDN in_proj_a / in_proj_b [32, 2048], A_log / dt_bias [32]: HF value-head order; HF value head h reads key head h // 2
  GDN conv1d [8192, 1, 4]: channels follow the in_proj_qkv row order (q | k | v)
  GGUF value head j <-> HF value head 2 (j % 16) + j // 16 (Cartography III adapter; re-verified in Stage B)
  routed experts gate_up_proj [256, 1024, 2048]: per expert e, rows [0,512) gate, [512,1024) up; down_proj [256, 2048, 512]
"""
from __future__ import annotations

import re

N_LAYERS = 40
QSA_LAYERS = [L for L in range(N_LAYERS) if (L + 1) % 4 == 0]          # 3, 7, ..., 39
GDN_LAYERS = [L for L in range(N_LAYERS) if (L + 1) % 4 != 0]          # 30 layers
NK, NV, HD, D = 16, 32, 128, 2048
N_EXP, I_EXP = 256, 512

FAMILY = {
    "qsa_q": "QSA", "qsa_k": "QSA", "qsa_v": "QSA", "qsa_o": "QSA", "qsa_qk_norm": "QSA", "qsa_indexer": "QSA",
    "gdn_qkv": "GDN", "gdn_z": "GDN", "gdn_out": "GDN", "gdn_ab": "GDN", "gdn_decay": "GDN", "gdn_conv": "GDN", "gdn_norm": "GDN",
    "moe_routed": "MoE", "moe_shared": "MoE", "moe_router": "MoE", "moe_shared_gate": "MoE",
    "hc_read_norm": "HC", "hc_mix": "HC", "hc_inject": "HC", "hc_final": "HC",
    "engram_table": "Engram", "engram_meta": "Engram", "engram_proj": "Engram", "engram_conv": "Engram", "engram_norm": "Engram",
    "embed": "Embedding/readout", "readout": "Embedding/readout",
    "mtp": "MTP", "vision": "Vision",
}
# computational projections targeted by Kimi's / Unsloth's rank-16 LoRA recommendation (§13, §20)
LORA_TARGETS = ("qsa_q", "qsa_k", "qsa_v", "qsa_o", "gdn_qkv", "gdn_z", "gdn_out")
NORMALIZATION = {"qsa_qk_norm", "gdn_norm", "hc_read_norm", "engram_norm"}

_RULES = [
    (r"self_attn\.q_proj\.weight$", "qsa_q"), (r"self_attn\.k_proj\.weight$", "qsa_k"),
    (r"self_attn\.v_proj\.weight$", "qsa_v"), (r"self_attn\.o_proj\.weight$", "qsa_o"),
    (r"self_attn\.(q_norm|k_norm)\.weight$", "qsa_qk_norm"), (r"self_attn\.indexer\.", "qsa_indexer"),
    (r"linear_attn\.in_proj_qkv\.weight$", "gdn_qkv"), (r"linear_attn\.in_proj_z\.weight$", "gdn_z"),
    (r"linear_attn\.out_proj\.weight$", "gdn_out"), (r"linear_attn\.in_proj_[ab]\.weight$", "gdn_ab"),
    (r"linear_attn\.(A_log|dt_bias)$", "gdn_decay"), (r"linear_attn\.conv1d\.weight$", "gdn_conv"),
    (r"linear_attn\.norm\.weight$", "gdn_norm"),
    (r"mlp\.experts\.(gate_up_proj|down_proj)$", "moe_routed"), (r"mlp\.shared_expert\.", "moe_shared"),
    (r"mlp\.gate\.weight$", "moe_router"), (r"mlp\.shared_expert_gate\.weight$", "moe_shared_gate"),
    (r"_hyper_connection\.hc_norm\.weight$", "hc_read_norm"),
    (r"_hyper_connection\.input_mix_weight_(down|up)\.weight$", "hc_mix"),
    (r"_hyper_connection\.block_inject_weight\.weight$", "hc_inject"),
    (r"language_model\.hyper_connection_mixer\.", "hc_final"),
    (r"ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$", "engram_table"),
    (r"ple\.ple_embedding\.(layer_multipliers|ngram_heads_offsets|ngram_heads_vocab_sizes)$", "engram_meta"),
    (r"ple\.(key_proj|value_proj)\.weight$", "engram_proj"), (r"ple\.conv1d\.weight$", "engram_conv"),
    (r"ple\.norm_(conv|key|query)\.weight$", "engram_norm"),
    (r"embed_tokens\.weight$", "embed"), (r"^lm_head\.weight$", "readout"),
]


def classify(name: str) -> dict:
    """{'component', 'family', 'layer', 'mtp', 'sub'} for one HF tensor name."""
    if name.startswith("model.visual."):
        return {"component": "vision", "family": "Vision", "layer": None, "mtp": False, "sub": name.split(".", 2)[2]}
    mtp = name.startswith("mtp.")
    m = re.search(r"layers\.(\d+)\.", name)
    layer = int(m.group(1)) if m else None
    comp = None
    for pat, c in _RULES:
        if re.search(pat, name):
            comp = c
            break
    if mtp:
        sub = comp or ("mtp_fc" if ".fc_" in name else ("mtp_hc_final" if "hyper_connection_mixer" in name else "mtp_norm"))
        return {"component": "mtp", "family": "MTP", "layer": layer, "mtp": True, "sub": sub}
    if comp is None:
        raise KeyError(f"unclassified tensor {name}")
    if comp == "hc_final":
        layer = None
    side = "attn" if "attn_hyper_connection" in name else ("mlp" if "mlp_hyper_connection" in name else None)
    sub = name.rsplit(".", 2)[-2] if name.endswith(".weight") else name.rsplit(".", 1)[-1]
    return {"component": comp, "family": FAMILY[comp], "layer": layer, "mtp": False, "sub": sub, "hc_side": side}


def hf_value_head(j: int) -> int:
    """GGUF value head j -> HF value head."""
    return 2 * (j % NK) + j // NK


def gguf_value_head(h: int) -> int:
    """HF value head h -> GGUF value head (inverse of hf_value_head)."""
    return (h % 2) * NK + h // 2


def gdn_prefix(L: int) -> str:
    return f"model.language_model.layers.{L}.linear_attn."


def gdn_head_slices(qkv, z, L=None):
    """Strict per-head tensors in Cartography IV GGUF order: [(q0,k0)..(q15,k15), (v0,z0)..(v31,z31)] with
    v_j/z_j taken from HF value head hf_value_head(j). Inputs are HF arrays (in_proj_qkv [8192,2048], in_proj_z [4096,2048])."""
    out = []
    for g in range(NK):
        out += [(f"q{g}", qkv[g * HD:(g + 1) * HD]), (f"k{g}", qkv[2048 + g * HD:2048 + (g + 1) * HD])]
    for j in range(NV):
        h = hf_value_head(j)
        out += [(f"v{j}", qkv[4096 + h * HD:4096 + (h + 1) * HD]), (f"z{j}", z[h * HD:(h + 1) * HD])]
    return out
