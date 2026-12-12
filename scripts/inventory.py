"""Priority 1 — machine-readable architectural inventory.

Reads (never executes):
  * both stock UD-Q4_K_M deployment shards (tensor headers + KV metadata)
  * the BF16 GGUF conversion (tensor headers)
  * the original HF safetensors headers (names, dtypes, shapes) and the three
    int64 Engram hash-constant tensors

Writes:
  inventory/tensor_inventory.json   one record per GGUF tensor (Q4 and BF16 side by side)
  inventory/gguf_metadata.json      all non-tokenizer KV metadata of the stock file
  inventory/components.json         component -> tensors, parameter totals, runtime status
  inventory/hf_checkpoint_summary.json
"""
from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402


def component_of(name: str) -> tuple[str, int | None]:
    m = re.match(r"blk\.(\d+)\.(.*)", name)
    if not m:
        return {
            "token_embd.weight": "input_embedding",
            "output.weight": "unembedding",
            "output_hc_norm.weight": "final_hc_reduction",
            "output_hc_down.weight": "final_hc_reduction",
            "output_hc_up.weight": "final_hc_reduction",
            "per_layer_token_embd.weight": "engram_table",
            "per_layer_token_embd.scale": "engram_table",
        }.get(name, "other_global"), None
    il, rest = int(m.group(1)), m.group(2)
    if il >= 40:
        return "mtp_block", il
    if rest.startswith("ple_"):
        return "engram_module", il
    if rest.startswith("hc_attn_"):
        return "hc_attn_read_write", il
    if rest.startswith("hc_ffn_"):
        return "hc_ffn_read_write", il
    if rest.startswith("indexer."):
        return "qsa_indexer", il
    if rest.startswith("ssm_") or rest.startswith("attn_qkv_gate") or rest.startswith("attn_qkv.") or rest.startswith("attn_gate."):
        return "gated_deltanet", il
    if rest.startswith("attn_"):
        return "gated_full_attention", il
    if "shexp" in rest:
        return "shared_expert", il
    if rest.startswith("ffn_gate_inp"):
        return "router", il
    if "_exps" in rest:
        return "routed_experts", il
    return "other_block", il


# Runtime status of each component in the stock configuration used by every
# Vivisection / MRI run (llama_model_default_params + llama_context_default_params,
# flash attention on, n_ctx 2048..9216).  Every statement cites the pinned source.
RUNTIME = {
    "input_embedding": dict(
        present=True, loaded=True, executed="every token",
        role="token_embd row lookup; repeated into 4 identical HC streams (hc_init)",
        source="src/models/qwen4exp.cpp:485-503"),
    "engram_table": dict(
        present=True, loaded="yes, TENSOR_READ_LAZY (rows read on demand; lazy auto mode applies to tensors > 4 GiB)",
        executed="every token: 16 rows gathered (8 bigram heads + 8 trigram heads), host-side hash",
        role="n-gram hash embedding table [128, 160003584]; one shared table, 16 per-head modular ranges",
        source="src/models/qwen4exp.cpp:199-224, 1287-1444; src/llama-model.cpp load_mode docs"),
    "engram_module": dict(
        present=True, loaded=True,
        executed="every token, only at block 1 (0-based; HF ple_layer_ids=[2] is 1-based), before block 1's token mixer",
        role="key/value projections, per-stream context gate sigmoid(sgn(s)*sqrt|s|), per-stream RMS norms, dilated (d=3,K=4) depthwise causal conv with SiLU; output added to all 4 streams",
        source="src/models/qwen4exp.cpp:514-516, 1446-1518; conversion/qwen4exp.py:135-141"),
    "hc_attn_read_write": dict(
        present=True, loaded=True, executed="every token, every layer (fused DSV4_HC_PRE/POST ops when the backend supports them)",
        role="read: per-stream RMSNorm*gamma, low-rank (8192->256->8192) sigmoid channel gate, mean over 4 streams; write: 4 scalars 2*sigmoid(W_inject xn/4) scaling one block output added to each stream",
        source="src/models/qwen4exp.cpp:358-458, 518-545; src/llama-context.cpp:309-311,711-713"),
    "hc_ffn_read_write": dict(
        present=True, loaded=True, executed="every token, every layer",
        role="same HC read/write around the MoE FFN", source="src/models/qwen4exp.cpp:547-559"),
    "final_hc_reduction": dict(
        present=True, loaded=True, executed="every output row",
        role="final HC mixer = output norm: mean_s(sigmoid(gate)_s * RMSNorm(x_s)*gamma_s); no inject, no separate output_norm",
        source="src/models/qwen4exp.cpp:576-587"),
    "gated_deltanet": dict(
        present=True, loaded=True, executed="30 linear-attention layers (all il with (il+1)%4 != 0)",
        role="qkv+z projection, K=4 causal conv (SiLU), L2-normed q/k, gate g=softplus(alpha+dt_bias)*ssm_a, beta=sigmoid, delta-rule state 32x128x128 per layer, RMSNorm*sigmoid(z) output gate",
        source="src/models/qwen4exp.cpp:1099-1229"),
    "gated_full_attention": dict(
        present=True, loaded=True, executed="10 layers il=3,7,...,39",
        role="16 query heads (head_dim 256, query packed with sigmoid gate), 2 KV heads, q/k RMSNorm, interleaved M-RoPE on 64 of 256 dims, attention over QSA-selected cells",
        source="src/models/qwen4exp.cpp:1022-1097"),
    "qsa_indexer": dict(
        present=True, loaded=True,
        executed="every token at the 10 full-attention layers; selection is the identity (all visible cells kept) while a token sees <= 512 complete 4-cell pools, i.e. sequence rank <= 2050",
        role="4 indexer heads x 128, raw keys cached, pooled (mean of 4) keys RMSNormed and RoPE'd at the pool's first member, ReLU lightning score, top 512 pools + incomplete tail",
        source="src/models/qwen4exp.cpp:823-960; src/llama-memory-hybrid-idx.cpp:690-733,750-900"),
    "router": dict(present=True, loaded=True, executed="every token, every layer",
                   role="softmax over 256 experts, top-8, normalized weights", source="src/models/qwen4exp.cpp:1243-1255"),
    "routed_experts": dict(present=True, loaded=True, executed="8 of 256 per token per layer",
                           role="SwiGLU experts, n_ff=512", source="src/models/qwen4exp.cpp:1243-1255"),
    "shared_expert": dict(present=True, loaded=True, executed="every token, every layer",
                          role="SwiGLU n_ff=512 scaled by sigmoid(w_shexp . x) (one scalar per token)",
                          source="src/models/qwen4exp.cpp:1257-1279"),
    "unembedding": dict(present=True, loaded=True, executed="every output row", role="LM head (untied)",
                        source="src/models/qwen4exp.cpp:194-197,585"),
    "mtp_block": dict(
        present=True, loaded="no: load_mtp defaults to false, so every blk.40 tensor gets TENSOR_SKIP",
        executed="never in stock inference (only a separate LLAMA_CONTEXT_TYPE_MTP draft context builds graph_mtp)",
        role="one QSA full-attention + MoE block fed by eh_proj([RMSNorm(e); RMSNorm_hc(h)_s]) for each stream, with its own HC head mixer; reads h_nextn = trunk residual before the final mixer",
        source="src/llama-model.cpp:3724 (load_mtp=false), 4293-4313 (nextn_flags); src/models/qwen4exp.cpp:322-334, 565-568, 590-683"),
}


def main():
    out_dir = C.INVENTORY
    out_dir.mkdir(parents=True, exist_ok=True)

    q4 = C.tensor_index("q4")
    bf = C.tensor_index("bf16")
    names = sorted(set(q4) | set(bf), key=lambda n: (component_of(n)[1] if component_of(n)[1] is not None else -1, n))

    records = []
    for n in names:
        comp, il = component_of(n)
        rec = {"name": n, "component": comp, "layer": il}
        for tag, idx in (("q4", q4), ("bf16", bf)):
            if n in idx:
                p, t = idx[n]
                rec[tag] = {
                    "file": Path(p).name,
                    "ggml_ne": [int(x) for x in t.shape],
                    "numpy_shape": list(C.numpy_shape(t)),
                    "type": t.tensor_type.name,
                    "n_params": int(t.n_elements),
                    "n_bytes": int(t.n_bytes),
                    "data_offset": int(t.data_offset),
                }
            else:
                rec[tag] = None
        records.append(rec)

    # ---------------- components ----------------
    comps = collections.OrderedDict()
    for r in records:
        c = comps.setdefault(r["component"], {"n_tensors": 0, "params": 0, "q4_bytes": 0, "bf16_bytes": 0,
                                              "q4_types": collections.Counter(), "layers": set()})
        c["n_tensors"] += 1
        src = r["q4"] or r["bf16"]
        c["params"] += src["n_params"]
        c["q4_bytes"] += r["q4"]["n_bytes"] if r["q4"] else 0
        c["bf16_bytes"] += r["bf16"]["n_bytes"] if r["bf16"] else 0
        if r["q4"]:
            c["q4_types"][r["q4"]["type"]] += r["q4"]["n_params"]
        if r["layer"] is not None:
            c["layers"].add(r["layer"])
    total_params = sum(c["params"] for c in comps.values())
    for k, c in comps.items():
        c["layers"] = sorted(c["layers"])
        c["q4_types_by_params"] = dict(c.pop("q4_types"))
        c["fraction_of_params"] = c["params"] / total_params
        c["runtime"] = RUNTIME.get(k, {})

    # ---------------- active parameter accounting per token ----------------
    md = C.fields("q4")
    n_embd = md["qwen4exp.embedding_length"]
    n_exp_used = md["qwen4exp.expert_used_count"]
    n_exp = md["qwen4exp.expert_count"]
    per_expert = comps["routed_experts"]["params"] / (40 * n_exp)
    active = {
        "routed_experts (8/256 per layer)": per_expert * n_exp_used * 40,
        "router": comps["router"]["params"],
        "shared_expert": comps["shared_expert"]["params"],
        "gated_deltanet": comps["gated_deltanet"]["params"],
        "gated_full_attention": comps["gated_full_attention"]["params"],
        "qsa_indexer": comps["qsa_indexer"]["params"],
        "hc_read_write": comps["hc_attn_read_write"]["params"] + comps["hc_ffn_read_write"]["params"],
        "final_hc_reduction": comps["final_hc_reduction"]["params"],
        "engram_module": comps["engram_module"]["params"],
        "engram_table_rows_gathered (16 x 128)": 16 * md["qwen4exp.embedding_length_per_layer_input"],
        "input_embedding_row": n_embd,
        "unembedding": comps["unembedding"]["params"],
    }
    active_total = sum(active.values())

    # ---------------- Engram constants cross-check vs HF int64 tensors ----------------
    pref = "model.language_model.layers.1.ple.ple_embedding."
    hf_const = {
        "layer_multipliers": C.hf_tensor(pref + "layer_multipliers").tolist(),
        "ngram_heads_offsets": C.hf_tensor(pref + "ngram_heads_offsets").tolist(),
        "ngram_heads_vocab_sizes": C.hf_tensor(pref + "ngram_heads_vocab_sizes").tolist(),
    }
    gg_const = {
        "layer_multipliers": [int(x) for x in md["qwen4exp.ple.layer_multipliers"]],
        "ngram_heads_offsets": [int(x) for x in md["qwen4exp.ple.head_offsets"]],
        "ngram_heads_vocab_sizes": [int(x) for x in md["qwen4exp.ple.head_vocab_sizes"]],
    }
    const_match = {k: hf_const[k] == gg_const[k] for k in hf_const}

    def is_prime(n):
        if n < 2:
            return False
        i = 2
        while i * i <= n:
            if n % i == 0:
                return False
            i += 1
        return True

    sizes = gg_const["ngram_heads_vocab_sizes"]
    offs = gg_const["ngram_heads_offsets"]
    engram_layout = {
        "vocab_sizes_all_prime": all(is_prime(s) for s in sizes),
        "offsets_are_cumulative": all(offs[i + 1] == offs[i] + sizes[i] for i in range(len(sizes) - 1)),
        "rows_used": offs[-1] + sizes[-1],
        "rows_stored": int(q4["per_layer_token_embd.weight"][1].shape[1]),
        "padding_rows_never_addressed": int(q4["per_layer_token_embd.weight"][1].shape[1]) - (offs[-1] + sizes[-1]),
        "multipliers_bits": [int(m).bit_length() for m in gg_const["layer_multipliers"]],
        "multipliers_odd": [int(m) % 2 == 1 for m in gg_const["layer_multipliers"]],
    }

    # ---------------- HF checkpoint summary ----------------
    wm = C.hf_weight_map()
    hf_groups = collections.Counter()
    hf_params = collections.Counter()
    hf_dtypes = collections.Counter()
    for name, fname in wm.items():
        _, h = C.hf_header(fname)
        meta = h[name]
        n = int(np.prod(meta["shape"])) if meta["shape"] else 1
        if name.startswith("model.visual") or ".visual." in name:
            g = "vision_tower"
        elif ".mtp." in name or name.startswith("mtp.") or "mtp" in name.split(".")[:3]:
            g = "mtp"
        elif "ngram_embedding" in name:
            g = "engram_table"
        elif ".ple." in name:
            g = "engram_module_and_constants"
        else:
            g = "text_trunk_other"
        hf_groups[g] += 1
        hf_params[g] += n
        hf_dtypes[(g, meta["dtype"])] += n
    hf_summary = {
        "n_tensors": len(wm),
        "groups": {g: {"n_tensors": hf_groups[g], "params": hf_params[g]} for g in hf_groups},
        "dtype_params": {f"{g}:{d}": v for (g, d), v in hf_dtypes.items()},
        "mtp_names_sample": sorted(n for n in wm if "mtp" in n)[:12],
    }

    # ---------------- special tokens relevant to the Engram reset ----------------
    r0 = C._reader(str(C.Q4_SHARDS[0]))
    toks = r0.fields["tokenizer.ggml.tokens"]
    def tok_str(i):
        return bytes(toks.parts[toks.data[i]]).decode("utf-8", "replace")
    special = {i: tok_str(i) for i in [248044, 248045, 248046, 248053, 248054, 248056, 248057, 248068, 248069]}

    # ---------------- per-layer deployment precision (UD mixed quantization) ----------------
    quant_by_layer = collections.defaultdict(dict)
    for r in records:
        if r["layer"] is not None and r["q4"]:
            short = r["name"].split(".", 2)[2]
            quant_by_layer[r["layer"]][short] = r["q4"]["type"]
    expert_bands = collections.defaultdict(list)
    for il, d in sorted(quant_by_layer.items()):
        key = f"gate/up {d.get('ffn_gate_exps.weight', d.get('ffn_gate_up_exps.weight'))}, down {d.get('ffn_down_exps.weight')}"
        expert_bands[key].append(il)

    C.write_json(out_dir / "tensor_inventory.json", {
        "n_tensors_q4": len(q4), "n_tensors_bf16": len(bf),
        "q4_files": [p.name for p in C.Q4_SHARDS], "bf16_file": C.BF16_GGUF.name,
        "tensors": records}, __file__)
    C.write_json(out_dir / "gguf_metadata.json", {"stock_q4_metadata": md}, __file__)
    C.write_json(out_dir / "components.json", {
        "total_params": total_params,
        "components": comps,
        "active_params_per_token": {"by_component": active, "total": active_total,
                                     "total_excluding_unembedding": active_total - active["unembedding"]},
        "engram_hash_constants": {"gguf": gg_const, "hf_int64": hf_const, "match": const_match, "layout": engram_layout},
        "deployment_precision": {"routed_expert_bands": dict(expert_bands),
                                 "by_layer": {str(k): v for k, v in sorted(quant_by_layer.items())}},
        "special_tokens": special,
        "engram_reset_token": {"id": int(md["qwen4exp.ple.eos_token_id"]), "piece": special[248044],
                               "tokenizer_eos_id": int(md["tokenizer.ggml.eos_token_id"]),
                               "tokenizer_eos_piece": special[248046]},
    }, __file__)
    C.write_json(out_dir / "hf_checkpoint_summary.json", hf_summary, __file__)

    print("tensors q4/bf16:", len(q4), len(bf))
    print(f"total params {total_params/1e9:.3f} B; active/token {active_total/1e9:.3f} B")
    for k, c in comps.items():
        print(f"  {k:24s} n={c['n_tensors']:4d} params={c['params']/1e9:8.4f}B ({100*c['fraction_of_params']:5.2f}%) q4={c['q4_bytes']/1e9:7.3f}GB types={c['q4_types_by_params']}")
    print("const match:", const_match, engram_layout)
    print("special:", special)
    print("hf groups:", hf_summary["groups"])


if __name__ == "__main__":
    main()
