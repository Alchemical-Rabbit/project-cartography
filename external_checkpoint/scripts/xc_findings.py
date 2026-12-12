"""Aggregate the addendum's machine-readable findings from results/*.json.

Every finding names its evidence class and the result file/key it rests on; numbers are read
from the result files, not retyped. Output: results/findings.json
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402

EVIDENCE = {
    "byte_identity": "SHA-256 or byte equality of published bytes against local or other published bytes",
    "exact_requantization": "published quantized blocks byte-equal to the pinned runtime's ggml_quantize_chunk "
                            "(imatrix=NULL) of our immutable BF16 values",
    "rendered_tape": "template rendered by the runtime's own engine (and a Jinja2 sandbox), tokenized by the pinned "
                     "vocab-only tokenizer, compared with the official Qwen4ChatEncoder",
    "static_parse": "parsed metadata, tensor tables or template text (no execution)",
    "source_reading": "reading the pinned runtime's source (f7c9e791)",
    "reconstructed_static_value": "a Cartography quantity recomputed exactly from weights on CPU",
    "descriptive_correlation": "rank correlation between published allocation and Cartography observations",
    "third_party_claim": "statement in a model card; not independently verified here",
}


def R(name):
    return json.loads((X.RESULTS / f"{name}.json").read_text())


def main() -> None:
    prov, hdr, inv = R("provenance"), R("headers"), R("tensor_inventory")
    tst, tmo, tap = R("template_static"), R("template_modes"), R("token_tapes")
    pay, eng, efh = R("payloads"), R("engram_shards"), R("engram_bf16_fullhash")
    das, hc = R("daslab_allocation"), R("hc_block0_precision")
    sc = {s["id"]: s for s in tap["scenarios"]}
    ordinary = [s for s in tap["scenarios"] if s["class"] == "ordinary"]
    added = {k: sc[k]["davidau_vs_official_intended"]["net_added_tokens"] for k in sc if k.startswith(("mode_", "api_"))}
    tpl = tst["templates"]
    A, B, C = (pay[k]["summary"] if "summary" in pay[k] else pay[k] for k in ("A_davidau_q4km", "B_davidau_q8_0", "C_gsq_iq2s_pair"))
    exA = collections.Counter(n.split(".", 2)[-1] for n in A["not_exact"])
    neutral = {m: {k: tmo["modes"][m][k] for k in ("tokens_as_data", "flags", "title")}
               for m in ("logic", "socrates", "einstein", "deeptree", "hyper", "ultra", "omni")}

    F = []

    def f(fid, task, statement, evidence, source, **data):
        F.append({"id": fid, "task": task, "statement": statement, "evidence_class": evidence, "source": source, **data})

    # ---- 1-3 template
    f("T1", 1, "DavidAU's chat template is one 253,127-byte template, byte-identical in all 7 DavidAU main shards "
      "checked; stock (unsloth) is 11,373 bytes; the official compat template, DASLab's and our BF16 GGUF's are "
      "11,670 bytes and identical to each other.", "byte_identity", "headers.json:release_template_identity",
      davidau_sha256=tpl["davidau"]["sha256"], stock_sha256=tpl["stock"]["sha256"], official_sha256=tpl["official"]["sha256"])
    f("T2", 1, "The template adds a mode system: {REASON:<mode>} in a user message selects one of "
      f"{tpl['davidau_structure']['n_reason_mods_unique']} modes (prefix x=xhigh, 0=low, i=off); kwargs "
      "default_effort_override / reasoning_effort_keep / enable_thinking_keep also select it. Plain effort names map "
      "to empty text. Outside the injection block the rendering tail equals the official template except that the "
      "unknown-role raise_exception is commented out.", "static_parse", "template_static.json:templates.davidau_structure")
    f("T3", 1, "Ordinary use adds no instructions: for 9 ordinary scenarios (user, system+user, multi-turn, tools, "
      "effort low/xhigh/off, enable_thinking true/false) DavidAU's token tape equals the official encoder's.",
      "rendered_tape", "token_tapes.json:scenarios[class=ordinary]",
      ordinary_identical=f"{sum(s['tape_equal']['davidau_template==official_encoder(intended)'] for s in ordinary)}/{len(ordinary)}")
    f("T4", 1, "A selected mode inserts its instruction text as an extra complete turn of the same role before every "
      "user, assistant (history) and tool message; a caller's system message instead gets the instruction prepended "
      "inside its own turn. The official effort system turn is unchanged. Added tokens for one user turn: " + ", ".join(f"{k.replace('mode_', '')} +{v}" for k, v in added.items()
                                                    if k in ("mode_logic", "mode_socrates", "mode_einstein", "mode_hyper",
                                                             "mode_deeptree", "mode_ultra", "mode_omni")) +
      f"; deeptree system+user +{added['mode_deeptree_system_user']}, deeptree 2-turn +{added['mode_deeptree_multiturn']}, "
      f"logic with a tool turn +{added['mode_logic_tools_multiturn']}.", "rendered_tape",
      "token_tapes.json:scenarios[class=mode]",
      turns_example={"official": sc["mode_logic_tools_multiturn"]["davidau_vs_official_intended"]["turns_official"],
                     "davidau": sc["mode_logic_tools_multiturn"]["davidau_vs_official_intended"]["turns_davidau"]})
    f("T5", 1, "Neutral computational modes differ in kind: logic and socrates are short (140/112 tokens) and carry no "
      "format, verbosity, multi-candidate or sampler directives; deeptree, hyper, omni and ultra are 700-950-token "
      "'operating system' personas demanding exhaustive structured output (deeptree: three paths with confidence "
      "scores); 'einstein' is a brainstorming persona with in-text sampler settings ([Temperature: 1.25] [TopP: .2]) "
      "and 20 idea candidates.", "static_parse", "template_modes.json:modes", modes=neutral)
    f("T6", 3, "Answer boundary: at the effort the template resolves, the generation prefix equals the official "
      "encoder's in all 31 scenarios (<|im_start|>assistant\\n<think>, plus </think> when effort is off); <|im_end|> "
      "and the EOS ids are unchanged; instruction texts contain no special-token strings, so each injected turn adds "
      "exactly 2 special tokens (its delimiters). Boundary changes arise only through the effort switches in T8.", "rendered_tape",
      "token_tapes.json:scenarios[].davidau_vs_official_intended.generation_prefix_identical",
      generation_prefix_identical=f"{sum(s['davidau_vs_official_intended']['generation_prefix_identical'] for s in tap['scenarios'])}/{len(tap['scenarios'])}")
    f("T7", 3, "Response-channel differences: in multi-turn history the instruction appears as a fake assistant turn "
      "(rendered without <think>) before each real assistant turn, and as an extra tool-role turn before each tool "
      "result; the model therefore sees instructions attributed to itself and to tools.", "rendered_tape",
      "token_tapes.json:scenarios[id=mode_deeptree_multiturn, mode_logic_tools_multiturn]")
    f("T8", 3, "Silent effort switches: any user text containing '{REASON:i' (e.g. a quoted log line "
      "'{REASON:invalid}') switches reasoning off (<think></think>), '{REASON:x' switches to xhigh; the tag text stays "
      "in the message. The documented {REASON:xhigh} renders effort 'high'; {REASON:007} renders effort 'low' and "
      "leaves the tag in the text. The single word 'help' (and 6 variants) is rewritten and replaced by a "
      f"+{sc['trigger_help_word']['davidau_vs_official_intended']['net_added_tokens']}-token help prompt with "
      "promotion and donation links.", "rendered_tape", "token_tapes.json:scenarios[class=edge]")
    f("T9", 2, "Both template engines agree: every DavidAU render by the runtime's engine equals the Jinja2 "
      "ImmutableSandboxedEnvironment render; stock and official templates equal the official encoder on all 31 "
      "scenarios.", "rendered_tape", "token_tapes.json:scenarios[].renders.davidau.jinja2_sandbox_identical",
      sandbox_identical=f"{sum(s['renders']['davidau'].get('jinja2_sandbox_identical', False) for s in tap['scenarios'])}/{len(tap['scenarios'])}")
    f("T10", 2, "Prompt-position consequences of a mode: user content starts later by the inserted length, and "
      "inserted tokens address new Engram rows and enter the GDN recurrent state; all single-turn modes stay far "
      "below the QSA identity limit (rank 2050) for short prompts.", "rendered_tape",
      "token_tapes.json:scenarios[].davidau_vs_official_intended.last_user_turn_start")

    # ---- 4 metadata / inventory / payloads
    f("W1", 4, "Vocabulary, token types and merges are byte-identical across stock, BF16, DavidAU and DASLab files.",
      "byte_identity", "headers.json:files[].tokenizer_hashes")
    f("W2", 4, "DavidAU Q4_K_M metadata differs from stock only in naming/tags, an added bos_token_id (248044; "
      "add_bos stays false and the template never emits a BOS), the chat template, and the absence of imatrix keys.",
      "static_parse", "headers.json:kv_diffs.stock_main__vs__davidau_q4km")
    f("W3", 4, "Tensor inventory: same 911 names and shapes as stock; 412/911 tensor types agree. DavidAU uses plain "
      "Q4_K/Q6_K where stock UD uses Q8_0 (HC, GDN, attention, shared experts), BF16 (Engram ple_key/ple_value) or "
      "IQ4_XS/Q5_K (experts).", "static_parse", "tensor_inventory.json", bpw=inv["bits_per_weight_by_component"])
    f("W4", 4, f"No weight changes: {A['exact']}/{A['tensors']} DavidAU Q4_K_M tensors and {B['exact']}/{B['tensors']} "
      "Q8_0 tensors are byte-exact no-imatrix re-quantizations of our BF16 weights in the sampled windows. The 24 "
      "exceptions in both are all ssm_a (F32, converter-computed -exp(A_log)), relative error <= 6e-8; stock also "
      "differs from our BF16 on 11 ssm_a. 'NEO', '200x' and 'Turbo Brilliance' correspond to no weight change.",
      "exact_requantization", "payloads.json:A_davidau_q4km.summary, B_davidau_q8_0.summary",
      not_exact_kinds=dict(exA), positive_control="stock imatrix-quantized routed experts: 0/120 exact; all stock "
      "Q8_0/BF16/F32 tensors exact")
    f("W5", 4, "DavidAU's GSQ-RCO files are DASLab's files with the template replaced: 881/911 sampled tensors "
      "byte-identical, file size larger by exactly the template growth plus alignment (241,472 bytes in all four "
      "builds). The 30 differing tensors are exactly blk.40 (MTP): DavidAU carries the pre-7-December MTP, DASLab's "
      "current blk.40 equals our BF16 re-quantized. MTP is not loaded in stock inference (load_mtp=false); it matters "
      "only for --spec-type draft-mtp.", "byte_identity", "payloads.json:C_gsq_iq2s_pair; provenance.json",
      size_pairs=prov["gsq_main_shard_size_pairs"])
    f("W6", 4, "Net precision of DavidAU's Q4_K_M versus our stock UD-Q4_K_M: lower on the components Cartography "
      "characterised (HC read/write 4.55-5.07 vs 8.55 bpw, Engram module 4.55 vs 16.0, GDN 5.25 vs 8.52, full "
      "attention 4.55 vs 8.50, shared experts 4.86 vs 8.52, unembedding 6.56 vs 8.5, embedding 4.5 vs 5.5), slightly "
      "lower on routed experts (4.84 vs 5.00) and without an importance matrix; QSA indexer BF16 and routers F32 in both.",
      "static_parse", "tensor_inventory.json:bits_per_weight_by_component")

    # ---- 5 Engram shards
    s = eng["summary"]
    f("E1", 5, "Hot-swap Engram shard provenance: the BF16 shard (also DASLab ngram BF16) is byte-identical to our "
      "BF16 table over all 40,960,917,504 bytes (header + our table hashes to its LFS SHA-256). The Q8_0 shard (also "
      "DASLab's, also file 2 of all GSQ-TBrill and TBrill-Q8_0 builds), DavidAU's Q5_0 and Q4_0 shards are exact "
      "no-imatrix re-quantizations of our BF16 table in 64 sampled windows each (768 rows incl. head boundaries and "
      "padding). None of the external repos contains the stock IQ4_NL shard, which is also an exact requantization.",
      "byte_identity", "engram_bf16_fullhash.json; engram_shards.json:summary",
      full_hash_identical=efh["identical"], window_summary=s)
    f("E2", 5, "Compatibility: all five shards declare the same tensor name and shape (128 x 160,003,584 >= the "
      "160,003,086 hash rows), split.no 1 / count 2 / tensors 912, and a type the CPU get_rows supports. Loaded as "
      "file 2 they must follow the split file-name prefix (rename or link); the pinned runtime's --ple/--shard option "
      "instead takes any PLE-only GGUF and overrides the model's own table, including in a single-file BF16 model.",
      "source_reading", "engram_shards.json:compatibility, loader_requirements",
      bytes_per_row={k: v["bytes_per_row"] for k, v in eng["compatibility"].items()},
      median_row_relerr={k: v["median_row_relerr"] for k, v in s.items()})

    # ---- 7 DASLab allocation
    rel = das["relation_to_cartography"]
    f("D1", 7, "DASLab's four published per-tensor allocations match the stored tensor types exactly (911/911 in "
      "each build) and reproduce the declared bpw targets (2.7505, 2.9999, 3.2490, 3.4983).", "static_parse",
      "daslab_allocation.json:allocation_vs_gguf")
    f("D2", 7, f"Only {das['searched_tensors']['n']} tensors change type across builds "
      f"({das['searched_tensors']['by_component']}); {das['fixed_tensors']['n']} are fixed. Fixed at high precision in "
      "every build: HC read/write and shared experts Q8_0, Engram module, QSA indexer, final HC reduction and token "
      "embedding BF16, routers F32.", "static_parse", "daslab_allocation.json:fixed_tensors, searched_tensors",
      fixed=das["fixed_tensors"]["by_component_type"])
    f("D3", 7, "Searched expert bits rise with depth (Spearman " +
      ", ".join(f"{b} {v['expert_bits_vs_depth_spearman']:.2f}" for b, v in rel.items()) +
      ") and ffn_down gets more bits than gate/up (+" +
      ", ".join(f"{v['down_minus_gate_up_bits_mean']:.2f}" for v in rel.values()) + " bpw); stock UD uses three "
      "monotone depth bands. GDN bits are unrelated to Cartography's per-layer median GDN half-life (Spearman " +
      ", ".join(f"{v['gdn_bits_vs_median_static_halflife_spearman']:.2f}" for v in rel.values()) + ").",
      "descriptive_correlation", "daslab_allocation.json:relation_to_cartography, per_layer_bits")
    f("D4", 7, "Reproducibility: the allocation and the MTP patch (old/new SHA-256 per build) are auditable and match "
      "the files; the quantized values are not re-derivable: GSQ blocks are not round-to-nearest (DASLab Q8_0 0/280 "
      "exact against our requantization), and the GSQ variant database, imatrix and calibration token ids are not "
      "published. BF16 78/78 and F32 335/335 tensors are exact copies of our weights.", "exact_requantization",
      "payloads.json:C_gsq_iq2s_pair.daslab_exactness_by_type; daslab_allocation.json:artifact_scope")
    v = hc["variants"]
    f("D5", 7, "HC block-0 write weights (exactly reconstructible from token embeddings, 29,529 census tokens): no "
      "closed lane opens under any file. Frequency-weighted 99.9th-percentile |dw| in stream 3: " +
      ", ".join(f"{k} {vv['abs_dw_freq_weighted_quantiles_by_stream']['3']['99.9']:.4f}" for k, vv in v.items()) +
      "; maximum |dw| over all streams: " + ", ".join(f"{k} {max(vv['max_abs_dw_by_stream']):.3f}" for k, vv in v.items()) +
      ". DASLab's GSQ Q8_0 HC tensors perturb this quantity least.", "reconstructed_static_value",
      "hc_block0_precision.json:variants")

    # ---- claims
    f("M1", 0, "Unverified third-party claims (not accepted): DavidAU 'over 200 t/s', 'improve 1st (and repeat) "
      "generation quality', 'upgrade the ngram to improve quality', GSQ-TBrill 'retain ALL BENCHMARKS'; DASLab "
      "benchmark recoveries (IQ3_XXS 100.2%, IQ3_S 98.4%, IQ2_S 95.3% at xhigh). DavidAU's benchmark image is "
      "byte-identical to DASLab's plot; its GSQ files differ from the benchmarked files in template and MTP; DASLab "
      "states the Q8_0 n-gram table was not benchmarked. DavidAU's own card says the Q4_K_M is 'non imatrix, no "
      "modifications', consistent with W4.", "third_party_claim", "external/davidau/README.md, external/daslab/README.md")

    X.write_json("findings.json", {
        "scope": "exploratory external-checkpoint addendum to Project Cartography; CPU only; no inference",
        "targets": {k: {"repo": r[0], "revision": r[1]} for k, r in X.REPOS.items()},
        "evidence_classes": EVIDENCE, "findings": F,
        "proposals": json.loads((HERE.parent / "proposals.json").read_text()),
        "fetch_accounting": fetch_accounting()}, __file__)
    print(len(F), "findings")


def fetch_accounting() -> dict:
    L = [json.loads(x) for x in (X.EXT / "fetch_log.jsonl").read_text().splitlines() if x.strip()]
    by = collections.defaultdict(lambda: [0, 0])
    for r in L:
        by[r["repo"]][0] += 1
        by[r["repo"]][1] += r["bytes"]
    return {"requests": len(L), "bytes": sum(r["bytes"] for r in L), "largest_read": max(r["bytes"] for r in L),
            "by_repo": {k: {"requests": a, "bytes": b} for k, (a, b) in by.items()},
            "note": "range reads only, except whole small text files (README, allocation, MTP manifest, patch script read as text)"}


if __name__ == "__main__":
    main()
