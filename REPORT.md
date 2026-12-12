# Qwen4 Architectural Cartography — Report

**Scope.** CPU-only static analysis of the stock Qwen4-35B-A3B checkpoint (UD-Q4_K_M, sha256 `d37d1909…`/`419b9385…`, re-verified against Vivisection's `runs/checkpoint.json`), its BF16 GGUF, the pinned native llama.cpp (`f7c9e791`), and existing native observations: Phase III/IV NPZ captures, 829 Phase IV–VI state snapshots, and the Phase VII-O acquisition corpus. No model was loaded for inference. No GPU was used. Nothing in project-vivisection, project-mri, the audit, or the checkpoints was modified. No intervention was performed. Every result file records the script hash, the llama.cpp commit and `gpu_used: false` / `model_inference_used: false`.

Some results here are reconstructions: CPU F64 recomputations of a deterministic sub-computation from exact captured inputs. They are labelled as such and validated against native outputs where a native output exists.

## Summary of findings

1. **The Engram is executed on every token, but its context gate is almost closed.** The 64-bit n-gram hash ported here reproduces native state exactly: cosine ≥ 0.9999985 over 72 positions in 8 snapshots, while three wrong-address controls fall to a median cosine of 0.22. The native per-stream context gates were recovered from 6,445 archived positions. Medians are 0.0003, 0.011, 0.015 and 0.018 for streams 0–3, and no gate exceeds 0.16.
2. **The Engram's main write path is not the gated term.** An RMSNorm before the dilated conv cancels the gate, except through ε. As a result the conv branch carries a nearly ungated, static n-gram value at positions t, t−3, t−6 and t−9. Its output is 1.5–2.2× the gated term in streams 1–3 and 63× in stream 0. Both terms are comparable in RMS to a token embedding (0.012), so the Engram is not a negligible perturbation at block 1.
3. **The four streams are not redundant copies.** Every block writes the same vector to all streams, with a per-stream, per-token weight 2·σ(inject). The reconstructed write weights are close to binary lane routing. Block 24 attention writes almost only to stream 2 (median weight 1.29 vs ≤ 0.03 elsewhere). Block 35 writes to streams 0 and 2 only. Block 8's attention write is nearly suppressed in all streams (≤ 0.04).
4. **The stream that dominates magnitude and variance mid-depth contributes least to the output.** Stream 1 holds 80–85% of the across-frame variance at layers 23–34, but only 8% of the final top-vs-runner-up logit margin. Streams 0 and 3 carry 43% and 34%. The CPU reconstruction of the final mixer reproduces all 775 native top tokens, with a median margin error of 0.38%.
5. **The GDN heads span five orders of magnitude of timescale inside every layer.** Static half-lives (α = 0) run from 0.04 tokens (1st percentile) to 16k tokens (99th). Only 6% of the log-variance lies between layers. Realised input-dependent gates preserve the head ranking (Spearman 0.85–0.99 at four blocks; 0.85–0.96 against native sentinel records). However, realised half-lives are 2.3–3.3× longer than static ones in blocks 20–32.
6. **Seven heads have input-independent decay.** Their alpha rows are effectively zero: layer 0 heads 5/16/20/24, layer 1 head 3, layer 10 heads 17/22. They are also among the 25 heads with static retention < 0.01, so they are structurally memoryless.
7. **Some checkpoint components are not active in stock inference.** The MTP block (0.86B) is in the checkpoint but never loaded (`load_mtp=false` → `TENSOR_SKIP`). The vision tower is absent from the GGUF. The QSA indexer runs, but its selection is mathematically the identity for sequence rank ≤ 2050. Every Phase VII-O frame (n_ctx 2048) therefore saw dense-equivalent attention.
8. **The native state contains three channels a state-swap must handle separately.**
   - The attention KV cache plus the indexer cache: 25,600 B per token, carrying the Engram's predecessor token ids.
   - The GDN recurrent state plus conv: 65.9 MB, fixed.
   - The Engram conv history: 294,912 B, the last 9 positions.

   A Qwen4 split-prefill therefore needs a factorial over these three channels, not the paper's two-way KV/recurrent split.

---

## 1. Architectural inventory (Priority 1)

`scripts/inventory.py` classifies all 912 GGUF tensors. The output is in `inventory/tensor_inventory.json` (per tensor: Q4 and BF16 type, shape, offset), `inventory/components.json` and `inventory/gguf_metadata.json`. The checkpoint holds 56.38 B parameters. The "35B" name refers to the trunk without the Engram table and MTP: the HF text trunk counts 35,016,578,176 parameters.

| component | tensors | params (B) | % | Q4 types | loaded | executed in stock inference |
|---|---|---|---|---|---|---|
| routed experts | 120 | 32.212 | 57.1 | IQ4_XS / Q4_K / Q5_K / Q6_K (depth bands) | yes | 8 of 256 per token per layer |
| **Engram table** `per_layer_token_embd` | 1 | 20.481 | 36.3 | IQ4_NL | lazy (rows read on demand) | 16 rows per token (8 bigram + 8 trigram heads), host-side hash |
| Gated DeltaNet | 210 | 1.012 | 1.8 | Q8_0, F32 | yes | 30 layers (il with (il+1)%4 ≠ 0) |
| **MTP block** `blk.40` | 30 | 0.859 | 1.5 | Q5_K, BF16, F32 | **no** (`TENSOR_SKIP`) | **never** (only a separate MTP draft context builds `graph_mtp`) |
| input embedding / unembedding | 1 + 1 | 0.509 + 0.509 | 0.9 + 0.9 | Q5_K / Q8_0 | yes | every token / every output row |
| gated full attention | 60 | 0.273 | 0.5 | Q8_0, F32 | yes | 10 layers (3, 7, …, 39) |
| HC read/write (attn + ffn) | 240 | 0.339 | 0.6 | Q8_0, F32 | yes | 80 modules, every token (fused HC_PRE/POST ops) |
| shared expert + router | 200 | 0.147 | 0.3 | Q8_0, F32 | yes | every token, every layer |
| Engram module (key/value/norms/conv) | 6 | 0.021 | 0.04 | BF16, F16, F32 | yes | block 1 only (0-based; HF `ple_layer_ids=[2]` is 1-based) |
| QSA indexer | 40 | 0.013 | 0.02 | BF16, F32 | yes | 10 attention layers; selection = identity while rank ≤ 2050 |
| final HC reduction | 3 | 0.004 | 0.01 | Q8_0, F32 | yes | every output row; it *is* the output norm |

Active parameters per token are ≈ 3.32 B, or 2.81 B without the unembedding (`components.json:active_params_per_token`).

**Present vs active in the experimental configuration.**
- The **HF vision tower** (446.6 M) is not in the GGUF.
- **MTP** is present in the GGUF but skipped at load. Its HC head reads `h_nextn`, the four-stream residual before the final mixer (`qwen4exp.cpp:565-568`).
- The **QSA indexer** executes, but with `indexer_top_k = 2048` and 512 pools × 4 it keeps every visible cell while a query sees ≤ 512 complete pools (`llama-memory-hybrid-idx.cpp:690-733`). Phase VII-O (n_ctx 2048) never entered the sparse regime. P3's fork at position 592 is dense, but its long continuations are not.
- The **Engram table** is read lazily (tensors > 4 GiB use `TENSOR_READ_LAZY`).
- **Fused HC ops** replace only the sigmoid-and-mean step. `hc_norm`, `hc_gate`, `hc_inject`, `hc_mixed` and `hc_combine` stay named callback tensors (`qwen4exp.cpp:377-455`), so they can be captured without a rebuild.
- The **Engram reset token** is `<|endoftext|>` (248044), while the chat EOS is `<|im_end|>` (248046). Token 248044 occurs in **none** of the 795,247 archived cells (829 snapshots) or the Phase VII-O prompts, so in the existing corpus the n-gram window never resets mid-stream.

**Native hybrid state** (`scripts/native_state.py`; `results/state_anatomy.json`). The parser accounts for every byte of `llama_state_get_data` blobs. Invariants hold across all 829 archived snapshots: contiguous positions from 0, one sequence, one recurrent cell at the last position, indexer cells identical to attention cells, M-RoPE `ext = (pos, pos)`.

| state component | size | depends on |
|---|---|---|
| attention K + V (10 layers, F16) | 20,480 B per token | cells (pos, `ext.tok`) |
| QSA indexer K (raw 128 + pooled 128, F16) | 5,120 B per token | tied cell-for-cell to the attention cells |
| GDN recurrent state S (30 × 32 × 128 × 128, F32) | 62,914,560 B | fixed |
| GDN conv state (30 × 8192 × 3, F32) | 2,949,120 B | fixed |
| Engram conv history (8192 × 9, F32, layer 1) | 294,912 B | fixed; the last 9 positions |

## 2. Static Engram analysis (Priority 2)

### 2.1 Addressing algorithm (exact)
Ported in `scripts/engram.py` from `llm_graph_input_qwen4exp_ple::set_input` (`qwen4exp.cpp:1315-1386`). For the token at position p:

- ctx = [t_p, t_{p−1}, t_{p−2}]. A predecessor that is missing, or equal to `<|endoftext|>`, cuts the window: it and every older entry read as 248044. Predecessors are read from the attention KV cells' `ext.tok`, so **Engram addressing depends on the KV cache**.
- For n = 2, 3: `mixed_n = XOR_{j<n} (uint64(ctx[j]) · m_j)` with wrapping multiplication and m = (23703573157769, 20109073645365, 8052911324071).
- Head h of order n: `row = mixed_n mod P_h + offset_h`. There are 16 distinct primes P_h ≈ 10⁷ with cumulative offsets. Heads 0–7 are bigrams and heads 8–15 trigrams. Used rows: 160,003,086. The 498 padding rows are never addressed and keep init-scale values (RMS 0.013).
- **All 8 heads of one order are residues of the same 64-bit value.** The product of the 8 primes exceeds 2⁶⁴, so two n-grams share all 8 rows exactly when their 64-bit mixes are equal.
- The constants match the HF int64 tensors exactly (`components.json:engram_hash_constants`).

**Native verification** (`scripts/engram_verify_native.py`; `results/engram_native_verification.json`). The Engram conv history in a snapshot stores the conv input of the last 9 positions: x_s = RMSNorm(g_s·v)·γ_conv,s with v = W_value·e(ctx). After dividing by γ_conv, all four streams are exactly parallel to v recomputed from the snapshot's own token ids with the ported hash and stock rows. The minimum cosine is 0.9999985 over 72 positions, and the median 1 − cos is 4·10⁻¹⁵. Controls with swapped predecessors, reversed multipliers or a one-token shift give a median cosine of 0.22. Solving the ε-model for g_s reproduces the whole vector (median relative error 9·10⁻⁸).

### 2.2 Tokenization and addressed rows
`scripts/engram_static.py` uses the native tokenizer (vocab-only load) on 11 probe texts:
- ordinary language;
- a repeated phrase;
- inline and LaTeX mathematics;
- `x x x` padding;
- `HHTHH HHTHH`;
- character runs;
- the exact P3 chat prompt;
- Phase VII-O collection-edit instructions;
- thought/answer delimiters;
- an `<|endoftext|>` cut.

It also uses the native `prompt_ids` of a Phase VII-O prompt, which the tokenizer reproduces exactly. All rows, BF16 norms, IQ4_NL errors and contexts are listed in `results/engram_static.json:probes`.

- **Repeated symbols get identical static inputs.** From the third `x` on, every position of `Filing marks: x x x …` addresses the same 16 rows: context (␣x, ␣x, ␣x). In the Phase VII-O prompt, 138 of 309 positions repeat an earlier position's static Engram input. The Engram's static path cannot count or locate inside such runs. Any difference must come from the context gate, the dilated conv mixing, or later layers.
- The `<|endoftext|>` cut behaves as designed: the 4 positions after it reproduce the start-of-stream rows exactly. Every stream's first two positions use the EOS-padded contexts.
- Delimiters (`<think>`, `</think>`, `<|im_end|>`, `assistant`) get ordinary trained rows, with no special norm.

### 2.3 Collisions
- **Capacity.** About 6,166 possible bigrams and 1.5·10⁹ possible trigrams map to each row of a ≈10⁷-row head, so collisions are unavoidable in principle. The table can only separate n-grams through the multi-head signature.
- **Archive.** The archived text has 1.05 M tokens, giving 20,444 distinct bigrams and 47,787 distinct trigram contexts.
  - Per-head collision counts match uniform hashing: for example, head 0 has 23 colliding pairs vs 20.9 expected, and head 8 has 104 vs 114.
  - **No pair of distinct n-grams shares ≥ 2 heads.** No two have identical 64-bit mixes.
  - So within this corpus every n-gram has a unique 8-row signature per order.

### 2.4 Norms, quantization and geometry (descriptive only)
- **No unused-looking rows.** Uniformly random used rows have median RMS 0.245 (5–95%: 0.216–0.278). None look like padding (init-like): the padding RMS is 0.013. Rows addressed by real text have the same median but a heavier tail: 99th percentile 0.387 vs 0.296, and 0.435 in the bigram heads.
- **Value magnitude.** The value v = W_value·e has median RMS 0.233 for archive contexts vs 0.227 for random addresses. The upper tail is much heavier for archive contexts (95th percentile 0.393 vs 0.238).
- **Head contributions.** Bigram heads carry 63% of the value energy (median); their per-head value norms are 2.8 vs 2.1 for trigram heads.
- **IQ4_NL error.** Row relative error is 7.6% (median). Value relative error is 7.2%, and the value cosine Q4 vs BF16 is 0.997.
- **Geometry in residual space:**
  - Contexts sharing the bigram rows have value cosine 0.83 raw / 0.73 after removing the mean value.
  - Contexts with the same current token but **no** shared rows have cosine 0.16 / 0.04, close to random pairs (0.12 / 0.02).
  - So the value is not organised around the current token alone.
  - cos(v, embedding of the current token) has median 0.035, vs 0.004 for a random token.
  - A common component exists: the mean value has 47% of the typical value's RMS.
- **Static keys across streams.** Streams 0 and 2 have nearly parallel keys (cos 0.85). Others are weakly related (0.05–0.28).

None of these similarities is given a semantic interpretation.

### 2.5 Static lookup vs context-dependent contribution
The **static** part is a function of three token ids:
- the 16 rows;
- e and v = W_value·e;
- the per-stream normalized keys;
- the conv-input *direction* RMSNorm(v)·γ_conv.

The **context-dependent** part:
1. The gate g_s = σ(sgn(s)·√|s|), with s = ⟨key_s, RMSNorm(h_s)·γ_q⟩/√2048 read from the block-1 residual.
2. The ε-term of the RMSNorm before the conv, which turns a tiny gate into a smaller conv input.
3. The dilated conv mixing positions t, t−3, t−6 and t−9.

`scripts/engram_gates_population.py` recovers g_s exactly from every archived snapshot (6,445 unique positions; `results/engram_gates_population.json`; figure `figures/engram_gates.png`):

| | stream 0 | stream 1 | stream 2 | stream 3 |
|---|---|---|---|---|
| gate median (5–95%) | 0.0003 (0.00016–0.00055) | 0.011 (0.006–0.025) | 0.015 (0.008–0.020) | 0.018 (0.010–0.045) |
| conv-input fraction r = rms(x/γ) | 0.08 | 0.96 | 0.97 | 0.98 |
| RMS gated term g·v | 0.00008 | 0.0035 | 0.0042 | 0.0054 |
| RMS conv output (last position) | 0.0050 | 0.0053 | 0.0091 | 0.0121 |

- The gate implies s ≈ −20 to −66, so the static keys and the residual queries are strongly anti-aligned on typical text. Gate correlations: log-gates of streams 0–2 correlate (r = 0.52–0.80), while stream 3 is only weakly related to the others (r = −0.17 to 0.31).
- In streams 1–3 the gate scales only the small direct term. The conv branch, whose input is almost exactly the unit-normalized static value, dominates the Engram write.
- Stream 0's conv input is suppressed by the ε-floor (r = 0.08).
- Descriptively, stream 3's gate is highest on LaTeX/markup fragments (`\`, `begin`, `atrix`, `pm`, `mod`) and lowest on `\n\n`.
- **Caveat:** the conv output uses the native t, t−3 and t−6 taps and an estimated t−9 tap (flagged in the JSON).

**Scale.** The residual at block 1 starts as four copies of the token embedding (median RMS 0.012). At layer 7, stream RMS is still only 0.009–0.05. An Engram write of 0.005–0.017 RMS per stream is therefore comparable to the whole stream at the point where it enters.

### 2.6 Proposed deterministic necessity experiment (not run)
**E1 — Engram necessity, single-tensor, all positions.** Use the existing Vivisection callback mechanism (the one that scaled `ffn_moe_out`).
- **Arms.**
  - Zero `ple_gated_value-1` at every position. Since the conv input is RMSNorm(0)·γ = 0 and SiLU(0) = 0, this removes **both** branches and also zeroes the conv history.
  - Branch-specific arms: (a) zero `ple_conv_out-1` only; (b) zero the gated direct term only (subtract it after the add, or patch the add).
  - A dose arm scaling the whole Engram write by {0, 0.5, 1, 1.5}.
- **Matched controls.**
  - (i) Host-side address permutation: a derangement of contexts within the prompt, which keeps the value distribution but breaks n-gram identity.
  - (ii) Random-row addresses, which give a narrow value distribution (§2.4).
  - (iii) The stock arm with the callback installed but inactive must be bitwise identical to stock logits. The Vivisection logits-SHA check covers this.
- **Do not use row substitution as an ablation.** The key and conv paths are scale-invariant in e, so pointing rows at the padding block (RMS 0.013) does not remove the Engram. It only changes its direction.
- **Tasks**, all short and deterministic:
  - teacher-forced NLL on fixed texts, split by token class (multi-token words and fixed phrases vs digits vs novel strings);
  - greedy 8-token answers on Phase VII-O count prompts;
  - KV retrieval;
  - copying of novel token sequences, where n-gram memory cannot help — a negative control.
- **Metrics.** NLL delta by class, answer accuracy, answer-token KL, first divergence. One prefill per prompt per arm, a few hundred prompts: minutes of GPU or CPU time.

## 3. Four-stream functional organisation (Priority 3)

**Structural fact (source).** `res_hc` starts as four identical copies of the embedding. Each of the 80 block outputs b_k is added to every stream with weight w_{s,k} = 2·σ(inject_{s,k}), where inject = W_inject·RMSNorm(x)·γ/4 (`qwen4exp.cpp:430-456`). Hence

x_s = e + Engram_s + Σ_k w_{s,k}·b_k.

Stream differences come only from the per-token write weights, plus the stream-specific Engram terms at block 1. The read (`hc_mix`) RMS-normalizes each stream, so a stream's magnitude only sets how strongly later writes rotate it.

**Data.** Phase III/IV: 775 unique frames (95 groups), `l_last-{7, 19, 31, 39}`. Phase VII-O: 12,178 discovery + 12,370 validation frames, `l_last-{23, 34}`. Discovery and validation agree to two decimals throughout. Kimi's per-stream count readouts (PHASE7O_REVIEW §5.3) are not repeated. No cardinality model is fitted here.

### 3.1 Magnitude, variance, redundancy, rank
`scripts/streams_structure.py`; `results/streams_structure.json`; figure `figures/stream_depth.png`.

| depth | median RMS s0 / s1 / s2 / s3 | variance share s0 / s1 / s2 / s3 | common-mode energy | PR concat (90% PCs) |
|---|---|---|---|---|
| 7 | 0.037 / 0.011 / 0.009 / 0.051 | 0.27 / 0.03 / 0.03 / 0.67 | 0.24 | 20.7 (120) |
| 19 | 0.105 / 0.289 / 0.085 / 0.247 | 0.07 / 0.62 / 0.07 / 0.24 | 0.28 | 71.4 (240) |
| 23 (VII-O) | 0.152 / 0.822 / 0.274 / 0.196 | 0.03 / 0.85 / 0.09 / 0.02 | 0.37 | 39.3 (332) |
| 31 | 0.455 / 2.351 / 0.908 / 0.247 | 0.03 / 0.80 / 0.16 / 0.01 | 0.33 | 49.9 (232) |
| 34 (VII-O) | 0.745 / 3.034 / 0.928 / 0.291 | 0.07 / 0.81 / 0.11 / 0.01 | 0.33 | 26.3 (221) |
| 39 | 1.255 / 3.782 / 3.381 / 1.497 | 0.04 / 0.22 / 0.21 / 0.53 | 0.44 | 4.4 (133) |

- Common-mode energy (the mean over streams) is only 24–44%. Raw per-frame cosine between streams is between −0.2 and 0.6, and stream 3 is near-orthogonal or negative to the others at 7–31.
- At depth 7, streams 1 and 2 are *smaller* than a token embedding. So early writes partly cancel the embedding in those streams.
- **Stream 3 at layer 39 is nearly one-dimensional across frames:** participation ratio 1.4, and PC1 holds 83% of its variance. PC1 tracks stream 3's own norm (r = 0.998) along an almost fixed direction (cos 0.94 with its mean). The final mixer RMS-normalizes each stream, so this dominant variation is invisible to the readout.
- **Cross-stream linear predictability** (one stream from another, PCA-64 ridge, held out by group) ranges from R² 0.02–0.72 in Phase III to 0.48–0.78 in the more homogeneous Phase VII-O templates. Streams are partly redundant, never interchangeable.

### 3.2 Learned read and write pathways
`scripts/hc_pathways.py`; `results/hc_pathways.json`; figure `figures/hc_read_write.png`.

`l_last-L` is the exact input of block L+1, so the attention read and write of blocks 8, 20, 24, 32 and 35 are reconstructed in F64 from captured residuals. The final mixer is reconstructed from `l_last-39`.

**Validation.** The reconstructed final mixer followed by `output.weight` reproduces the native top token on **775/775** Phase III frames. The median relative error of the top-vs-runner-up margin is 0.38% (Q8_0 F32 CPU vs native CUDA).

| block | read share s0 / s1 / s2 / s3 | write weight w s0 / s1 / s2 / s3 (median) |
|---|---|---|
| 8 attn | 0.30 / 0.30 / 0.30 / 0.09 | 0.03 / 0.04 / 0.00 / 0.00 |
| 20 attn | 0.03 / 0.29 / 0.61 / 0.07 | 0.00 / 0.01 / 0.36 / 0.00 |
| 24 attn (VII-O) | 0.09 / 0.32 / 0.51 / 0.06 | 0.00 / 0.03 / 1.29 / 0.00 |
| 32 attn | 0.41 / 0.20 / 0.14 / 0.24 | 1.44 / 1.66 / 0.70 / 0.08 |
| 35 attn (VII-O) | 0.20 / 0.30 / 0.09 / 0.39 | 0.98 / 0.00 / 1.78 / 0.00 |
| final head | 0.38 / 0.09 / 0.19 / 0.34 | — |

- **Writes are lane-selective and nearly binary.** The 5–95% ranges of the closed lanes stay below 0.05. The open lanes are modulated by token: for example, block 35 stream 0 spans 0.44–1.47. Block 24 reads mostly streams 2 and 1 and writes back only to stream 2. Block 8's attention output is barely written at all.
- **Static correlates.** In block 0's attention inject matrix, the stream-3 row has norm 0.18 vs 3.4–4.1 for the others. Stream 3's block-0 weight is therefore pinned near 1, a plain residual add.
  - **Erratum (Cartography II, `engram_census/REPORT.md` §17):** the inference above is wrong. Reconstructed exactly from token embeddings, the block-0 write weight is a median 0.059 for stream 3 and < 0.001 for streams 0–2 at 99.7% of token events. A small row norm does not imply w ≈ 1.
- **The final readout depends mostly on streams 0 and 3.** Exact decomposition of the native top-vs-runner-up margin gives shares of 0.43 / 0.08 / 0.15 / 0.34 (s0–s3). Read alone, stream 0 gives the native top-1 in 95% of frames, stream 3 in 90%, stream 1 in 77% and stream 2 in 67%. Stream 1, the high-variance mid-depth lane, is the weakest at the output.

### 3.3 Operation and query boundaries (Phase VII-O, descriptive)
- Consecutive-frame changes are about 100% of the stream norm at every stage, because frames sit at different tokens. So raw deltas mostly reflect token identity.
- Two stage-dependent quantities are more informative:
  1. Block 35's write weights vary by stage only in the open lanes. Stream 0 ranges from 0.32 (before_collection) to 1.42 (continuation_start, query_end), while lanes 1 and 3 stay ≈ 0 at every stage.
  2. Block 24's mean GDN retention dips at `query_start` (0.93 discovery / 0.92 validation), `collection_complete` and `operation_text_end` (0.92–0.96), against 0.96–0.99 at most other stages (§4).
- Both are frame-level descriptions, confounded with token identity, not fitted readouts.

### 3.4 Minimal additional acquisition for a decisive comparison
The existing corpus has residuals at only 6 depths. The read map is therefore known for 5 of 80 HC modules, and Engram gates only through the 9-position history. A **capture-only, stock, no-intervention** pass over existing prompts would fill this in.

- **Prompts.** The 48 Phase VII-O discovery sources plus 24 Phase III prompts.
- **Callbacks** at the existing event positions, using names already in the graph (fused HC ops keep them):
  1. `hc_inject-L` for all 80 modules: 4 floats each, 1.25 KB per token. This gives the complete write-routing map.
  2. `l_last-L` for all 40 layers, plus the first `hc_combine-L` per layer (the post-attention residual): 2.6 MB per token. This makes every attention and FFN read reconstructible, including gates, by the validated method.
  3. `ple_gate-1`, `ple_gated_value-1` and `ple_conv_out-1`: 4 + 2 × 8192 floats. This replaces the recovered gates with direct ones and gives the exact conv-branch write.
- Item 1 alone (1.25 KB per token) settles the lane-routing question. Items 1 + 3 settle the Engram write budget.

## 4. Static recurrent timescales (Priority 4)

`scripts/recurrent_timescales.py`; `results/recurrent_timescales.json`; figure `figures/recurrent_timescales.png`.

The native gate is g = softplus(α + dt_bias)·ssm_a, with retention a = exp(g) and update b = σ(β), where [β | α] = W_ba·x reads the HC-mixed block input. ssm_a and dt_bias are F32 in both GGUFs; they differ by ≤ 6·10⁻⁸. The static tendency is g₀ = softplus(dt_bias)·ssm_a, with half-life h₀ = ln 2 / −g₀ tokens.

- **Range.** Static half-lives across all 960 heads: 1st percentile 0.04, median 20.8, 95th 3,745 and 99th 15,973 tokens. 301 heads exceed 100 tokens; 102 are below 1 token.
- **Within-layer spread.** Only 6% of the variance of log₁₀ h₀ lies between layers; every layer mixes fast and slow heads. Depth trend: Spearman 0.25. The largest layer medians are at layers 36 (339 tokens) and 30 (239). Layer 0 head 4 has h₀ ≈ 3.6 M tokens, effectively no decay.
- **Memoryless heads.** 25 heads have static retention < 0.01. Seven of them have **effectively zero alpha rows** (norm ~10⁻⁵ vs a median of 0.7–1.4): layer 0 heads 5/16/20/24, layer 1 head 3, layer 10 heads 17/22. Their decay is input-independent and ≈ 0, so the head rewrites its whole state every token. Q8_0 flushes these rows to exact zero (f16 scale underflow); BF16 keeps ~10⁻⁵.
- **Realised vs static.** Realised gates come from reconstructed block inputs: blocks 8, 20 and 32 from Phase III, block 24 from Phase VII-O.

| block | Spearman(h₀, realised median half-life) | realised / static (median over heads) | within-head IQR of log₁₀ half-life |
|---|---|---|---|
| 8 | 0.99 | 1.09 | 0.56 |
| 20 | 0.85 | 3.27 | 0.64 |
| 24 (disc. / val.) | 0.99 / 0.98 | 2.30 / 2.89 | 0.62 / 0.68 |
| 32 | 0.89 | 2.57 | 0.64 |

- **Native comparison** (sentinel records: native g and b at layers 14 and 30, 48 layer-frames from four bases, used per head only). Spearman with static h₀ is 0.955 at layer 14 and 0.846 at layer 30. Native retention is *below* static in 91% of layer-14 heads, but *above* static in 75% of layer-30 heads. So the input-dependent shift has a different sign by layer.
- **State magnitude.** Per-head ‖S‖_F in the p-series snapshots (18 trajectories × 9 depths) is flat from p256 to p2048. The delta rule keeps the state bounded, and it is not an accumulator that grows with context. Per-head norm at p2048 correlates with h₀ (Spearman 0.61).

**Interpretation, kept separate from the evidence.** The static parameters fix a stable ordering of heads from memoryless to effectively permanent. The input changes realised half-lives by about a factor of 4 between quartiles, but rarely reorders heads. Static half-lives describe each head's *propensity*. Whether a head actually retains information across a given span depends on α(x) at that span. That is visible in the dips at query and operation boundaries, which static analysis cannot predict.

## 5. Split-prefill and state-swap in native Qwen4 (Priority 5)

**Paper.** Afendulev et al., EMNLP 2026 Findings 2061 (code: kirillTerra/split-prefill).
- *Split-prefill* (FULL / KV-ONLY / REC-ONLY): KV-ONLY zeroes the recurrent S and conv; REC-ONLY drops the KV cache and starts the query at position 0.
- *State-swap*: K(c_A) + R(c_B), with the query position equal to the KV-source length.
- A verification Δ = ‖logits(q|R(c)) − logits(q|0)‖∞ guards against the HF "carry hazard".
- Qwen3.5-4B results: retrieval lives in KV (REC 0.00), language/persona partly in recurrence (REC 0.70 / 0.49); state-swap properties are ≥ 0.99 separable.

**What changes in Qwen4.**
1. **Three channels, not two.**
   - (K) attention KV + QSA indexer cache + cell `ext.tok`;
   - (R) GDN S + GDN conv;
   - (E) the Engram conv history: 9 positions of local n-gram state, which sits in the *recurrent* row.

   The paper's REC-ONLY would silently keep E; its KV-ONLY would silently drop it. Run the 2³ factorial, or at least report E explicitly.
2. **Engram predecessors are read from the KV cells.** Dropping K makes the first two query tokens use EOS-padded n-grams. Swapping K changes their n-gram rows to c_A's last tokens, so K-swaps also swap two Engram addresses. Separate this with an "Engram-address-preserving" control: re-insert the original last two tokens' cells with zeroed K/V. Only the ext.tok predecessor is used, but a zeroed K row is still attended to, so the cleaner route is a host-side override of the predecessor ids in `set_input`.
3. **Positions.** Qwen4 uses M-RoPE, so the batch allocator only requires query start > `seq_pos_max`. The hybrid memory reports the **min** of the attention and recurrent maxima (`llama-batch.cpp:439-487`, the `n_pos_per_embd > 1` branch; qwen4exp is `LLAMA_ROPE_TYPE_IMROPE`; `llama-memory-hybrid.cpp:180-183`).
   - REC-ONLY with no attention cells (max −1) can start at 0, as in the paper, or at len(c). RoPE is relative and there are no prior cells, so both give identical attention.
   - For K(A)+R(B), start at len(c_A), as in the paper. Splice the recurrent cell's `pos` to len(c_A) − 1 so all components agree.
4. **Indexer.** The indexer cache is tied cell-for-cell to the KV cache, with pooled keys per complete 4-cell pool. Always move it with K. With contexts ≤ 2050 tokens, selection is the identity, so indexer state cannot matter there. Longer contexts test it.
5. **Practical route: blob splicing.** `native_state.py` already parses and byte-accounts every section. A writer that emits:
   - the K section (+ indexer) from blob A;
   - the R section (S + conv) from blob B;
   - E from A, B or zero;

   restored through `llama_state_set_data`, requires no graph change.
   - **Verification.** (i) FULL via restore must equal FULL via direct prefill bitwise (logits SHA, as Vivisection already does). (ii) The paper's Δ must be non-zero for every condition that restores R. (iii) Use one fixed n_batch/ubatch: Phase VII-O used 128, and the Engram history is prepended so chunked prefill matches single-shot.
6. **Tasks.**
   - The paper's KV retrieval (15–30 pairs) and list indexing.
   - Plus Phase VII-O counting prompts, a natural Qwen4 question: is the running count carried in K, R or E?
   - Greedy, empty `<think></think>`, 8 tokens.

**Short deterministic necessity experiments** (prioritised in `HYPOTHESES.md`):
- E1, Engram ablation (§2.6).
- E2, the 2³ split-prefill factorial on counting and retrieval.
- E3, K/R state-swap on counting.
- E4, timescale-class resets: zero S only for the long-half-life heads, vs a matched number of short heads, at an operation boundary.
- E5, lane write-mask ablation: set w_s = 0 for one stream at one block, using the reconstructed routing map to pick an open lane vs a closed lane as control.

**Higher-precision replication path.**
1. Use **BF16 GGUF on CPU** with the same pinned llama.cpp (models/float, 112.8 GB; it fits in RAM). Active compute is about 3.3 B parameters per token, so short prompts are feasible in minutes and deterministic.
2. Gate every Q4 finding with a **Q4-vs-BF16 agreement panel**: top-1 agreement, answer-token KL and margin correlation on the same prompts. Static quantities already show the size of quantization effects:
   - Engram value cosine is 0.997;
   - HC and GDN projections are Q8_0;
   - expert bands IQ4_XS–Q6_K are the main quantized compute.
3. Use **HF BF16** (`/data/qwen4-reference/stock`) as a third implementation, *only* for state semantics. Re-check the carry hazard there with the paper's Δ test.

## 6. Limitations
- **Data scope.** Residual-derived results come from the archived prompts: Phase III/IV mathematics and Phase VII-O counting templates. Frames within one source are dependent. All results are descriptive population statistics, not causal claims.
- **Sentinel records.** The 48 sentinel layer-frames, from four bases, were used per head only. No population model was fitted to them.
- **Reconstructions.** They use Q4 weights in F64 on CPU and are not bitwise native. The final-mixer reconstruction is validated exactly at the token level. The GDN α/β and Engram conv-output reconstructions are not separately validated: no native capture of those tensors exists at the reconstructed blocks.
- **Recovered Engram gates.** They come from snapshots taken under the Phase IV–VI runtime, mostly CUDA. They describe what the gates were, not what they would be under other prompts.
- **Geometry.** Engram geometry and stream similarities carry no semantic interpretation.

## Reproduction
See `README.md`. All scripts are CPU-only and deterministic (fixed seeds), and they run in minutes. `results/*.json` carry provenance blocks.
