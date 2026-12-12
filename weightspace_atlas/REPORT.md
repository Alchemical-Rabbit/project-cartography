# Cartography III — Learned weight-space atlas (Theta): report

Branch `weightspace-atlas` of project-cartography, directory `weightspace_atlas/`. The work ran CPU only.

- **Protocol.** `PROTOCOL.md`, frozen with sha256 `f5355d992f9c52db848b5b04f771fefc496a42e32eca3d3febde86c224a5bc94` (§10 empty at freezing; deviations were appended after the runs).
- **Addendum A1.** `PROTOCOL_ADDENDUM_1B_GDN.md`, sha256 `6bd8b16e31a3ad7d95a1511b3cef6187d9a059a86f77721c8c273f82368ad375`. It is a post-hoc Theta-1B replication of P3 that the user explicitly authorized after the 200M results.
- **Provenance.** Every number below comes from a file in `results/`, which records the protocol hash, script hash, git head and resources.

## 0. Summary

Theta is a 128-d-per-token weight-space VAE. It was not trained on Qwen4, and its metadata store contains no Qwen4 string. On Qwen4-35B-A3B it is a **reproducible and controllable instrument, but not a symmetry-aware one**:
- Its latents are bit-identical across processes, thread counts, batch sizes and orderings.
- The weights dominate the metadata.
- It moves 0.5–0.7 × the between-expert distance under exact function-preserving permutations of expert hidden units.

Against conventional weight statistics and a matched random projection, it does the following:

| Question | Result | Status |
|---|---|---|
| Expert depth (P1) | Theta R² 0.51 vs conventional 0.75. No increment (p = 0.39). A random projection does add (+0.03, p = 0.01). | Completed, **negative** |
| GDN half-life without A/dt (P3), strict: q, k, v, z only | conv + Theta R² 0.27 vs conventional 0.20 on held-out layers. Increment +0.069 (p = 0.002), about 5× the random-projection increment. | Completed, **positive** |
| GDN half-life (P3), primary: + beta/alpha rows | conv + Theta R² 0.60 vs conventional 0.32. Increment +0.28 (p = 0.002). | Completed, positive; the alpha row carries most of the signal |
| HC routing sensitivity (P4) | Theta beats relative error by ΔR² +0.26 [0.12, 0.46], but **ties angular error** (−0.01 [−0.11, 0.08]). It cannot see orientation relative to the read subspace. | Completed, **no advantage over the best simple measure** |
| Recruitment correspondence (P2) | Not testable: 95 independent groups, and the median expert is selected in 3 of them (rule: ≥ 5). | **Unavailable evidence**; acquisition spec written |
| Engram rows (Stage F) | Theta distances do not track the rows' raw or projected-value geometry (overall Spearman 0.14 / 0.03, while raw rows track projected values at 0.91). | Completed (contract-only), **unsuitable** |
| Theta-1B on GDN heads (Addendum A1) | Replicates (strict increment +0.037, p = 0.002) but is **not better**: strict conv + Theta R² 0.24 vs 0.27 at 200M, paired Δ −0.032 [−0.053, −0.009]. Symmetry and metadata robustness are unchanged. | Completed |
| GDN follow-up (Addendum A2) | The increment sits in the value-side projections (v alone +0.059, z +0.047; q/k ≤ 0.006). Theta's signal is stable under Q8_0 and Q4_K: within-precision increment +0.063 / +0.071, latents move ≤ 0.14 × D_between. The frozen stock-q4 transfer check failed, because of a conventional exact-zero feature (post-hoc diagnostic). | Completed |
| Theta-1B encoder on the RTX 4090 (user-authorized benchmark) | **27.8× faster** encodes than 16 CPU threads on a contended host (0.069 vs 1.92 s/window, 1,764 windows); P3 R² from GPU latents equal to CPU to 4 decimals. | Completed (timing and agreement only) |

The one positive result is that Theta's encoding of a recurrent head's q/k/v/z projections carries timescale information that conventional statistics and random projections miss. It is a modest effect in absolute terms (strict R² 0.27, Spearman 0.57). Every other application tested here either fails or is matched by a cheaper conventional measure.

### Evidence status

| Class | Items |
|---|---|
| **Completed measurements** | Stage A contract and cost; B1–B6; conventional baselines (§9) inside every test; P1 plus the exploratory expert atlas (128 experts); recruitment profiles and the §7 rule; P3 plus secondary and exploratory GDN analyses (960 heads); P4 plus bootstrap intervals (108 units); Engram contract-only qualification (32 rows); manifests; MRI export; Addendum A1 (Theta-1B on 960 GDN heads, and GDN symmetry and metadata at 200M and 1B); a Theta-1B GPU encode benchmark with CPU/GPU agreement (user-authorized); Addendum A2 (GDN role ablation, quantization stability) |
| **Proposed, not executed** | Stage G cross-checkpoint study; §18 latent perturbation study; §19 AR-Prime; routing acquisition (enables P2); the 7 × 64-row Engram population atlas (`stage_f_engram.py --full`); Theta-3B |
| **Unavailable evidence** | Stage G on other checkpoints, GDN or otherwise (no tensors local; downloads excluded); P2 recruitment correspondence (too few independent routing groups); expert-level recruitment at the 6 non-P2 roster layers (MRI temporal: 6 groups); runtime HC routing behaviour (only exact static arithmetic was measured); any Qwen4 activation-level validation (forbidden here) |

## 1. Instrument and provenance

- **Theta code.** `weightspacelabs/theta` @ `c9470aa` (MIT). The core was vendored unmodified (`vendor/theta_core/`, see `vendor/VENDORED.md`) and read before it was executed. The HF `trust_remote_code` wrappers were not used.
- **Weights.** The 200M weights are pinned at HF revision `1ca50ef0…`. The 1B weights are pinned at `93e53379…`, model sha256 `2ca23496…`, fetched only under Addendum A1. 3B was never fetched. The metadata (LAPE) store is byte-identical across sizes, with 1,589,944 strings.
- **Inference.** CPU fp32 (the upstream default), posterior mean `fc_mean`, and no sampling. Torch 2.15.0+cpu, Python 3.13.12, `CUDA_VISIBLE_DEVICES=''`, `WSA_THREADS` = 16.
- **Subject.** Qwen4 tensors were read through the §7 read-only adapter (`scripts/gguf_adapter.py`). It memory-maps the GGUF and returns bounded in-memory copies of exact logical slices: one expert role, one GDN head, the HC inject rows, or Engram rows. Each slice carries its byte provenance.
  - The adapter was verified against the HF BF16 safetensors (`results/adapter_verification.json`): expert, shared-expert, GDN head, beta/alpha split and HC slices are exact.
  - Hashes of every subject byte range read are in `manifest/subject_bytes.v1.json`.
  - No Qwen4 forward pass was run, no dense F32 copy was made, and no checkpoint was written.

## 2. Stage A — representation contract (verified empirically)

`results/stage_a_contract.json`. Every claim below was read from the vendored source and then tested on synthetic tensors and one real expert.

| Property | Finding |
|---|---|
| Token | 256 consecutive values of one row, where a row is the `shape[0]` slice. Rows wider than 2 values are split into ceil(width/256) tokens, and the last token is zero-padded. Tensors ≤ 2 wide are flattened and packed. Our baseline tokenizer reproduces Theta's tokens exactly for 1-D, 2-D packed, 2-D wide, 4-D, 512×2048 and 2048×512 shapes. |
| Window | 2048 tokens (524,288 scalars), cut in state-dict order. Windows span tensor boundaries: tensor *a*'s latents change by 0.21 (relative) when a co-windowed tensor *b* changes. Windows are encoded independently: window 0 is bit-identical when only window 1 changes. |
| Position | A sinusoid of (row, column-chunk) within the tensor. The tensor-index column is ignored (bit-identical). Shifting rows by 100 changes latents by 0.40 (relative); shifting column chunks by 3 changes them by 0.23. |
| Padding | No attention mask. A half-padded row is identical to explicit zero columns. The same 512 real tokens in a padded window vs a filled window differ by 0.47 (relative). |
| Normalization | None. Doubling the weights changes latents by 0.36; adding +0.01 changes them by 0.20. Reconstruction R² is scale-equivariant (0.539 at 1× and 0.542 at 2×). |
| Metadata (LAPE) | Mandatory: dropout 0 and no learned null. Zero vs generic metadata changes token latents by 0.17. A wrong-role string changes them by 0.12. No Qwen4 string is in the 1.59M-entry store (PROTOCOL §1). |
| Latent | 128 per token, posterior mean (`fc_mean`), deterministic: bit-identical across batch sizes 1 and 8. |
| Cost (16 threads) | Encode 0.41 s/window at batch 1 and 0.56 s at batch 8. Decode 0.69 s/window. Projected encode: Theta-1B 2.3 s/window, Theta-3B 7.4 s/window. Peak RSS 4.0 GiB. |

## 3. Stage B — qualification controls

| Check | Result | Frozen decision |
|---|---|---|
| B1 reproducibility | Max \|Δlatent\| = **0.0** for in-process repeat, new process, batch 1 vs 6, reversed state-dict order, and 16 vs 8 threads. | **Pass** |
| B2 metadata | η²(weights) **0.75** vs η²(metadata) **0.23**. Generic→layer-indexed displacement **0.15–0.24 × D_between**. | **Pass** |
| B3 window | Neighbour-context displacement of matched tokens: **0.12 × D_between** (median; max 0.21). | **Pass** |
| B4 symmetry | Exact Qwen expert intermediate-unit permutation: **0.53–0.74 × D_between** (joint). | **Narrow** |
| B5 quantization | Stock Q4: **0.13 × D_between** (median). Requant Q8_0: 0.04. Requant Q4_K: 0.18. | Reported |
| B6 random controls | Real vs Gaussian, entry-shuffled or spectrum-preserving control: LOO accuracy 0.94, the **same as conventional statistics**. | Reported |

**B1 reconstruction** (8 experts × 3 roles, BF16, generic metadata):

| Codec | R² |
|---|---|
| Theta | 0.53–0.57 |
| PCA-128 fitted to the same tensor | 0.61–0.72 |
| Random 128-d subspace (2:1, data-independent) | 0.50 |

Theta's 2:1 code is barely better than a random linear projection on Qwen4 expert tensors. Their tokens are close to isotropic at this granularity.

**B2 detail** (`stage_b2_metadata.json`). 12 experts (layers 7/19/28/39 × 3 indices) were encoded under 6 metadata conditions.
- Layer-indexed and layer-permuted strings move pooled embeddings by the same amount (0.15–0.24 × D_between). Leave-one-expert-out nearest-centroid layer classification is unchanged by named metadata (Theta 0.50 under generic, layer-indexed and layer-permuted; chance 0.25). Named layers therefore do not leak into these embeddings.
- A role-swapped string moves a gate by 0.05, while the expert's own up projection is 0.21 away. The weights, not the string, determine role position.
- Foreign same-shape strings (audio-encoder feed-forward) move embeddings by 0.89–1.28 × D_between. Zero vectors move them by 0.48–0.68 × D_between. Metadata is therefore a strong factor when it is out of family, and the generic in-family rule is the stable choice.
- On this 12-unit subset, the matched random projection classified layer better than Theta (0.83 vs 0.50; conventional 0.58).

**B4 detail** (`stage_b4_symmetry.json`). All transformations are exactly function-preserving; the maximum relative output difference is ≤ 2e-15 in float64.

| Transformation | Theta displacement / D_between |
|---|---|
| Trained synthetic SwiGLU, hidden-unit permutation | 0.72 |
| 3-layer MLP, compensating permutations of both hidden layers | 0.94 |
| 4-expert MoE, expert + router-row permutation | 0.49–0.51 |
| Qwen4 expert intermediate-unit permutation: gate/up | 0.33–0.45 |
| Qwen4 expert intermediate-unit permutation: down | 0.82–1.05 (down's columns are permuted *within* tokens) |
| HF fused `gate_up_proj` layout, expert order changed | 0.71–0.73 (row position encodes expert slot) |

For comparison, conventional statistics are exactly invariant to these permutations. The pooled random projection moves 0.31–0.53 × D_between, and only through down's column permutation. Theta learned no usable invariance to these symmetries. The blog's claim that symmetries are learned implicitly does not hold here at a level that matters for between-expert comparisons.

**B5 detail** (layers 28 and 34 × 16 experts × 3 roles). The stock Q4 types are Q4_K/Q4_K/Q5_K at layer 28 and Q5_K/Q5_K/Q6_K at layer 34.
- Theta's quantization displacement is about 4× larger than the conventional-statistic displacement, relative to each space's D_between (stock Q4: 0.13 vs 0.034).
- It tracks the relative weight error (Spearman 0.87 for stock Q4, mixed types; 0.60 within requant Q4_K; 0.30 within Q8_0). The matched random projection tracks it at 0.84 for mixed types but ≈ 0 within a single type.
- Displacement directions are mutually orthogonal (mean pairwise cosine ≈ 0): quantization adds unstructured noise in latent space, not a shared "quantized" direction.

**B6 detail.** Row shuffling and column shuffling relabel units within one tensor. They leave conventional statistics exactly unchanged, yet move Theta by 0.44 and 0.80 × D_between. Theta cannot tell real experts from these shuffles (accuracy 0.56 and 0.50), consistent with B4.

## 4. Conventional baselines (§9)

`scripts/features.py`. Every test uses the same baselines, computed in float64 from the identical arrays given to Theta:
- **Conventional statistics.** About 40 per tensor: Frobenius/RMS/max, singular-value spectrum (effective rank, top-k share, spectral norm), row and column norm distributions, kurtosis, near-zero fraction. Scale features are log-transformed.
- **Matched random projection.** A fixed 128 × 256 Gaussian projection (seed 7) applied to the same 256-value tokens and pooled the same way. It is the "any 2:1 linear code" control.
- **Raw token mean.** The mean of the raw tokens (experts only).
- **Metadata-only and layer-depth-only blocks.**

The method is ridge regression on train-fold-only standardization and PCA (≤ 16 components per block), with alpha chosen by inner grouped CV, and grouped outer CV. Increments are tested with 500 refits in which the added block is permuted. Bootstrap intervals resample the independent unit.

## 5. Stage C — expert atlas and P1

128 routed experts (8 layers × 16 indices, `bf16`, generic metadata) plus 8 shared experts. Embedding: the pooled gate, up and down role embeddings concatenated (384-d). Files: `results/stage_c_expert_atlas.json`, `expert_embeddings.json`, `expert_atlas_units.json`.

**P1, predict layer rank** (held-out expert indices; 95% CI bootstrapped over expert index):

| Feature set | R² [95% CI] | Spearman |
|---|---|---|
| metadata only (`generic`, constant) | 0.00 | — |
| conventional | **0.752** [0.68, 0.81] | 0.875 |
| Theta | 0.507 [0.42, 0.59] | 0.757 |
| conv + Theta | 0.739 [0.68, 0.79] | 0.886 |
| random projection | 0.609 [0.55, 0.68] | 0.805 |
| raw token mean | 0.634 [0.53, 0.71] | 0.856 |
| conv + random projection | 0.781 [0.73, 0.83] | 0.898 |

- Increment of Theta over conventional: ΔR² −0.013, null 95th percentile +0.005, **p = 0.39**.
- Increment of the matched random projection over conventional: ΔR² +0.029, p = 0.010.
- **The frozen Baseline stop triggered** (P1 shows no increment and Theta alone is below conventional), so no larger checkpoint was used for P1 and no conditional extension was run (§10).

**Exploratory** (descriptive only; no test):
- **Layer structure.** Silhouette by layer: Theta −0.05, conventional +0.05, random projection −0.02. Within/between-layer distance ratio: Theta 0.96, conventional 0.79, random projection 0.97. Both conventional and Theta distance from layer 1 grow monotonically with depth (conventional 8.3 → 19.4, Theta 23.9 → 30.5).
- **Role pairing** (find an expert's own up from its gate among 16; chance 0.06):
  - gate→up: Theta 0.24, conventional 0.48, random projection 0.09. A row-aligned cosine gets 1.0, because gate and up share the intermediate-unit order.
  - gate→down: Theta 0.06, conventional 0.23.
  - Theta's position sensitivity (B4) prevents it from using the shared hidden-unit order.
- **Shared expert vs routed.** The shared expert's distance to the routed centroid, relative to the median routed distance, is 1.6–3.7× in Theta and 6.7–34× in conventional statistics. Theta compresses this difference, which is real and large in conventional statistics.
- **Outliers.** Theta and conventional outlier scores correlate (Spearman 0.71). The top outlier is the same in both: layer 19 expert 13 (z = 3.79 and 3.64).
- **What Theta encodes.** Theta PC1 (19.9% of variance) correlates 0.92 with the gate's row-norm coefficient of variation. Theta's top 8 PCs are predicted from conventional statistics with R² 0.92, 0.74, 0.91, −0.15, −0.05, 0.43, 0.15, 0.00. Its dominant axes are re-descriptions of norm statistics; the residual axes predict nothing tested here.

## 6. Recruitment correspondence (§11) — existing routing data only

`scripts/recruitment.py`, `results/recruitment_profiles.json`. No routing observation was generated.

- **Phase III/IV native captures (primary, §7).** 406 files → 775 de-duplicated frames → **95 independent prompt groups**.

  | Layer | Experts ever selected (of 256) | Median groups selecting an expert | Gini |
  |---|---|---|---|
  | 28 | 178 | **3** | 0.81 |
  | 34 | 186 | **3** | 0.77 |

  The §7 rule (≥ 50 groups **and** median ≥ 5) **fails**. P2 is therefore reported descriptively, and `proposals.json → routing_acquisition_spec` specifies what would suffice: ≥ 50 independent prompt groups with median ≥ 10 groups per expert at the 8 atlas layers, about 120 origins × 200 positions.
- **Sensitivity (post hoc, not used).** Adding the released Phase V captures gives 1,336 frames, 102 groups and a median of exactly 5. Using this to unlock P2 would be a post-hoc rescue, so it was not done.
- **MRI temporal tier-1** (descriptive). 8 captures of 6 independent prompts, with `expert_ids` at all 40 layers. Median groups per expert at the roster layers: 0–6. This is far too few for expert-level labels.
- Token-level co-selection counts were not used as independent expert labels, and co-recruitment is not read as shared computation.

## 7. Stage D — GDN head taxonomy and P3

`scripts/stage_d_gdn.py`, `results/stage_d_gdn.json`, `gdn_heads.json`.

**Units.** 960 value heads: 30 GDN layers × 32 value heads. Value head j reads key head j mod 16.
- Head features: the pooled embeddings of its key head's q and k (128 × 2048 each), its own v and z (128 × 2048 each) and, in the primary variant, its beta and alpha rows (1 × 2048 each). Embeddings are concatenated per role.
- **Never included:** `ssm_a`, `ssm_dt.bias`, conv1d, `ssm_norm`, `ssm_out`.
- One layer is one encode of 49 windows, with each window holding exactly one (q, k) or (v, z) pair (asserted).

**Target.** log10 static half-life h0 = ln 2 / −(softplus(dt_bias)·a) at alpha = 0. It is recomputed live and asserted equal to the Cartography II record (rounded to 4 decimals). Quantiles: 1% −1.43, 50% 1.32, 99% 4.20, i.e. from under one token to about 16,000 tokens.

**CV.** Held-layer outer CV: 5 folds of 6 layers (`layer mod 5`); 95% CIs bootstrapped over layers.

| Feature set | Primary R² [CI] | ρ | Strict R² [CI] | ρ |
|---|---|---|---|---|
| layer depth only | 0.007 | 0.09 | 0.007 | 0.09 |
| conventional | 0.322 [0.21, 0.42] | 0.65 | 0.202 [0.12, 0.28] | 0.46 |
| Theta | **0.581** [0.52, 0.64] | 0.81 | 0.207 [0.16, 0.26] | 0.52 |
| conv + Theta | **0.602** [0.54, 0.67] | 0.82 | **0.271** [0.17, 0.35] | 0.57 |
| random projection | 0.495 [0.40, 0.59] | 0.76 | 0.055 [−0.01, 0.10] | 0.28 |
| conv + random projection | 0.552 [0.45, 0.64] | 0.78 | 0.215 [0.11, 0.30] | 0.48 |
| depth + conventional | 0.319 | 0.66 | 0.193 | 0.46 |
| depth + conv + Theta | 0.610 | 0.83 | 0.277 | 0.57 |

| Increment test | Primary ΔR² (null q95, p) | Strict ΔR² (null q95, p) |
|---|---|---|
| **Theta over conventional (500 perms, primary test)** | **+0.281** (0.002, p = 0.002) | **+0.069** (0.0007, p = 0.002) |
| random projection over conventional (200 perms, matched control) | +0.230 (0.004, p = 0.005) | +0.013 (0.002, p = 0.005) |
| Theta over depth + conventional (200 perms, secondary) | +0.291 (p = 0.005) | +0.084 (p = 0.005) |

The p-values are at the permutation floor (1/501 and 1/201).

**Reading.**
- **Primary variant.** The beta/alpha rows carry most of the signal. A random projection of the same tensors already reaches R² 0.50, so the primary result mostly says that the alpha-gate row is co-adapted with the head's decay constant.
- **Strict variant.** This is the clean test: no decay-related tensor is seen. Theta alone ties conventional statistics (0.21 vs 0.20), but adds +0.069 on top of them. That is about 5× what an equally sized random projection adds (+0.013), and it holds when layer depth is also in the base (+0.084).
- **Within-layer.** Held-out ranking within layers (Spearman, strict): Theta 0.59, conv + Theta 0.61, conventional 0.46, random projection 0.37. Primary: 0.83 / 0.83 / 0.62 / 0.80. The gain is not a between-layer artefact.
- **Size of the effect.** It is real but modest: strict R² 0.27 leaves most of the log-half-life variance unexplained.

**Secondary and exploratory.**
- **Dead-alpha heads** (7 heads whose alpha row is near zero; descriptive rank of the within-layer Theta outlier score).
  - Primary: ranks 1–6 of 32 for all 7 heads (3 rank first).
  - Strict: ranks 1, 6, 7, 8, 22, 30, 32.
  - The primary outlier signal is the near-zero alpha row itself; their q/k/v/z are unremarkable.
- **Realised/static ratio.** Blocks 8/20/24/32 only; descriptive. Held-layer R² is ≤ 0 for every feature set (Theta Spearman 0.27). Four layers cannot support this target.
- **Taxonomy** (k-means, k = 4 fixed in advance, strict features). Adjusted mutual information with the h0 quartile: Theta 0.018, conventional 0.038, random projection 0.014. AMI with layer: 0.18 / 0.19 / 0.31. Unsupervised clusters follow layer, not timescale; **no recurrent-head taxonomy is exported as a classification.**

## 8. Stage E — HC block-0 routing sensitivity and P4

`scripts/stage_e_hc.py`, `results/stage_e_hc.json`; intervals in `stage_e_uncertainty.json` (§10 item 13).

**Setup.**
- **Units.** 108 static perturbations of the block-0 inject rows (4 × 8192), each in its own in-memory copy:
  - 9 quantization levels (plain requant Q8_0 … Q2_K)
  - Gaussian, matched in ‖Δ‖ to each level, 3 seeds
  - low-rank, rank 1 and rank 4, matched ‖Δ‖, 2 seeds
  - orientation: Δ confined to the top-64 read subspace of RMSNorm(e)·γ, or to its orthogonal complement, matched ‖Δ‖, 2 seeds. The top-64 subspace holds 78% of the read-input variance.
- **Target.** The exact frequency-weighted mean |Δw|, with w = 2σ(inject), over the Cartography II census: 29,529 tokens, 15.5 M events.
- **Evaluation.** Leave-one-family-out. Intervals use a level-cluster bootstrap, 2000 draws.

| Predictor | LOFO R² | ρ | ρ within held-out family (gauss / low-rank / orientation / quant) |
|---|---|---|---|
| log relative error | 0.249 | 0.54 | 0.97 / 0.90 / 0.57 / 0.95 |
| angular error | **0.519** | 0.73 | 0.97 / 0.97 / 0.54 / 0.95 |
| conventional displacement | 0.254 | 0.56 | 0.97 / 0.89 / 0.54 / 0.98 |
| Theta token-level Frobenius | 0.449 | 0.71 | 0.95 / 0.93 / 0.52 / 0.90 |
| **Theta pooled** | **0.508** | 0.75 | 0.95 / 0.94 / 0.57 / 0.88 |
| random projection displacement | 0.258 | 0.57 | 0.97 / 0.65 / 0.74 / 0.98 |
| Theta token + relative error | 0.370 | 0.67 | — |
| conventional + relative error | 0.258 | 0.54 | — |
| *oracle: read-subspace energy + rel. error* | −12.8 | 0.63 | orientation 0.96 |

| Paired difference (level-cluster bootstrap) | ΔR² [95% CI] | Δρ [95% CI] |
|---|---|---|
| Theta pooled − log relative error | **+0.26** [0.12, 0.46] | +0.21 [0.13, 0.44] |
| Theta pooled − conventional displacement | +0.25 [0.08, 0.51] | +0.19 [0.05, 0.43] |
| Theta pooled − random projection | +0.25 [0.07, 0.52] | +0.18 [0.07, 0.38] |
| Theta pooled − **angular error** | **−0.01** [−0.11, 0.08] | +0.02 [−0.03, 0.07] |
| Theta token − angular error | −0.07 [−0.18, 0.02] | −0.02 [−0.07, 0.03] |

**Reading.**
- Theta generalizes across perturbation families better than relative error, conventional displacement or a random projection.
- It is **indistinguishable from angular error**, a one-line conventional measure.
- Neither Theta nor any weight-only measure sees what matters for the orientation family, namely whether Δ lies in the subspace the inject rows actually read (ρ 0.52–0.57 vs the oracle's 0.96). That information lives in the activation distribution, not in the weights.

**Secondary and descriptive.**
- **Within-level matched-norm ranking** (median ρ across the 9 levels, secondary): Theta pooled 0.48, angular error 0.32, random projection 0.32, conventional 0.08, oracle 0.56. With 12 units per level and no interval, this is a hint, not a result.
- **Published checkpoints** (n = 2, descriptive). The stock Q8_0 inject has target 1.0e-5 and Theta displacement 2.33. DASLab GSQ's Q8_0 inject has a target 2.4× smaller and a Theta displacement 1.8× larger: Theta ranks them backwards.
- **Metadata.** Zero vs the `lora_A` string: pooled distance 0.26.

## 9. Stage F — Engram qualification (contract-only)

`scripts/stage_f_engram.py`, `results/stage_f_engram.json`.

**Scope.** The 7 × 64-row population atlas is conditional and was not run (Baseline stop; §10 item 5). Its populations are defined and frozen in the script, and all seven have 64 rows. What ran is a Stage-A-type qualification of the (1 × 128) row class: 16 frequent-bigram rows (heads 0–7) and 16 rare-trigram rows (heads 8–15).
- Each row is its own tensor and window, with zero metadata (primary).
- No adjacent hash buckets were combined, and no hash locality is interpreted.

| Measurement | Result |
|---|---|
| Pairwise distance agreement, overall (Spearman over row pairs) | Theta vs raw-row Euclidean 0.14; Theta vs raw cosine 0.62; Theta vs head-centred rows 0.13; **Theta vs projected value (`ple_value` head block × row) 0.03**; raw vs projected value 0.91; random projection vs raw 0.93 |
| Same, within head (median) | Theta vs raw 0.48; Theta vs projected value 0.58; raw vs projected value 0.97 |
| Theta norm vs row norm | Spearman −0.22 |
| Metadata: zero vs `embed_tokens` string | 0.015 × between-row distance (insensitive) |
| Context: same rows batched in one window vs isolated | 0.14 (bigram), 0.24 (trigram) × between-row distance |
| Reconstruction, isolated rows | R² min 0.40, median 0.64, max 0.96 |
| Reconstruction, batched | R² 0.95 (bigram), 0.92 (trigram) |
| IQ4_NL vs BF16 rows | Theta displacement 0.05 × between-row distance (raw relative error 0.074) |

**Reading.**
- A 128-value Engram row is already as small as one Theta latent, so there is no compression to gain.
- Theta's distances discard row magnitude and barely track the functional (projected-value) geometry. The raw rows track it at 0.91–0.97, so the raw rows are the better representation.
- Isolated reconstruction is poor, and a row's latent depends on its window-mates.

## 10. Size escalation (§17) and Addendum A1 — Theta-1B on GDN heads

**Frozen decision.** The §8 Baseline stop triggered on P1, so the protocol forbade a larger checkpoint, and none was used for P1, P2 or P4.

The two §8 rows conflicted: the escalation row's own trigger ("a primary comparison shows a positive increment at p < 0.05") was met by P3. The conflict was resolved conservatively, as a stop. After the 200M P3 result, **the user explicitly authorized** a Theta-1B check of P3 only. It was specified in `PROTOCOL_ADDENDUM_1B_GDN.md` before any 1B latent was computed (§10 item 12).

**Qualification Q1–Q4** (`results/size_gdn_qualify_{200M,1B}.json`). Layers 8 and 24 were pre-chosen. Ratios are per-head strict-embedding displacement / D_between (median over the 32 heads), given as layer 8 / layer 24.

| | Theta-200M | Theta-1B |
|---|---|---|
| Parameters | 216 M | 942 M |
| Q1: repeat encode of layer 8, max \|Δ\| / token SD | 0.0 | 0.0 |
| Q2: key-dimension permutation π_k | 0.21 / 0.18 | 0.20 / 0.13 |
| Q2: value-dimension permutation π_v | 0.22 / 0.17 | 0.19 / 0.14 |
| Q2: held-out prediction shift (median \|Δŷ\| / within-layer SD of log10 h0; Theta-only and conv + Theta) | 0.009–0.047 | 0.018–0.041 |
| Q3: zero metadata vs `v_proj` string | 0.22 / 0.14 | 0.20 / 0.14 |
| Q4: CPU encode, s/window (16 threads) | 0.45 | 2.56 |

Both permutations are exactly function-preserving. On real layer-8 weights, a float64 gated delta-rule reference changes its output by at most 1.5e-15 (relative) under π_k and 5.3e-16 under π_v. Conventional features change by at most 1e-14.

Every ratio passes the B4 threshold (< 0.5) at both sizes. For GDN heads, the position sensitivity that hurt the expert work (B4) is therefore small. The 1B medians are not below half of the 200M medians, so by the Addendum criterion **size does not improve symmetry or metadata robustness.**

**Replication R1–R3** (`results/stage_d_gdn_1B.json`, `size_comparison.json`). Identical heads, folds, blocks and target. The conventional and random-projection blocks do not depend on Theta's size.

| | Primary 200M | Primary 1B | Strict 200M | Strict 1B |
|---|---|---|---|---|
| conventional | 0.322 | 0.322 | 0.202 | 0.202 |
| Theta | 0.581 | 0.494 | 0.207 | 0.173 |
| conv + Theta | **0.602** | 0.579 | **0.271** | 0.239 |
| conv + Theta-200M + Theta-1B | 0.609 | | 0.256 | |
| Theta increment over conventional (500 perms) | +0.281, p = 0.002 | +0.257, p = 0.002 | +0.069, p = 0.002 | **+0.037, p = 0.002** |
| Theta increment over depth + conventional (200 perms) | +0.291 | +0.269 | +0.084 | +0.060 |
| Within-layer Spearman, conv + Theta | 0.83 | 0.81 | 0.61 | 0.59 |

Paired size effects (1B − 200M, same held-out folds, 2000 layer bootstraps):

| Effect | Primary | Strict |
|---|---|---|
| R2: conv + Theta | −0.024 [−0.047, +0.001] | **−0.032 [−0.053, −0.009]** |
| R3: Theta alone | −0.087 [−0.130, −0.048] | −0.034 [−0.069, +0.001] |

**Decision, by the Addendum A1 rule.**
- **R1 replicates:** the strict increment is positive at p < 0.05 at 1B as well. The GDN timescale signal is therefore a property of the Theta family, not of one checkpoint.
- **No material improvement:** the R2 interval does not exclude zero on the positive side. In the strict variant it excludes zero on the negative side, so Theta-1B is slightly *worse* than 200M.
- **No complementarity:** adding both sizes does not help (strict 0.256 < 0.271).
- **Descriptive differences:**
  - The 7 dead-alpha heads, which are top outliers in 200M's primary embedding, are among the *least* outlying at 1B (ranks 12–32 of 32).
  - k-means AMI with the h0 quartile is 0.03 (200M 0.02).
- Theta-3B is not justified and was not fetched.

**GPU benchmark** (user-authorized, §10 item 14; `results/gpu_benchmark{,_encode}.json`).
- **Workload.** The same 1,764 Theta-1B windows (30 GDN layers plus the 6 permuted and zero-metadata variants) at batch 1.
- **Settings.** Strict fp32 (no TF32), deterministic kernels.
- **Timing.** "Encode" is Theta's own synchronized clock around the encoder, excluding windowing, and is identical in definition on both devices.
- **CPU context.** The CPU ran with 16 threads on the 64-core host. An unrelated ~24-core job shared the host (load average 27–37), so the CPU timings are contended, as measured. Stage A's uncontended projection was about 2.3 s/window.

| | CPU (16 threads) | RTX 4090 | Speedup |
|---|---|---|---|
| Encode, s/window | 1.92 | **0.069** | **27.8×** overall; per-layer median 25.9× (range 25.0–37.8×) |
| Encode, total | 3,384 s | 122 s | 27.8× |
| End-to-end wall for the encode set | ≈ 64 min (qualification 20.7 min + P3 encoding about 43 min) | 5.9 min, including CPU-side Qwen4 slicing, windowing and conventional features at 4 threads | ≈ 11× |
| Batch 8 instead of 1 | — | 0.065 s/window (no gain; not bit-identical to batch 1, max \|Δ\| 0.031) | — |

**Agreement.**
- Repeat GPU encodes are bit-identical.
- GPU vs CPU token latents differ by up to 0.0064 × the token SD (median 3e-6 ×). Pooled latents differ by at most 0.0016, and strict head embeddings move at most 5e-5 × D_between.
- P3 R² from GPU latents equals the CPU value to 4 decimals for all four Theta feature sets.
- The maximum token difference exceeds the B1 tolerance (1e-3 ×), so the GPU serves only for timing and agreement; all results use the CPU latents.
- In practice the GPU makes Theta-1B cheaper to run than Theta-200M is on CPU. The bottleneck then moves to CPU-side slicing and feature extraction.

## 10a. Addendum A2 — where the GDN signal sits, and its stability under quantization

`PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md` (sha256 `411d2138…`), user-requested and frozen before its analyses. Files: `results/gdn_followup_roles.json`, `gdn_followup_quant.json`, `gdn_followup_quant_diagnostic.json`. Everything uses Theta-200M, the strict variant, P3's held-layer CV and the 960 heads.

**F1 — which projection carries the increment** (base: the full strict conventional block, R² 0.202; all four Theta roles reach 0.271).

| Role | conv + Theta_r R² | ΔR² over conventional [layer CI] | p (Holm) | Matched random projection ΔR² (p) | Leave-one-out loss [CI] |
|---|---|---|---|---|---|
| q | 0.208 | +0.006 [−0.010, 0.019] | 0.016 | −0.013 (0.64) | −0.001 [−0.012, 0.014] |
| k | 0.203 | +0.001 [−0.011, 0.013] | 0.044 | −0.002 (0.14) | +0.002 [−0.010, 0.019] |
| **v** | **0.261** | **+0.059** [−0.023, 0.133] | 0.008 | −0.005 (0.21) | +0.008 [−0.016, 0.028] |
| **z** | **0.249** | **+0.047** [−0.034, 0.115] | 0.008 | +0.029 (0.005) | +0.016 [−0.007, 0.038] |

**Reading.**
- **Frozen A2 rule.** All four roles are *redundant carriers*: each passes the single-role test after Holm correction, and no leave-one-out interval excludes zero.
- **Where the increment sits.** Almost entirely in the value-side projections. v alone recovers 86% of the full increment and z alone 68%; q and k add ≤ 0.006.
- **v vs z.** v's information is specific to Theta, since a matched random projection of v adds nothing. z's is partly reachable by a random projection (+0.029).
- **Theta-1B** (secondary point estimates) shows the same ordering: z +0.047, v +0.030, q and k ≈ 0.
- **Heterogeneity.** The layer-bootstrap intervals for single roles include zero even where the permutation test is at its floor, so the increment varies considerably across layers.
- **Limits.** This locates where the learned code carries timescale information. It is not a mechanism claim.

**F2 — stability under quantization.** The stock UD-Q4_K_M file stores GDN q/k/v/z as Q8_0, byte-identical to a plain Q8_0 requant of BF16 (checked on layer 0). It is the only released file with full GDN tensors locally. Plain Q4_K serves as a harsher stress control.

| | Stock q4 (Q8_0) | Requant Q4_K |
|---|---|---|
| F2a: Theta displacement / D_between, median (max) | **0.026** (0.048) | 0.139 (0.191) |
| F2a: conventional, standardized / raw | 9.6 / 0.0014 | 0.17 / 0.017 |
| F2a: random projection | 0.003 | 0.039 |
| F2b: within-precision R², conventional / Theta / conv + Theta | 0.209 / 0.207 / 0.272 | 0.209 / 0.208 / 0.280 |
| F2b: Theta increment over conventional (500 perms) | **+0.063, p = 0.002** | +0.071, p = 0.002 |
| F2c: transfer BF16→quantized, conv + Theta R² (Δ vs BF16 [CI]) | −3.55 (−3.82 [−4.80, −2.94]) | 0.272 (+0.001 [−0.004, +0.006]) |
| Frozen A2 decision | **not stable** | stable (descriptive) |

**Post-hoc diagnostic** (§10 item 16; not a pre-registered test). The stock-q4 failure comes from the conventional baseline, not from Theta.
- Q8_0 is symmetric, so weights below half a quantization step round to exactly zero. The conventional `near_zero_frac` rises about 10× (0.001 → 0.010), a shift of 45–83 BF16 standard deviations.
- Q4_K's per-block minimum rarely yields exact zeros, so the same shift there is ≤ 1 SD.
- With those 4 of 148 conventional features removed, BF16→Q8_0 transfer loses nothing: conv + Theta R² 0.272 vs 0.270 (Δ +0.002 [−0.002, +0.006]). Theta alone is 0.2067 vs 0.2066.

**Conclusions.**
- Theta's GDN timescale information is stable under both quantizations. Its latents move ≤ 0.14 × D_between, the within-precision increment holds, and a model trained on BF16 transfers.
- Exact-zero statistics are precision artefacts and should be excluded from any conventional baseline compared across precisions.

## 11. Proposals and priorities (Stage G, §18, §19; `proposals.json`)

None of these was executed.

Priorities are set from the measured qualification. The specifications are in `proposals.json`.

| Priority | Proposal | Why | Cost / prerequisites |
|---|---|---|---|
| 1 | **Stage G, restricted to GDN heads** | Now the main open question for the only positive result: does the v/z timescale signal transfer to other hybrid-recurrent checkpoints? Permutations inside GDN heads barely move the embeddings (0.13–0.22 × D_between), and quantization is harmless (A2, §10a). About 1,500 windows per subject (≈ 11 min on CPU at 200M). | Downloads of other checkpoints, which need separate authorization; a conventional baseline without exact-zero statistics; a protocol frozen first |
| 2 | **Routing acquisition** (enables P2) | The only primary question left untestable. The specification asks for ≥ 50 independent prompt groups, median ≥ 10 groups per expert at the 8 atlas layers, and about 120 origins × 200 positions. | GPU time on Astra's schedule; not a Theta cost |
| 3 | **§19 AR-Prime as a controlled testbed** | Its symmetries and ground-truth circuits are known, so it can measure whether any weight-space code is usable after alignment. That is the failure (B4) that blocks every expert application here. | CPU; needs AR-Prime checkpoints with known structure |
| Done | **GDN timescale follow-up (Addendum A2)** | The increment sits in v and z and survives Q8_0 and Q4_K quantization (§10a) | about 30 min CPU, completed |
| Deprioritized | Stage G for experts; §18 latent perturbation of Qwen4 tensors; Theta-3B (13.1 GB) | Position sensitivity (B4) and the negative P1/P4 comparisons | — |
| Abandoned | Theta expert atlas; Engram row atlas (7 × 64); Theta HC-sensitivity predictor | See §15, answer 12 | — |

## 12. MRI export (§20)

`scripts/mri_export.py` → `export/weightspace_atlas_v1/`, schema `mri.weightspace_atlas/1`. Project MRI was not modified.

- **Envelope.** Every file is `{schema, section, atlas_class, evidence_class, sources[{path, sha256}], caveats, data}`.
- **Classes.** `atlas_class` uses this study's finer classes. `evidence_class` maps them onto MRI's existing nine classes (for example, `learned_weight_space_embedding` → `descriptive_statistic`).
- **Proposed new class.** The manifest proposes a new MRI class `learned_weight_embedding` and leaves the decision to MRI.
- **Contents.** Subject and Theta provenance; encoding configuration; qualification controls; expert units and embeddings (Theta and conventional, PCA-16 with recipe); expert tests and exploratory geometry; recruitment profiles (descriptive); GDN heads (reconstructed static h0), embeddings, tests and exploratory taxonomy; the 1B GDN tests and embeddings; HC sensitivity with intervals; Engram qualification; size comparison; resources; proposals.
- **Not exported.** No expert or head "type" labels: the clusters are exported only as exploratory statistics with their AMI against layer and timescale.
- **Paths.** Home paths are replaced by `~`.

## 13. Resources

From `results/resources.jsonl`: 26 recorded runs, including two reconstructed records (the crashed Stage D run and the A2 encode run).

| Block | Wall | Notes |
|---|---|---|
| Pilot: Stage A + B1–B6 | 25.6 min | within the 30-min pilot |
| Frozen-protocol extension: adapter, recruitment, C, D (including the crashed run), E, F, P4 intervals | 29.6 min | |
| Addendum A1 on CPU: qualification at 200M and 1B, 1B P3, comparison | 73.4 min | user-authorized |
| GPU benchmark: encode on the RTX 4090, plus comparison | 6.2 min | user-authorized; overlapped the CPU P3 run |
| Addendum A2 on CPU: role ablation, 2,940 quantized encodes, quantization analysis, diagnostic | 29.6 min | user-requested follow-up |
| **Total** | **164.4 min** | The frozen-protocol work took 55 min (pilot plus extension), within its 30 min + 2 h budget. Addendum A1, the GPU benchmark and Addendum A2 were each requested separately by the user. |

- **CPU time.** 25.9 CPU-hours in the parent processes, plus 1.5 CPU-hours of permutation-pool workers measured from Addendum A1 on. The A2 encode run's CPU time was not recorded: about 1,300 s of encoding at ≤ 16 threads, so ≤ 5.8 CPU-hours. Earlier pool CPU was not measured (§10 item 11); it is bounded by 16 single-threaded workers × each permutation test's wall time.
- **Memory.** Peak RSS was 12.2 GiB (Stage E, census loading); every Theta run stayed under 8 GiB. GPU peak allocation was 4.8 GiB of 24 GiB.
- **Threads.** CPU threads were capped at 16 of 64 after the first two runs (§10 item 1). The GPU run used 4 CPU threads.
- **Disk.** 2.5 GB for Theta-200M and the metadata store, 3.6 GB for Theta-1B, about 0.2 GB of latent caches, all git-ignored.

## 14. Deviations

All are logged in `PROTOCOL.md` §10, appended after the runs. In brief:
1. BLAS thread cap added after B2.
2. Encode batch size 1.
3. Recruitment sources found after freezing (Phase V sensitivity only).
4. The §8 escalation reading.
5. No conditional extensions after the Baseline stop; Stage F reduced to contract-only.
6. Stage F operationalisation.
7. Added matched random-projection and depth controls.
8. Pilot 25.6 min.
9. h0 cross-check tolerance (code fix).
10. Stage F indexing (code fix).
11. Permutation-pool CPU accounting.
12. User-authorized Theta-1B replication of P3 (Addendum A1).
13. P4 intervals computed post hoc from saved units.
14. User-authorized GPU benchmark of the Theta-1B encoder (timing and agreement only).
15. Addendum A2: GDN role ablation and quantization stability (user-requested).
16. A post-hoc diagnostic of A2's stock-q4 decision; reconstructed encode resource record.

None changes a frozen primary test, its unit or its threshold.

## 15. Answers to §23

**1. Can Theta encode Qwen4's weights reproducibly?** **Yes (completed).** Latents are bit-identical (max |Δ| = 0.0) under:
- in-process and new-process repeats,
- batch size 1 vs 6 (and 1 vs 8 in Stage A),
- thread counts 16 vs 8,
- reversed state-dict order within the frozen geometry.

The same holds at Theta-1B (Addendum Q1: max |Δ| = 0.0 on CPU, and on the RTX 4090 under deterministic kernels; GPU vs CPU agree to ≤ 0.0064 × token SD, which leaves every P3 R² unchanged to 4 decimals). Reconstruction is finite but weak on expert tensors: R² 0.53–0.57, against 0.61–0.72 for a PCA-128 code of the same tensor and 0.50 for a random 128-d subspace.

**2. How much information comes from weights versus metadata?** **Mostly weights (completed, B2).** η²(weights) is 0.75 vs η²(metadata) 0.23 on pooled expert embeddings.
- Named-layer metadata moves embeddings 0.15–0.24 × D_between and does not leak layer identity: layer classification is unchanged under layer-indexed and layer-permuted strings.
- A role-swapped string moves a gate 0.05, while the expert's own up projection is 0.21 away.
- Metadata becomes a strong factor only when it is out of family: foreign same-shape strings move embeddings 0.9–1.3 × D_between, and zero metadata 0.5–0.7 ×.
- For the small tensor classes, zero vs in-family strings moves embeddings 0.14–0.22 × D_between for GDN heads (200M; 1B: 0.14–0.20 ×) and 0.015 × the between-row distance for Engram rows.
- The frozen in-family `generic` rule is stable.

**3. How sensitive are embeddings to window placement and tensor ordering?** **Strongly in absolute terms; controlled under the frozen geometry (completed, Stage A and B3).**
- Windows span tensors: a co-windowed tensor changes another's latents by 0.21 (relative).
- Positions are absolute within the tensor: a row shift of 100 changes latents by 0.40, and padding vs a filled window by 0.47.
- Under the frozen geometry, each expert role fills whole windows and each GDN window holds one (q, k) or (v, z) pair. There, neighbour-context displacement of matched tokens is 0.12 × D_between (B3 pass), and reversed ordering is bit-identical.
- Small tensors that must share a window remain context-dependent: Engram rows batched vs isolated move 0.14–0.24 × the between-row distance.

**4. How stable are embeddings under function-preserving permutations?** **Not stable for expert hidden units; stable for GDN head dimensions (completed, B4 and Addendum Q2).**
- Exact Qwen expert intermediate-unit permutations move the joint expert embedding 0.53–0.74 × D_between (B4 narrow). The down projection alone moves 0.82–1.05 ×.
- Synthetic SwiGLU moves 0.72, a 3-layer MLP 0.94, and the HF fused layout 0.71–0.73.
- Within-tensor row and column shuffles move 0.44 and 0.80, and Theta cannot separate them from real experts.
- Permuting the 128 key or value dimensions of every GDN head moves strict head embeddings only 0.17–0.22 × D_between at 200M (0.13–0.20 × at 1B). These head-internal permutations are far smaller relative to the large between-head distances.
- Conventional statistics are exactly invariant to all of these.

**5. Does Theta reveal expert organization beyond conventional statistics?** **No (completed, P1 negative).**
- Theta predicts layer rank with R² 0.51 vs 0.75 for conventional statistics, and adds nothing to them (ΔR² −0.013, p = 0.39). A matched random projection does add (+0.029, p = 0.01).
- Exploratory geometry agrees: Theta is weaker on layer silhouette, role pairing (gate→up 0.24 vs 0.48) and shared-vs-routed separation.
- Its leading axes are norm statistics (PC1 vs gate row-norm CV: r = 0.92).

**6. Does expert latent similarity predict native recruitment?** **Unavailable evidence.** The existing captures give 95 independent groups, and the median expert at layers 28/34 is selected in 3 of them (rule: ≥ 5). P2 was not run. An acquisition specification is in `proposals.json`. Adding Phase V would reach a median of exactly 5; that is reported as sensitivity only and was not used.

**7. Can recurrent regimes be predicted without explicit timescale parameters?** **Partly, yes (completed, P3 positive).** On held-out layers, with no A, dt, conv, norm or output tensors:
- **Strict variant** (q, k, v, z only): conv + Theta R² 0.27 (ρ 0.57) vs conventional 0.20. The increment is +0.069 (p = 0.002), about 5× a matched random projection's (+0.013). It survives adding depth to the base, and it holds within layers (ρ 0.61 vs 0.46).
- **Primary variant** (+ beta/alpha rows): R² 0.60, mostly from the alpha row.
- **At Theta-1B:** the increment replicates (+0.037, p = 0.002) but is smaller (§10).
- **Where it sits and how robust it is (Addendum A2, §10a).** It lives in the value-side projections v and z, with q and k adding ≤ 0.006. It is stable under Q8_0 and Q4_K quantization of the weights, apart from a conventional-baseline artefact.
- **Limits.** The effect is modest in absolute terms. Unsupervised clusters follow layer, not timescale (AMI with the h0 quartile 0.02), so no head taxonomy is claimed.

**8. Does Theta predict HC routing sensitivity better than conventional numerical error?** **Better than relative error, not better than angular error (completed, P4).**
- Leave-one-family-out R²: Theta pooled 0.51 vs log relative error 0.25, a difference of +0.26 [0.12, 0.46]. Conventional displacement and the random projection are similarly behind.
- Angular error reaches 0.52, a difference of −0.01 [−0.11, 0.08].
- No weight-only measure predicts the orientation family (ρ ≈ 0.55 vs 0.96 for the activation-informed oracle).
- On the two published inject variants, Theta ranks them backwards (descriptive).

**9. Is Theta suitable for individual Engram representations?** **No (completed, contract-only qualification).**
- A 128-value row is no larger than one Theta latent.
- Theta distances barely track the rows' raw geometry (ρ 0.14 overall, 0.48 within head) or their static projected values (0.03 overall, 0.58 within head), while raw rows track projected values at 0.91–0.97.
- Isolated-row reconstruction has median R² 0.64.
- Latents depend on window-mates.
- The 7 × 64-row atlas was not run, and it is not recommended.

**10. Does increasing Theta size materially improve the relevant measurements?** **No (completed for P3; not tested elsewhere, by protocol).** On the only positive question, P3, Theta-1B:
- replicates the strict increment (+0.037, p = 0.002),
- is slightly worse than 200M (strict conv + Theta R² 0.24 vs 0.27, paired Δ −0.032 [−0.053, −0.009]),
- leaves symmetry and metadata robustness unchanged (0.13–0.20 vs 0.14–0.22 × D_between),
- has 4.4× the parameters and costs 5.7× more CPU per window. On the RTX 4090 it encodes 27.8× faster than the 16-thread CPU.

P1, P2, P4 and Engram were not run at 1B: the frozen Baseline stop forbade it, and the user-authorized addendum covered P3 only. That evidence is therefore unavailable, not negative. Theta-3B is not justified.

**11. Which findings justify extending the atlas?** **Only the GDN timescale result.** The strict P3 increment is the one primary comparison in which a learned weight-space code adds information that conventional statistics and a matched random projection do not. It replicates across two Theta sizes, and permutations inside the GDN heads barely perturb it.

The bounded follow-up is done (Addendum A2, §10a):
- **Which projection carries it:** v and z; q and k add ≤ 0.006.
- **Whether it survives quantization:** yes, at Q8_0 and Q4_K.

The one extension still justified is to test whether it transfers to other hybrid-recurrent checkpoints (Stage G restricted to GDN heads, §11 priority 1). That needs downloads, which are outside this assignment.

Nothing in the expert, HC or Engram results justifies extending the atlas.

**12. Which applications should be abandoned or deprioritized?**
- **Abandon:**
  - the Theta expert atlas as a description of expert organization (P1 negative, B4 narrow, role pairing weak);
  - Theta representations of individual Engram rows, including the 7 × 64 population atlas;
  - Theta as an HC sensitivity predictor (angular error is equal and free; the decisive information is in activations, not weights).
- **Deprioritize:**
  - §18 latent perturbation of Qwen4 tensors (the code is not invariant to the symmetries such an edit would need to respect; synthetic or AR-Prime testbeds only);
  - Stage G cross-checkpoint comparison of experts (position sensitivity makes expert matching meaningless without alignment);
  - Theta-3B.
- **Keep, data-limited:** P2, which waits on routing acquisition and is not a Theta question until then.
