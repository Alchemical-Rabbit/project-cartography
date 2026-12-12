# Project Cartography V — Comparative Anatomy of Reasoning-Efficiency Post-Training: PROTOCOL

Branch `posttraining-anatomy` (from `temporal-coadaptation` @ 6d63119). Directory `posttraining_anatomy/`.
CPU-only, read-only architectural census. No subject-model inference, training, weight modification, adapter
construction, checkpoint merging, steering, recurrent-state or Engram intervention. Theta is not used (§T).

**Freeze rule.** This file is frozen before the first tensor-payload read (§ACQ phases V onward). After freezing it is
append-only: the SHA-256 of the frozen prefix is recorded in `scripts/pa_common.py` and checked by `run_all.sh`;
deviations are appended in §K. Stage A metadata (registry, Xet reconstruction plans, identity maps) and the Stage B
stock-vs-GGUF verification were run before freezing; they read no derivative payload and inform only the acquisition
roster (scope localisation), never effect sizes.

## §0 Subjects, lineage contract and evidence labels

| Role | Repository @ pinned revision | Use |
|---|---|---|
| Reference | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` | Local read-only HF BF16 copy (`/data/qwen4-reference/stock`), all 33 shards verified against the pinned LFS SHA-256 (Stage A). |
| Swift | `ukisai/Swift-Qwen4-35B-A3B` @ `b4be5d497ee6c2ac6312aa32f88fdfead364422e` | HF BF16 safetensors; ranged reads. |
| ThinkingCap | `bottlecapai/ThinkingCap-Qwen4-35B-A3B` @ `9273e6f8463052c255d8af74e48e11306859032c` | HF BF16 safetensors; ranged reads. |
| Historical stock | `Qwen/Qwen4-35B-A3B` @ `849378c8db0d4537b7c6731738147378729d8920` (pre 2026-12-07/08 MTP update) | Metadata and small samples only (MTP provenance). |
| GGUF | local BF16 GGUF of Cartography I–IV; Swift GSQ-RCO GGUF @ `e7d39139` (metadata) | Stock correspondence check only; never in the learned-release comparison. |

`ΔW_S = W_Swift − W_stock` and `ΔW_T = W_ThinkingCap − W_stock` are **released-checkpoint deltas relative to the pinned
stock reference**, not the complete optimisation updates of either run (training snapshots are unknown; Swift's MTP
repair is an export event). Swift↔ThinkingCap alignment is a shared-reference descriptive measurement, never evidence of
independent convergence or of a shared recipe.

Labels: **[I]** inspected artifact; **[R]** recomputed here; **[A]** publisher claim; **[T]** third-party measurement;
**[X]** bounded inference; **[U]** undisclosed/unresolved; **[P]** proposal.

## §A Stage A — artifact registry (run before freeze; metadata only)

`ARTIFACT_REGISTRY.json`: pinned revision verification, card metadata, full trees (git blob ids, LFS SHA-256, Xet hashes),
commit histories, SHA-256 of config / generation / tokenizer / processor / template files, indexes, every shard's
safetensors header (length, SHA-256, tensor schema), historical stock weight-file identities, local stock SHA-256
verification, Xet CAS reconstruction plans of every derivative weight file not whole-file identical to stock (and stock
counterparts), and comparison with Temperance's Phase 0 manifests (`CHECKPOINT_LINEAGE.json` @ 0210f4e).

## §B Stage B — correspondence (run before freeze; no derivative payload)

`TENSOR_CORRESPONDENCE.json` maps all 1,466 HF tensors to a logical component (`scripts/anatomy.py`), each subject's
file and absolute byte range, the local GGUF counterpart and its transform, the GDN head map
(GGUF value head j ↔ HF value head 2(j mod 16)+j//16; HF head h reads key head h//2) and MRI join keys
(`qwen4.blk.<L>.gdn.vhead.<GGUF j>`, Cartography IV convention). Derivatives are compared with stock **by HF tensor name
and identical logical coordinates only** (names, shapes and dtypes are identical in all three subjects; stored expert,
head and Engram row order is used; no permutation search, no nearest-neighbour matching). Verification
(`results/stage_b_verification.json`): local stock HF values equal the Cartography GGUF values bitwise under the
declared transforms (value-head permutation, qkv/z and a/b fusion, F32 upcast, converter `+1` on (1+w)-parameterised
norm weights; `ssm_a = −exp(A_log)` within float tolerance), experts and Engram rows on seeded samples; Cartography IV
per-head features recomputed from HF slices equal the cached IV features; HF-derived log10 h0 equals the IV target.

## §C Equality evidence and classification (Stages C, D, H, I)

Per derivative and tensor, every byte is in one of: **proven equal by metadata** (whole-file SHA-256 identity at the same
offset; or Xet chunk identity, `scripts/xet_identity.py` rules A/B on whole-file plans and rule C with each hypothesised
chunk boundary confirmed by a single-byte range reconstruction query, using the stock plan and the plans of the same stock
content registered in the Swift / ThinkingCap repositories), **directly compared** (fetched bytes vs local stock bytes), or
**not inspected**. Classification:

| Class | Rule |
|---|---|
| `crypto_identical` | every byte proven equal by metadata (SHA-256 / Xet) |
| `full_identical` | every byte proven or directly compared; ≥1 byte directly compared; no difference |
| `full_different` | every byte known; ≥1 BF16 element differs |
| `sampled_identical` | some bytes known (proven and/or sampled), none differs, coverage < 100 % (coverage reported) |
| `sampled_different` | ≥1 sampled element differs; not fully known |
| `not_inspected` | no byte proven or compared |
| `correspondence_unresolved` | logical correspondence not established (not expected: identical schemas) |

Unit of difference: BF16 element bit pattern (±0 reported separately). Bytes not shared in Xet plans are never treated as
changed (Stage A positive control: a ThinkingCap shard that is SHA-256-identical to stock is only 19–58 % Xet-provable).
Sampled-identical statements report covered fraction and, per unit, the number of inspected blocks; they are never promoted
to complete equality. A whole-file hash difference never implies that a co-located tensor changed.

## §ACQ Acquisition plan and budget

Hard payload budget **12 GiB** (12,884,901,888 bytes) across both derivatives (and any stock remote read), enforced in
`pa_common.fetch`; metadata (indexes, headers, support files, Xet plans) is accounted separately. Every ranged response
must be HTTP 206 with the exact `Content-Range`, else the transfer is aborted before the body is read. Roster:
`results/acquisition_plan.json` (built from metadata only; roster content SHA-256
`7b07f524dc2f576ce6394b95616f392a2c3870693abc9328b56872c3d6101be6`), executed by `scripts/acquire.py` in order.
Projected bytes (both derivatives): V 0.006 GiB, P 0.052, F1 4.766, F2 0.018, F3 1.830, F4 1.978, F6 ≤ 1.132 — 9.78 GiB
before F5/F7; unproven routed-expert bytes: Swift 15.65 GiB, ThinkingCap 5.85 GiB (cannot be read in full):

1. **V — validation** (16 × 64 KiB windows per identity rule class per derivative, inside Xet-proven tensor bytes):
   must be 100 % byte-identical to stock; any mismatch withdraws Xet-based identity (stop rule; §K).
2. **P — pilot detection sample**: 4 KiB blocks at SHA-256-seeded positions inside unproven bytes: one block per routed
   expert × projection unit (gate rows, up rows, down) for decoder and MTP experts; 64 per Engram table part; 256 each for
   embed/readout; ≤4 per vision tensor (whole gap if ≤64 KiB).
3. **F1** full (unproven bytes only): QSA `q/k/v/o_proj` (10 layers) and GDN `in_proj_qkv`, `in_proj_z`, `out_proj`
   (30 layers) — the 130-tensor roster — both derivatives.
4. **F2** full: GDN `in_proj_a/b`, `A_log`, `dt_bias`, `conv1d`, `norm` (30 layers), both.
5. **F3** full: all other tensors with unproven bytes except routed experts, Engram table parts, vision, embed/readout
   (QSA norms and indexers, routers, shared experts and gates, HC read-norm/mix/inject/final, Engram key/value
   projections, conv, norms, I64 metadata, all MTP non-routed-expert tensors), both.
6. **F5 (adaptive, rule fixed here)**: Engram table parts, MTP routed experts, then decoder routed-expert tensors (by
   layer) in which P found ≥1 differing block: full read of their unproven bytes, Swift then ThinkingCap, while the
   remaining budget exceeds the projected F4 need plus a 0.75 GiB reserve. Unread remainder is reported as the exact
   outstanding acquisition requirement.
7. **H — historical MTP reference** (after F3): the pre-update stock revision `849378c8` differs from the pinned stock
   only in MTP tensors (Stage A: every non-MTP tensor of shards 31–33 is Xet-proven identical between the two stock
   revisions; every MTP tensor 0 %). For every MTP tensor where a derivative differs from the pinned stock, the
   old-stock bytes at the same tensor coordinates are read once (full for non-expert MTP tensors, the pilot / F7 blocks for
   MTP routed experts; ≤ 0.15 GiB) and each derivative MTP tensor is classified against both stock revisions.
8. **F4** full: `embed_tokens`, `lm_head` unproven bytes (budget permitting; else sampled statement from P).
9. **F6** full: unproven bytes of vision tensors with ≥1 differing pilot block (budget permitting); vision tensors with
   no differing pilot block keep the sampled statement.
10. **F7** densification: residual budget minus 0.25 GiB, as 64 KiB blocks round-robin over unproven routed-expert units
   (decoder, then MTP), Swift and ThinkingCap alternating.

Detection statement for sampled units: a 4 KiB block holds 2,048 BF16 elements; if a fraction f of a unit's elements
changed independently of position, one block misses it with probability (1 − f)^2048 (f = 0.1 %: 0.13; f = 1 %: 1e-9).
Clustered (row-/expert-local) changes are detected only if they intersect an inspected block; the inspected fraction per
unit is reported. With N sampled units and no detected difference, the one-sided 95 % bound on the fraction of units carrying
a dense (f ≥ 1 %) change is 1 − 0.05^(1/N).

## §E Stage E — per-tensor delta anatomy (every tensor with both values fully known and ≥1 changed element)

All arithmetic in float64 from exact BF16 values. Identity/support: changed-element count and fraction; sign changes
(sign(W1) ≠ sign(W0), both nonzero); |Δ| and |Δ|/|W0| quantiles (|W0| > 0); BF16 ULP displacement (difference of the
monotone integer encodings) distribution and fraction of ±1-ULP changes. Magnitude: ‖Δ‖F, ‖Δ‖F/‖W0‖F, RMS, max |Δ|, row- and
column-norm quantiles and Gini of ‖Δ‖ rows/columns. Orientation: angle(W0, W1); cos(Δ, W0); parallel coefficient
a = ⟨Δ, W0⟩/‖W0‖² and energy fractions ‖aW0‖²/‖Δ‖², ‖Δ−aW0‖²/‖Δ‖². Spectral (2-D matrices; 3-D expert tensors per expert):
exact SVD (LAPACK gesdd, float64) for ≤ 8192 rows, Gram-eigendecomposition for embed/readout; leading 16 singular values,
stable rank ‖Δ‖F²/σ1², entropy effective rank exp(H(σ/Σσ)), participation ratio (Σσ²)²/Σσ⁴, cumulative energy and
r50/r90/r95. Rounding floor: expected uniform BF16 rounding energy Σ ulp(W1)²/12 relative to ‖Δ‖F². Summaries are reported
tensor-weighted (median over tensors), parameter-weighted (Σ‖Δ‖²/Σ‖W0‖²) and component-normalised (per component), never as a
single importance score.

## §M Concentration atlas (§11)

Per derivative: parameter fractions by class (§C); total measured ‖Δ‖² over fully known tensors; per component: N,
energy share, per-parameter energy ‖Δc‖²/Nc, median and max relative displacement, max |Δ|; depth profile (per layer);
HHI, Gini and effective count (1/HHI) across components and across layers; variation across GDN heads (per value head
‖Δv‖, ‖Δz‖, ‖Δout_cols‖; per key head ‖Δq‖, ‖Δk‖: CV, Gini) and, if any expert changed, across expert indices. Four
separate views: parameter count, update energy, typical relative displacement, maximum/outlier displacement.

## §F Stage F — Swift vs ThinkingCap update alignment

Support threshold (predefined): a tensor qualifies in a derivative if ≥ 1 % of elements and ≥ 1,000 elements changed.
Alignment is computed only where both derivatives qualify; one-sided changes are reported as asymmetries. Per qualified
tensor: cos(ΔS, ΔT); sign agreement on elements changed in both; row-wise and column-wise cosine distributions; top-k
(k = 8, 16, 32) left/right singular-subspace overlap (mean cos² of principal angles) and the first 8 principal angles;
spectral similarity (Spearman of normalised spectra; |r90_S − r90_T|); alignment relative to W0: decomposition of ⟨ΔS, ΔT⟩
into the W0-parallel product a_S a_T ‖W0‖² and the residual cos(ΔS − a_S W0, ΔT − a_T W0); residual cos after projecting out
W0's top-16 left and right singular subspaces; overlap of each Δ's top-16 subspaces with W0's. Layer-wise: Spearman across
layers of relative displacement (per component). Nulls (per tensor): 200 coordinate shuffles of ΔT; 200 row and 200
column permutations of ΔT (computed exactly from the Gram matrices ΔS ΔTᵀ and ΔSᵀ ΔT, so 1,000 draws each are cheap);
coordinate shuffles of ΔT (50 draws; analytic N(·, 1/n) reference reported alongside); 20 matched-norm Gaussian
matrices; 10 spectrum-matched matrices U diag(σT) Vᵀ with Haar orthonormal U, V (seeds 7000+i); requantisation-error
alignment cos(Δq8(W0), Δq4(W0)) and cos(ΔX, Δq) on the §Q roster; W0-parallel expectation as above. A tensor is
"aligned beyond nulls" if |cos| exceeds 4 null-SDs and the maximum |cos| of every draw in each null family **and** the
residual cosine after removing the W0-parallel component keeps the sign and also exceeds 4 null-SDs of every family. Tensors are not independent replicates; across-tensor counts are descriptive.
Expert- or head-level alignment is computed only on identical stored coordinates.

## §LR Low-rank feasibility (§13)

LoRA-target projections (`q/k/v/o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`) with ≥1 changed element: energy captured
by the optimal rank-r truncation, r ∈ {4, 8, 16, 32, 64, 128}; comparisons at each r: random r-dim right (input) and left
(output) subspaces (20 draws), W0's leading r-dim singular subspaces (two-sided P_U Δ P_V and one-sided), and
row-/column-restricted updates (top-r rows / columns by Δ energy). Reconstruction floors: rounding floor (§E) and the
merge floor `‖(bf16(W0 + Δ_r) − W0) − Δ‖²/‖Δ‖²` (rank-r delta merged and rounded to BF16, as a released merged file would be).
Rank-16 trainable-parameter count over the seven target types is recomputed (Kimi: 14,254,080). Statements are geometric
compatibility only: no adapter is generated, loaded or executed; low rank is not evidence of LoRA training.

## §G Stage G — GDN temporal co-adaptation after post-training

Instruments are Cartography IV's frozen, precision-robust conventional definitions: `aug` = conv_nonzf (36/role, the
exact-zero feature excluded) + geo (22/role + 15 cross), roles q, k, v, z; target log10 h0, h0 = ln2/(exp(A_log)·
softplus(dt_bias)); head order and pairing as Cartography IV.
- **G1** per-head h0 from each derivative's own A_log/dt_bias; byte equality of A_log, dt_bias per head; Δlog10 h0.
- **G2** geometry change per head: relative Frobenius displacement and angle of v_h, z_h, q_g, k_g; Δ stable rank, Δ
  spectral anisotropy (spec_aniso_log_l1_over_median), Δ input-column correlation concentration (colcorr_top_share), Δ row-norm
  variability (rowenergy_gini); v and z reported separately.
- **G3 (registered primary)** frozen stock predictor without refit: for each outer fold g = layer mod 5, the Cartography IV
  ridge pipeline (`features.fit_predict`, train-only standardisation, PCA-16 blocks, inner grouped α) is fit on **stock**
  heads of training layers and applied to stock and derivative heads of the held layers. Statistic: Δρ = mean within-layer
  Spearman(y_D, ŷ_D) − mean within-layer Spearman(y_S, ŷ_S), paired by layer, 2,000-draw layer bootstrap (seed 801/802).
  Outcome D (weakens) if the 95 % CI is below 0, E (strengthens) if above, else "no detectable change at this resolution".
  Also: pooled R² change, stock-trained all-layer frozen model applied to the derivative (Δprediction per head, in units of
  the stock out-of-fold residual SD), residual change.
- **G4** within-derivative held-layer refit (same pipeline) — descriptive.
- **G5** shared-q/k matched pairs (GGUF j and j+16): Spearman of (y_a − y_b) vs (ŷ_a − ŷ_b), stock vs derivative, layer bootstrap.
- **G6** geometry change vs original and released timescale (see §TS).
- Outcome classes A–C from exact equality: temporal parameters unchanged ⇔ A_log and dt_bias bitwise identical for all
  960 heads; geometry unchanged ⇔ q/k/v/z rows bitwise identical. These are static descriptions only.

## §TS Timescale-dependent adaptation (§15), registered family

Per derivative, five comparisons against stock log10 h0 (per value head, 960 heads): T1 relative v displacement; T2 relative
z displacement; T3 relative GDN output displacement (out_proj column block of the head); T4 Δ stable rank of v; T5 Δ
colcorr_top_share of v. Metrics T1–T3 are first residualised within layer on log stock Frobenius norm of the same matrix
(OLS per layer). Statistic: mean over layers of within-layer Spearman; null: 5,000 within-layer permutations of the metric
(seed 901 + index); 2,000-draw layer bootstrap CI. Holm across the 10 tests (2 derivatives × 5). Pair version: across the
480 shared-q/k pairs, Spearman of metric difference vs log10 h0 difference (descriptive). A comparison is undefined if the
metric is identically zero (unchanged) for the derivative. No semantic labels for short- or long-lived heads.

## §H Stage H — Engram preservation; §I hyper-connections and expert machinery

Engram: table parts (classification §C), I64 addressing metadata (byte equality; config `ngram_size`, `heads_per_ngram`,
`split_ngram_parts`, `ngram_vocab_size_base`, `ple_layer_ids` from SHA-256-identical config), key/value projections, conv,
norms. Static parameter identity only; no statement about utilisation. HC: read-side norm, mixed-input formation
(input_mix down/up), write/injection, final reduction (hyper_connection_mixer), per layer and side. MoE: routed experts,
shared experts, routers, shared-expert gates. Unchanged routers/experts do not imply unchanged recruitment.

## §Q Quantisation and export controls (§18)

Roster: GDN layers {0, 13, 26} (`in_proj_qkv`, `in_proj_z`, `out_proj`), QSA layers {3, 19, 35} (`q/k/v/o_proj`): 21
tensors × 3 subjects, plus the stock UD-Q4_K_M local file where present. Plain matched requantisation (pinned ggml
`ggml_quantize_chunk`, no imatrix; `external_checkpoint/scripts/xc_common.py`), types Q8_0 and Q4_K, identical tensor
semantics for all subjects. Per tensor and type: ‖Δlearned‖/‖Δquant‖ (Δquant = Q(W_stock) − W_stock); cos(Δlearned,
Δquant); Δdelivered = Q(W_rel) − Q(W_stock): projection retention ⟨Δdelivered, Δlearned⟩/‖Δlearned‖², distortion
‖Δdelivered − Δlearned‖²/‖Δlearned‖², retention of each of the top-16 singular directions u_iᵀΔdelivered v_i/σ_i; equalisation:
fraction of BF16-changed elements with Q(W_rel) = Q(W_stock). Stock UD-Q4_K_M error ‖Δ_UD‖ as a reference magnitude only
(commercial allocation; not an isolated precision experiment). No quantised checkpoint is generated.

## §T Theta policy

Theta is not used. No unresolved GDN question in this protocol requires it; conventional coordinate-aligned measurements
are primary. Theta-3B is not downloaded.

## §S Stopping rules (§25)

Stop or narrow (and record in §K) if: a pinned revision cannot be verified; tensor correspondence is ambiguous; the Xet
validation fails; a derivative delta is indistinguishable from the rounding floor (then only identity statements are made);
expert/head order cannot be established; the budget prevents a defensible conclusion (then report the exact remaining
requirement); apparent alignment is explained by the W0-parallel expectation; any analysis would need inference or
intervention.

## §R Resources

CPU only (`CUDA_VISIBLE_DEVICES=''`), BLAS threads ≤ 16, bounded download concurrency (≤ 16), ionice-idle local hashing.
Soft compute budget 2 CPU wall-clock hours after retrieval. Every result records wall/CPU time, peak RSS, remote bytes.

## §K Deviations and notes (append-only after freeze)

**K1 (2026-12-12, after phase H, before any Stage E–G analysis).** Phase H found every ThinkingCap MTP tensor that differs
from the pinned stock to be bitwise identical to the pre-update stock revision `849378c8` (all non-expert MTP tensors in
full; MTP routed experts on every pilot block). Such tensors are classified `full_different` (or `sampled_different`)
against the pinned stock as the protocol requires, carry `equals_stock_849378c8` and a `stock_revision_difference`
lineage label, and are **excluded from the learned-delta anatomy (§E, §M), alignment (§F) and low-rank (§LR) summaries**,
which describe released learned changes. This is an analysis-scope clarification of §ACQ 7 ("each derivative MTP tensor is
classified against both stock revisions"); no registered statistic changes.

**K2.** §LR: BF16 rounding of the merged rank-r reconstruction goes float64 → float32 → BF16 (round-to-nearest-even at
each step); double rounding can differ from direct float64 → BF16 rounding only at exact float32 ties, a negligible effect on
the reported merge floors.

**K3.** §F spectrum-matched null draws use the top min(r99, 256) singular values of ΔT (rescaled to the retained energy), as
implemented in `stage_f_alignment.py`; the retained rank and energy are reported per tensor.

**K4 (F7 restart).** F7 was stopped after 1,523 blocks because the per-request budget check re-parsed the whole fetch
ledger under the budget lock (≈7 requests/s). The check now keeps a running in-process total seeded once from the ledger
(acquisitions run serially, one process at a time). F7 was restarted with the same rule; its block choice is deterministic
given the ledger state, so the restarted run's picks differ from an uninterrupted run only in which residual blocks were
drawn. Every fetched block is in the ledger; the budget statement is unaffected.

**K5 (Stage F execution and null counts).** §F lists "200 coordinate shuffles" and, in the same paragraph, "coordinate
shuffles of ΔT (50 draws; analytic N(·, 1/n) reference reported alongside)"; the implementation used 50 draws plus the
analytic reference, and 1,000 row and 1,000 column permutations (exact via Gram matrices). Tensors were analysed in a
4-process pool (4 BLAS threads each); every random draw is seeded from the tensor name, so results do not depend on order.
The registered requantisation-error references cos(Δq8(W0), Δq4(W0)) and cos(ΔX, Δq) were computed in Stage Q on the §Q
roster (`quant_controls.json`) and are reported in REPORT §8; they are not part of the per-tensor "aligned beyond nulls" rule.

**K6 (resource recording).** The resource recorder reads RUSAGE_SELF for peak RSS; the peak RSS of Stage F's pool workers
is therefore not recorded (their CPU time is, as children CPU). Peak RSS of all stages counts file-backed pages of the
memory-mapped read-only local stock/GGUF files.

**K7 (Stage F restart).** The first, serial Stage F run was stopped after a few minutes (before writing any result) and
rerun with the process pool of K5. No output of the stopped run was used.
