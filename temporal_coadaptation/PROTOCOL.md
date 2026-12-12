# Cartography IV — Computational–temporal co-adaptation in Gated DeltaNet heads: frozen protocol

Frozen on 2026-12-12, before any Stage A–G statistic was computed. Every result file records this file's SHA-256 (`protocol_sha256_at_run`). Later changes are listed in §K with their reasons; none is applied silently.

## 0. What was known when this was frozen

- **Known (Cartography III, Qwen4 only).**
  - P3 strict (q, k, v, z; Theta-200M paired windows): held-layer R² was 0.202 for conventional, 0.207 for Theta, 0.215 for conventional + random projection, and 0.271 for conventional + Theta.
  - The Theta increment over conventional was +0.069 (500 unrestricted permutations, p = 0.002). Theta-1B gave +0.037.
  - In single-role ablation (A2 F1), v +0.059 and z +0.047 were "redundant carriers"; q and k were ≈ 0.
  - Within-precision fits survived Q8_0 and Q4_K. The registered BF16→stock-q4 transfer failed (R² −3.55) because of the exact-zero feature `near_zero_frac`.
  - Between-layer share of log10 h0 variance: 0.060 (Cartography II).
- **Done before freezing** (architecture verification and cost only; no association between features and targets was computed):
  - Read the Qwen3-Next config, safetensors index and shard headers by pinned range reads (§D).
  - Read the pinned llama.cpp sources (`f7c9e791`): `src/models/qwen3next.cpp` (sha256 `c97d33b4…`), `src/models/qwen4exp.cpp` (`c0fef68f…`), `conversion/qwen.py` (`873c18f7…`).
  - Read the Theta LAPE store for exposure (§2).
  - Pilot: Qwen4 layer 0, conditions I and Z (96 windows each; 0.42 and 0.44 s per window at 16 threads), plus static features of layer 0. Recomputed conventional features equal the Cartography III cache bit for bit.
  - No Qwen3-Next weight, A_log or dt_bias was read.
- **Frozen code.** `scripts/geometry.py` (Stage C families), sha256 `09d1150a76f6612ec0baa05fabcb80846f7778d64d2e4890b70a7c8096b2a794`. `scripts/tc_data.py` defines the encoding conditions, the head conventions and the feature assembly.

## 1. Instrument and shared methods (fixed throughout)

- **Instrument.** Theta-200M as pinned in Cartography III: CPU fp32, deterministic posterior mean, batch 1, 2048-token windows.
  - The LAPE string for q, k, v and z is the Cartography III rule `model.layers.<N0>.self_attn.v_proj.weight, shape: (128, 2048)`.
  - That rule is shape-exact for both subjects, because every per-head slice is 128 × 2048 in both.
- **Target.** log10 static half-life `h0 = ln 2 / (exp(A_log) · softplus(dt_bias))` tokens at alpha = 0, per value head.
  - It is recomputed from each subject's own parameters, never imported.
  - Features never include A_log/ssm_a, dt_bias, the alpha/beta projections, conv1d, the norm or the output projection.
- **Head convention.** Key head g, position in group i ∈ {0, 1}, HF value head h = 2g + i.
  - The two value heads that share q/k are (g, 0) and (g, 1).
  - Native maps: Qwen4 GGUF value head j → g = j mod 16, i = j div 16. Qwen3-Next value head h → g = h div 2, i = h mod 2.
- **Prediction model** (Cartography III toolkit, unchanged):
  - Ridge with alpha ∈ {0.1, 1, 10, 100, 1000}, chosen by inner grouped CV with layer groups (≤ 5 folds, seed 0).
  - Each feature block is standardized and PCA-reduced to ≤ 16 components on training rows only.
  - Outer CV holds out layers: fold = block index mod 5.
- **Independent support** is the number of layers (30 for Qwen4, 36 for Qwen3-Next) and subject checkpoints (2). It is not the number of heads, pairs or tokens.
- **Nulls.**
  - **N1 (Cartography III).** Added-block rows are permuted across all units. Reported only for comparability.
  - **N2 (registered here for increments).** Added-block rows are permuted *within layer*, with a full refit each time, inner CV included. This conditions on the layer composition of the added block.
  - **N3 (single-block association).** Targets are permuted within layer, with a full refit. The statistic is the pooled within-layer Spearman correlation of out-of-fold predictions after per-layer centring.
  - **N4 (frozen transfer, no refit).** Targets are permuted within layer, 10,000 draws.
  - **Pairs.** Difference rows are permuted within layer.
  - Permutation counts are 500 for registered tests and 200 for prespecified secondary tests.
  - A p-value at the floor 1/(n+1) is reported as "≤ floor", not as extraordinary certainty. Effect sizes and intervals are primary.
- **Intervals.** Paired layer bootstrap: 2000 draws, seed 0, resampling whole layers.
- **Multiplicity.** Holm correction within each registered family (§H). Everything not listed in §H is descriptive or exploratory and labelled so.
- **Feature sets.**
  - **conv:** Cartography III conventional block, 37 features per role, including `near_zero_frac`.
  - **conv_nonzf:** the same without `near_zero_frac`.
  - **geo:** §C families, 22 per role plus 15 cross-projection features.
  - **aug:** two blocks, [conv_nonzf, geo].
  - **θ:** pooled Theta latents, 128 per role, as one block.
  - **rp:** Cartography III matched random projection (seed 7). **rp_s:** independent projections with seeds 101–105.
  - **depth:** block index. Frozen transfer uses relative depth (block / number of blocks).
  - **hidx:** one-hot of HF value head h (32). **gidx:** one-hot of key head g (16).

## 2. Subjects

- **Qwen4-35B-A3B.**
  - Read through the Cartography III read-only GGUF adapter: BF16 GGUF; stock UD-Q4_K_M, whose GDN tensors are Q8_0; plain requants `rq_<T>`.
  - 30 GDN layers × 32 value heads = 960 heads.
  - The GDN output is `RMSNorm(o)·w ⊙ sigmoid(z)`. This is the sigmoid output gate recorded in `qwen4exp.cpp`.
- **Qwen3-Next-80B-A3B-Instruct** (`Qwen/Qwen3-Next-80B-A3B-Instruct` @ `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`, Apache-2.0, BF16 safetensors) is the selected second subject.
  - **Size.** 48 blocks, of which 36 are GDN blocks ((b+1) mod 4 ≠ 0), giving 1152 value heads.
  - **Geometry.** Hidden size 2048, 16 key heads, 32 value heads, head dimensions 128/128, conv kernel 4. Every per-head q/k/v/z slice is 128 × 2048, as in Qwen4.
  - **Head sharing.** Value head h reads key head h div 2 (native repeat-interleave in `qwen3next.cpp`). The sharing ratio is 2:1, as in Qwen4.
  - **Recurrence.** The same gated delta rule (`delta-net-base.cpp` via `build_recurrent_attn`):
    - L2-normalized q and k after conv1d + SiLU;
    - `g = softplus(a + dt_bias) · (−exp(A_log))`, `beta = sigmoid(b)`.
    - Output: `RMSNorm(o)·w ⊙ silu(z)`.
  - **Semantic difference.** The z gate is silu in Qwen3-Next and sigmoid in Qwen4. Identical tensor shapes do not imply identical z semantics, so every frozen transfer is also reported without z (§F).
  - **Layout.** `in_proj_qkvz` (12288 × 2048) is 16 groups of 768 rows, [q 128 | k 128 | v 2×128 | z 2×128]. `in_proj_ba` (64 × 2048) is 16 groups of [b 2 | a 2]. A_log and dt_bias are indexed by h (BF16 in the release).
- **Why this subject.**
  - It has the same GDN projection geometry and sharing topology, so frozen transfer needs no padding or truncation.
  - It has 36 recurrent layers for held-layer evaluation.
  - It has a different tokenizer (vocabulary 151,936 vs 248,320) and expert count (512 vs 256), so it is a separate pretraining run, released (2025-09) before Qwen4. Same lab and recipe family: this is a related lineage, not an unrelated one.
  - Lineage is checked directly in §D (row alignment of corresponding GDN tensors).
- **Not selected.**
  - **Qwen3.5-35B-A3B.** Identical geometry and the same vocabulary as Qwen4, so it is a possible ancestor. Its lineage is checked in §D with one 16 MiB tensor, as a diagnostic only.
  - **Qwen3.8-Flash-Next.** `qwen4_exp` architecture, hidden 2560, 48 value heads (3:1 sharing), so transfer would need re-geometry.
  - **Qwen3.8-27B and Qwen3.5-9B.** Dense hidden sizes 5120 and 4096.
  - **Qwen3.8-1.0B-A0.6B.** Third-party and 6 GDN layers.
  - **The local Vivisection variants.** Edited Qwen4 weights.
- **Theta exposure.** The LAPE store contains no tensor with either subject's exact GDN name and shape.
  - It does contain Qwen3.5-family GDN tensors (in_proj_qkv (6144 | 8192, d), d ∈ {1024, 2048, 2560}) and a small Qwen3-Next-architecture model (in_proj_qkvz (6144, 1024)).
  - Theta's training distribution therefore probably included architectural relatives of both subjects, but neither subject itself.
  - Theta-200M is the same instrument for both subjects, so its training data is reused in both measurements.

## A. Stage A — independent projection encoding (Qwen4, BF16, 960 heads)

- **Conditions** (`tc_data.py`):
  - **P:** paired, Cartography III cache.
  - **I:** each role tensor alone; its window holds 1024 real tokens and 1024 native padding tokens, which continue the row coordinate at col 0.
  - **Z:** the role tensor plus an all-zero 128 × 2048 neighbour with the same LAPE string. Positions and metadata match the native pairing; only the content is absent. This controls padding geometry.
  - **S:** swapped neighbour, `[v_h, z_{(h+1) mod 32}]` and `[q_g, k_{(g+1) mod 16}]` within the layer, using native indices (Qwen4 GGUF j).
  - Each condition encodes every q, k, v and z of all 30 layers. I and Z take 2880 windows each; S takes 1440.
- **Reproducibility.** Layers 8 and 24 are re-encoded in condition I and must be bit-identical (stop rule S2).
- **A-D displacement.** ‖θ_r^c − θ_r^P‖ / D_between(r, layer), where D_between is the median pairwise distance of the layer's role-r latents under P.
  - Reported per role and condition: median, q90, max.
  - Below 0.5 is small relative to head differences (the Cartography III threshold).
- **A-R single-role prediction.** ΔR² = R²(conv + θ_r^c) − R²(conv) for every role and condition, with layer-bootstrap CIs.
- **Registered family A** (N2, 500 permutations each, Holm over 3):
  - **A1:** θ_v^I over conv.
  - **A2:** θ_z^I over conv.
  - **A3:** [θ_q^I, θ_k^I, θ_v^I, θ_z^I] over conv.
- **Readings.**
  - **Q1/Q2.** Independent v (or z) encoding *preserves* the signal if its A-test passes and its ΔR² is at least half its paired value. It *partially preserves* it if the test passes and the ratio is below 0.5. It *does not preserve* it if the test fails.
  - **A3 preservation.** The combined signal is preserved if A3 passes and ΔR²(A3) ≥ 0.5 × ΔR²(P strict).
- **Shared-window conditioning** (§17 Q3), for r ∈ {v, z}:
  - c_r = 1 − ΔR²_I(r) / ΔR²_P(r), with the Z analogue, and layer-bootstrap CIs.
  - **Leakage under S.** For the v slot, the neighbour is the head whose z shares the window, and its target is centred within layer (ỹ). The measure is R²(ỹ_nbr ~ θ_v^S) − R²(ỹ_nbr ~ θ_v^P), single Theta block, held-layer CV, paired layer-bootstrap CI. The z slot is treated the same way.
  - Own-target retention is ΔR²(conv + θ_r^S) vs ΔR²(conv + θ_r^P).
  - A pooled latent is attributed to "its" matrix only when the S leakage CI includes 0 and S/Z displacements are small.

## B. Stage B — shared-q/k matched pairs (Qwen4 primary; Qwen3-Next secondary in E)

- **Pairs.** {(g, 0), (g, 1)} under the native map. Qwen4 GGUF pairs are (j, j+16), not adjacent heads. That gives 480 pairs for Qwen4 and 576 for Qwen3-Next.
- **Differences** Δ = x(i=0) − x(i=1), value side only:
  - Δconv_vside: conv_nonzf of v and z (72);
  - Δgeo_vside: geo of v and z (44) plus 5 v–z cross features (49);
  - Δθ_vside: P latents of v and z (256);
  - Δrp_vside.
- **Antisymmetric model.** Training rows enter in both orientations (Δ, −Δ), so the fitted map is odd and its intercept is 0. Held-layer CV is as in §1. Out-of-fold predictions are made on the native orientation.
- **Statistics.**
  - Pooled out-of-fold Spearman(Δŷ, Δy).
  - R²_Δ against the zero predictor.
  - Sign agreement.
  - Layer-bootstrap CIs.
- **Registered family B1** (pairs null, 500 permutations, Holm over 2):
  - **B1a:** Δaug_vside = [Δconv_vside, Δgeo_vside].
  - **B1b:** Δθ_vside.
  - **Reading.** "Within-pair value-side differences predict within-pair timescale differences" if a test passes and its Spearman CI excludes 0.
- **B2 (secondary).** [Δaug_vside, Δθ_vside] vs Δaug_vside, paired bootstrap.
- **B3 (systematic ordering).** Per-layer mean of y(i=0) − y(i=1): Wilcoxon signed-rank and sign test over layers, plus a layer-bootstrap CI.
- **B4 (head index).** Held-layer R² of hidx, gidx and i alone. Also R²(conv + θ + hidx) − R²(conv + hidx).
- **Registered B5 (channel ordering).**
  - The test is the condition R increment: θ^R over conv, N2, 500 permutations.
  - Also reported: ΔR²(θ^R) vs ΔR²(θ^P), paired layer bootstrap; and R/P displacement.
  - Condition R is P geometry after independent seeded function-preserving permutations of each head's value channels (v and z rows jointly) and each key head's key channels (q and k rows jointly).
  - **Reading.** Systematic channel ordering explains the signal if B5 fails, or ΔR²(θ^R) < 0.5 ΔR²(θ^P) with the paired CI of the drop excluding 0.

## C. Stage C — stronger conventional baselines (Qwen4 primary; Qwen3-Next in E)

- **Families** (`geometry.py`, frozen; invariant to function-preserving joint channel permutations):
  - Gram-spectrum tail and anisotropy;
  - effective dimensionality;
  - row (output-channel) correlation structure;
  - column (input-coordinate) correlation structure;
  - coordinate-aligned energy and leverage concentration;
  - precision-robust central mass (Gaussian-kernel density at 0, bandwidth 0.5 and 1.0 sd);
  - cross-projection principal-subspace overlap (v–z, q–k, v–k, z–k, v–q, z–q);
  - Frobenius cross-alignment;
  - per-channel v–z and q–k cosines.
- **Exact zeros.** `exact_zero_frac` (and Cartography III's `near_zero_frac`) are never in aug. They are reported as labelled numerical diagnostics.
- **Comparison sets** (identical fitting): conv; aug; θ; aug+θ; aug+rp and aug+rp_s for each of the 6 seeds. Also reported: depth, hidx, conv+θ.
- **C1 (descriptive).** R², Spearman, within-layer Spearman and layer-bootstrap CIs. ΔR²(aug − conv) with a paired CI.
- **Registered C2.** ΔR²(aug+θ − aug), N2 with 500 permutations; N1 also reported. The six random controls ΔR²(aug + rp_s − aug) each get N2 with 200 permutations.
- **Reading.**
  - *Theta retains incremental value over the stronger baseline* only if all three hold:
    - C2 p < 0.05;
    - its layer-bootstrap CI excludes 0;
    - ΔR²(θ) exceeds every random-control ΔR².
  - Otherwise *stronger conventional features account for the increment*. This triggers stop rule S4 (narrowing), not a stop of E/F.
- **Registered R12 (§12 re-analysis).** Cartography III's P3 strict increment (θ over conv), re-tested under N2. The original N1 result is preserved and reported alongside it.

## D. Stage D — second-subject selection and verification

- **Bytes.** Pinned range reads of `in_proj_qkvz`, `in_proj_ba`, `A_log` and `dt_bias` of the 36 GDN layers only: 1.70 GiB of a ~160 GB checkpoint.
  - The hard budget is 2.0 GiB (`q3n_source.BYTE_BUDGET`).
  - No model code is downloaded or run, and no full shard is fetched.
  - Every range is logged with its sha256. Per-tensor sha256 is reported.
- **Checks.**
  1. The index-array layout implied by the HF reshape (`view(16, 768)` split [128, 128, 256, 256]) and by the pinned converter (`_split_qkvz`) equals the slicing in `q3n_source.py`. Same for `in_proj_ba`.
  2. Native sharing: value head h reads key head h div 2.
  3. Dtypes and shapes as in §2. A_log and dt_bias are finite. Exp(A_log) and softplus(dt_bias) are positive.
  4. Lineage vs Qwen4:
     - for corresponding GDN blocks (GDN ordinal and HF head order), the median over rows of the best |cosine| between a Qwen4 z/v row and any row of the other model's same-role tensor;
     - flat cosine;
     - a random-matrix reference value.
     - Descendant if the median best-|cos| > 0.5; independent initialization if it is ≤ 3× the random reference.
  5. The same for Qwen3.5-35B-A3B layer-0 `in_proj_z` (16 MiB), as a diagnostic only.
- **Stop rule S1.** If any of checks 1–3 fails, stop Stages E–G for Qwen3-Next and report it unavailable.

## E. Stage E — within-checkpoint replication (Qwen3-Next, BF16, 1152 heads)

- Same CV, features, Theta geometry and LAPE rule as Qwen4. Outer fold = block mod 5.
- **Comparators.** depth, hidx, gidx, conv, rp, rp_s, conv+θ, aug+rp_s.
- **Registered family E1** (Holm over 2). Within-layer association (N3, 500 permutations) of:
  - **E1a:** aug (conventional only);
  - **E1b:** aug+θ (all strict features).
  - The relationship *replicates* if either passes Holm and its held-layer R² has a layer-bootstrap CI lower bound > 0.
- **Registered E2.** ΔR²(aug+θ − aug), N2, 500 permutations. This is the separate question of Theta utility.
- **Secondary.**
  - Stage B on Qwen3-Next: B1a/B1b statistics with 200 permutations, plus B3.
  - Single-role ΔR² over conv with P latents, for comparison with Cartography III F1.
  - R², Spearman, within-layer Spearman (median over layers and pooled) for all sets.

## F. Stage F — frozen cross-checkpoint transfer (Qwen4 → Qwen3-Next)

- **Fitting.** Each predictor is fitted once on all 960 Qwen4 heads (BF16):
  - standardization and PCA on Qwen4 rows;
  - alpha by inner grouped CV over Qwen4 layers;
  - coefficients saved (`results/stage_f_frozen_models.npz`).
- **Application.** Applied unchanged to all 1152 Qwen3-Next heads. Qwen3-Next targets are never used for standardization.
- **Frozen elements.** Feature extraction, LAPE convention, orientation, window geometry, normalization, PCA, coefficients, target units (log10 tokens) and the prediction procedure.
- **Sets.** rel-depth, conv, aug, θ, rp, conv+θ, aug+θ, aug+rp_s (6). z-excluded (q, k, v) versions of aug, θ and aug+θ are prespecified sensitivity analyses.
- **Registered family F1** (Holm over 2): frozen aug (**F1a**) and aug+θ (**F1b**).
  - The statistic is the pooled within-layer Spearman (N4, 10,000 draws) with a layer-bootstrap CI.
  - *Transfers in ranking* if it passes Holm and its CI excludes 0.
- **Descriptive measures.**
  - Overall Spearman (CI).
  - Absolute R² with no recalibration.
  - Calibration: mean bias, and the slope and intercept of y on ŷ.
  - Per-layer and per-head error (exported).
  - Theta's increment in transfer: Δ within-layer Spearman and ΔR² of aug+θ vs aug, paired CI.
  - Random-projection transfer.
- **F-recal (separately labelled; not zero-shot).** An affine map ŷ → y fitted on Qwen3-Next training layers by held-layer CV, then R².
- **Unavailability.** If §D finds incompatible dimensions or topology, F is reported unavailable. No padding or truncation is ever used.

## G. Stage G — numerical robustness (prospective)

- **Rosters.**
  - Qwen4: all 30 GDN layers in BF16, stock q4 (Q8_0 GDN) and rq_Q4_K. Theta P latents for all three exist from Cartography III.
  - Qwen3-Next: a common roster of 12 GDN layers (every third GDN layer, `GDN_LAYERS[::3]`) in BF16, rq_Q8_0 and rq_Q4_K, with Theta P encodes of both requants (1152 windows). This is skipped under S4.
- **G1 within precision.** R² of aug and aug+θ. θ over aug increment with N2 and 200 permutations.
- **G2 frozen cross-precision transfer within checkpoint** (the Cartography III A2 scheme). Each fold is trained on BF16 features of its training layers and predicts held-out layers from quantized features. Reported: R², and loss vs the BF16 reference with a paired CI. Sets: aug, aug+θ, and, for Qwen4 only, the Cartography III conv+θ for reference.
- **Registered G3 (Qwen4, BF16 → stock q4).** Removing exact-zero statistics *prospectively prevents* the transfer failure if the aug+θ transfer loss is < 0.034 (the A2 threshold, half of 0.069) and the aug transfer loss is < 0.034.
  - The A2 F2c registered failure is preserved and is not "corrected".
- Exact-zero fractions per precision are reported as numerical diagnostics.
- Quantization is never mixed with checkpoint differences: no cross-checkpoint transfer from or to a quantized subject.

## H. Registered tests and statistical discipline

| Family | Tests | Correction |
|---|---|---|
| A | A1 (θ_v^I), A2 (θ_z^I), A3 (all roles, I) | Holm over 3 |
| B1 | B1a (Δaug_vside), B1b (Δθ_vside) | Holm over 2 |
| B5 | θ^R over conv | single |
| C2 | θ over aug | single |
| R12 | Cartography III P3 strict under N2 | single (re-analysis) |
| E1 | E1a aug, E1b aug+θ | Holm over 2 |
| E2 | θ over aug (Qwen3-Next) | single |
| F1 | F1a aug, F1b aug+θ (frozen) | Holm over 2 |
| G3 | transfer-loss rule | decision rule, no p |

Everything else is descriptive (prespecified) or exploratory (labelled). The dependencies handled are:
- shared q/k between the two heads of a pair: pair analyses use within-pair differences, and nulls permute within layer;
- multiple heads per layer: layer-level bootstrap and within-layer nulls;
- multiple projections per head: roles are concatenated, never counted as separate units;
- repeated quantization variants: reported separately, never pooled;
- shared ancestry and reused Theta training data: §2 and §D, reported as limits.

## I. Stop and narrowing rules

- **S1.** Qwen3-Next weights unavailable, or layout and semantics unverifiable (§D): stop E–G for it.
- **S2.** Independent encodes are not bit-reproducible, or the median I-condition displacement is > 1.0 D_between for v and z: report Stage A as instrument-unstable. No role attribution is then made.
- **S3.** R12 fails under N2: the Cartography III increment is reported as not robust to dependent observations. All Theta increment claims are then labelled unsupported. E/F continue because they address the architecture question.
- **S4.** C2 fails: narrow. Skip the Qwen3-Next Theta re-encodes in G. Keep Theta only where it is already computed.
- **S5.** Frozen transfer incompatible: report F unavailable.
- **S6.** No feature, hyperparameter or encoding search beyond §A–§G. Negative results are reported as such.

## J. Resources

- CPU only, `WSA_THREADS` = 16, at most two concurrent jobs, no GPU.
- Estimated about 9,800 Theta windows at about 0.43 s each, roughly 70 min of encode, plus static features and permutations: about 2.5 CPU-hours in total.
- Network: ≤ 1.70 GiB Qwen3-Next tensors plus 16 MiB of Qwen3.5 lineage tensor, under a 2.0 GiB hard cap.
- Disk: about 2 GiB, in `external/` (git-ignored).
- Every result appends wall, CPU, pool-worker CPU and peak RSS to `results/resources.jsonl`.

## K. Deviations

(Empty at freezing.)

### Deviations logged after freezing (append-only; the first 22,664 bytes of this file are the frozen text, sha256 735d0f9c…)

- **D1 (software, no numerical effect).** `q3n_source.tensor`: the `lru_cache` size went from 64 to 6, to bound RAM. A Qwen3-Next qkvz tensor is about 100 MB in f32. Values are unchanged.
- **D2 (software, no numerical effect).** Cartography III / external_checkpoint modules insert `engram_census/scripts` at the front of `sys.path`, and that directory has an unrelated `geometry.py`. The first Qwen4 static-feature run failed with `AttributeError` (log kept: `results/logs/job4_qwen4_static_failed_import.log`). Fix: `tc_common.py` (not frozen) imports this phase's `geometry.py` before any such import and asserts its path. The frozen `geometry.py`/`tc_data.py`/`tc_stats.py` are unchanged. A wrong module can only raise, never silently compute: none of this phase's names exist in the engram module. Results computed before the fix all ran to completion, so they used the correct module.
- **D3 (transparency).** After freezing, and before any registered test ran, a software dry run fitted the non-Theta descriptive sets (depth, conv, aug, rp) on Qwen3-Next to check assembly and shapes. It found R² 0.003 / 0.311 / 0.453 / 0.161. No registered test, feature set, hyperparameter or reading rule was changed afterwards.
- **D4 (output only).** Stage B and C scripts also write per-pair / per-head out-of-fold predictions (`pairs` in the Stage B JSON, `results/stage_c_heads.json`) for the MRI export. No analysis changed.
- **D5 (descriptive output only).** In the first Stage F run, the descriptive N4 p-value for a predictor that is constant within layer (relative depth) was a meaningless floor value: the observed statistic is NaN. `stage_f_transfer.py` now reports N4 as undefined for such predictors and re-ran. Registered F1 numbers are identical, with the same seeds.
- **Note (exploratory addition, not a deviation).** `scripts/stage_x_exploratory.py` partitions the frozen aug set into prespecified role and family groups. It reports within-checkpoint and frozen-transfer ranking with no p-values and no predictor selection, and is labelled exploratory everywhere.
- **D6 (software, no numerical effect).** The first Stage G run raised `KeyError: 'theta_P'` before writing any output. `blocks()` built the Theta sets eagerly, but under S4 the Qwen3-Next roster has none. The function now builds sets lazily, and the whole stage re-ran with the same seeds (log kept: `results/logs/stage_g_failed_keyerror.log`).
- **Note (git base).** The branch was first created from the local `weightspace-atlas` at 77c2a78. That commit is one behind `origin/weightspace-atlas` (2e1eb5b), and the two differ only by two lines of `weightspace_atlas/HANDOFF.md`. The branch was fast-forwarded to 2e1eb5b during Stage G. Result provenance before that point records `git_head` 77c2a78. No computational input differs.
