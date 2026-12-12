# Cartography IV — Learned computational–temporal co-adaptation in recurrent networks: report

Branch `temporal-coadaptation`, from `weightspace-atlas` @ 2e1eb5b. CPU only, read-only.

- Protocol: `PROTOCOL.md`, frozen at sha256 `735d0f9c…` before any registered test ran. Deviations D1–D6 are
  appended in §K, and the frozen prefix still verifies.
- Every number below comes from a JSON file in `results/`, and each file carries its provenance.
- The registered tests are listed in PROTOCOL §H. Everything else is labelled *descriptive* (prespecified)
  or *exploratory*.
- p-values at the permutation floor (1/(n_perm+1)) are flagged. They mean "no permutation reached the
  observed value", not certainty.

## 0. Summary

- **The relationship is real, replicates and transfers. It lives mostly in conventional geometry of the
  value projection.**
  - In Qwen4 and in Qwen3-Next, a separately pretrained and independently initialized checkpoint, each
    recurrent value head's static half-life can be ranked within its layer from prespecified geometry of its
    own input projections.
  - Within-layer Spearman: 0.52 (Qwen4) and 0.71 (Qwen3-Next). Registered E1 passes.
  - It holds between the two value heads that share one q/k head: 0.63 and 0.79 (registered B1 passes).
  - A Qwen4-fitted predictor, frozen, ranks Qwen3-Next heads at 0.57, positive in all 36 layers
    (registered F1 passes). Absolute calibration is partial (R² 0.25).
  - It survives Q8_0 and Q4_K quantization in both models (registered G3 passes).
- **Theta is not needed to see it, and adds little that transfers.**
  - Over the stronger conventional set, Theta's Qwen4 increment is +0.045 with a layer CI that includes 0.
    One random projection of the same raw tokens adds +0.050 (registered C2 fails; S4).
  - On Qwen3-Next, Theta adds +0.081 [0.043, 0.127], about 0.02 more than the best random view.
  - Adding Theta *degrades* frozen transfer: −0.08 within-layer Spearman.
  - The Cartography III increment (+0.069) does survive the dependence-respecting N2 null (R12; S3 not
    triggered). Its layer CI [−0.007, 0.136] shows how uneven it is across layers.
- **Role attribution with Theta is not possible here.**
  - Encoding v or z alone moves the latents by more than one between-head distance. Stop rule S2 is
    triggered, so no role attribution is made.
  - A slot's latent carries its window partner's timescale: v-slot neighbour R² 0.145.
  - The instrument-free view (§9) puts the transferable signal in the **v** projection, with the same signs
    in both models. Longer-memory heads have more anisotropic, lower-stable-rank v projections with more
    concentrated input-column correlation. z-side geometry predicts within each model but does not transfer.
- **Cartography III's quantization failure** is preserved as a registered failure and reproduces exactly.
  It was caused by one near-zero-fraction feature under the Q8_0 GDN tensors (shifts of 45–83 sd).

## 1. Subjects, instrument, target

- **Qwen4-35B-A3B.** 30 GDN layers × 32 value heads = 960 heads. Z gate `sigmoid`.
- **Qwen3-Next-80B-A3B-Instruct** @ `9c7f2fbe…` (Stage D). 36 GDN layers × 32 value heads = 1152 heads.
  Z gate `silu`.
- **Target.** The static half-life h0 = ln2 / (exp(A_log) · softplus(dt_bias)) tokens at a_t = 0, used as
  log10. It is computed from each model's own `A_log`/`dt_bias`, which never enter any feature.

| | Qwen4 | Qwen3-Next |
|---|---|---|
| h0 median (tokens) | 20.8 | 16.3 |
| h0 5% / 95% | 0.30 / 3,745 | 0.34 / 1,525 |
| between-layer share of log10 h0 variance | 0.060 | 0.089 |
| Spearman(depth, layer median) | 0.24 | 0.22 |

- **Instrument.** Theta-200M (posterior mean, CPU fp32).
- **Feature sets** (PROTOCOL §1):
  - `conv`: Cartography III conventional, 37 per role;
  - `aug` = conv without `near_zero_frac` (36 per role) + `geometry.py` (22 per role + 15 cross);
  - `θ`: 128 per role;
  - `rp`, `rp101–105`: seeded random projections of the same raw tokens, 128 per role.
- **Prediction.** Ridge on train-only standardized PCA-16 blocks. Outer fold = layer mod 5; alpha by inner
  grouped CV.

## 2. Stage D — second checkpoint (`results/stage_d_subject.json`)

| check | result |
|---|---|
| revision, licence | pinned `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7`, Apache-2.0 |
| access | HTTP range reads of 4 GDN tensors × 36 layers: 1.70 GiB of ~160 GB, BF16 safetensors. No model code fetched or run; no full download. |
| equations | same gated delta rule and decay parameterization as Qwen4 (pinned llama.cpp `qwen3next.cpp` / `delta-net-base.cpp`, hashes in the JSON) |
| head counts, dims, orientation | 16 K / 32 V heads, 128 / 128, rows = outputs. Every per-head slice is 128 × 2048, as in Qwen4. |
| sharing | value head h reads key head h div 2; derived from both the HF reshape and the converter `_split_qkvz` (both equal the adapter slicing) |
| z-gate meaning | **differs**: silu (Qwen3-Next) vs sigmoid (Qwen4). Handled by the prespecified z-excluded transfer. |
| decay / half-life | identical definition; computed from the model's own A_log, dt_bias (BF16) |
| quantization | exact BF16; requants only in Stage G |
| adapter compatibility | identical windows and LAPE string; no padding or truncation needed |
| lineage vs Qwen4 | **independent initialization**. Median best-row \|cos\| of v and z at GDN ordinals 0/10/20/29 is 0.082–0.083, against 0.083 for a random reference; flat cosine ≈ 0. Qwen3.5-35B-A3B layer-0 `in_proj_z` vs Qwen4 reads the same way (0.0826 vs 0.0832 random). |
| Theta exposure | Neither subject's exact GDN name and shape is in Theta's LAPE store. Architectural relatives are (Qwen3.5-family `in_proj_qkv`; a small Qwen3-Next-architecture model). Theta may have seen the *family*, not these checkpoints. |

Lineage reading:
- Qwen3-Next is a separate pretraining run from the same lab and broad recipe family. Its GDN rows share no
  detectable alignment with Qwen4's.
- Agreement between the two is therefore not inherited weights.
- It is also not independent evidence in the sense of two unrelated labs.

## 3. Stage A — independent role encoding (Qwen4; `results/stage_a_roles.json`)

Conditions, per tensor:
- **P**: paired windows `[q_g, k_g]`, `[v_h, z_h]` (Cartography III).
- **I**: each role tensor alone (1024 valid tokens plus native padding).
- **Z**: role tensor plus an all-zero partner at the same positions and metadata.
- **S**: within-layer swapped partner (`[v_h, z_{h+1}]`, `[q_g, k_{g+1}]`).

Positions, LAPE metadata and the window geometry are identical across conditions. Only the window *content*
changes.

**Instrument stability.**
- Repeat I encodes are bit-identical (layers 8 and 24, at 8 and 16 threads).
- Median displacement of each role's pooled latent from its P latent, in units of that layer's median
  between-head distance (q/k counted once per key head):

| role | I | Z | S |
|---|---|---|---|
| q | 1.52 | 1.96 | 0.67 |
| k | 1.50 | 1.95 | 0.65 |
| v | **1.13** | 1.40 | 0.79 |
| z | **1.12** | 1.36 | 0.41 |

**Stop rule S2 is triggered** (median I displacement > 1.0 for both v and z).
- Removing or replacing the window partner moves a role's latent further than the typical distance between
  two heads of the same layer.
- Under the frozen rule, Stage A is reported as **instrument-unstable, and no role attribution is made.**
- Theta attends to padding tokens (there is no attention mask), so I and Z change the whole window, not only
  the missing partner. The numbers below are reported because they were registered, not as evidence about
  which projection carries the timescale.

**Registered family A** (θ over conv, N2, 500 permutations, Holm over 3). All at the permutation floor.

| test | ΔR² (I) [layer CI] | null q95 | p (Holm) | paired (P) ΔR² for comparison |
|---|---|---|---|---|
| A1 θ_v (I) | +0.019 [−0.012, 0.046] | 0.002 | 0.006 | +0.059 [−0.023, 0.133] |
| A2 θ_z (I) | +0.085 [0.030, 0.136] | 0.004 | 0.006 | +0.047 [−0.034, 0.115] |
| A3 all roles (I) | +0.077 [0.020, 0.139] | 0.004 | 0.006 | +0.069 [−0.007, 0.136] |

- Single-role q and k increments are ≈ 0 in every condition: |ΔR²| ≤ 0.014, all CIs include 0.
- **The combined increment survives independent encoding.** I − P = +0.008 [−0.070, 0.086]; Z +0.059;
  S +0.053 [0.014, 0.092]. So the all-roles signal is not created by pairing v with z in one window.
- The descriptive v/z readings ("partially preserves" for v, ratio 0.33; "preserves" for z, ratio 1.80) are
  superseded by S2.
- The shared-window conditioning ratios c_r = 1 − ΔI/ΔP have uninformative CIs (for example v: 0.67
  [−1.48, 1.99]), because the paired single-role increments themselves have CIs that include 0.

**Neighbour leakage under S** (an instrument property, not a subject property).
- The v slot was windowed with z_{h+1}. Its latent predicts the **neighbour's** within-layer-centred
  log10 h0 with R² 0.145, against −0.006 for the same slot under P: Δ +0.150 [0.100, 0.213].
- The z slot, windowed with v_{m−1}, shows no leakage: Δ +0.003 [−0.003, 0.010].
- So a slot's pooled Theta latent can carry the timescale information of its *window partner*. In
  Cartography III's paired geometry, the v-slot increment (and the A2 reading that all four roles are
  "redundant carriers") cannot be separated from z content in the same window.
- The instrument-independent view (§9: per-matrix conventional and geometry features, which have no window
  context) finds within-checkpoint signal on both the v and z sides. Only the v side transfers between
  checkpoints.

## 4. Stage B — value heads sharing one q/k head (`results/stage_b_pairs_qwen4.json`; Qwen3-Next secondary in Stage E)

Design:
- Each Qwen4 key head g is read by two value heads, GGUF j = g and j = g + 16 (native map, §D). That gives
  480 pairs (30 layers × 16).
- Within a pair, the q/k features are identical, so any prediction of Δlog10 h0 from Δfeatures comes from
  the value side alone.
- The median |Δlog10 h0| within a pair is 0.79: heads that share a key head often have timescales roughly
  6× apart.
- Model: antisymmetric ridge on pair differences, held-layer CV. Null: within-layer permutation of the Δ
  rows, 500 permutations, Holm over 2.

| test | out-of-fold Spearman(pred Δ, Δ) [layer CI] | sign agreement | null q95 | p (Holm) |
|---|---|---|---|---|
| **B1a** Δaug v-side (v, z conv + geometry + v–z cross; 121 features) | **0.632 [0.548, 0.704]** | 74.6% | 0.099 | 0.004 (floor) |
| **B1b** Δθ v-side (θ_v, θ_z) | **0.580 [0.515, 0.636]** | 70.2% | 0.096 | 0.004 (floor) |
| Δrp v-side (descriptive) | 0.540 | | | |
| Δaug + Δθ (B2, secondary) | 0.717; θ adds +0.085 [0.050, 0.123] | | | |

**Both registered pair tests pass.** Value heads that read the same q/k head can be ranked by relative
timescale from the geometry of their own v/z projections.
- Qwen3-Next replicates this at 0.79 (aug) and 0.65 (θ) (§6).
- A random projection of the same tokens reaches 0.54, so most of what Theta adds here is generic to a
  high-dimensional view of the raw weights.

**B3, systematic ordering.**
- 49.4% of pairs have the lower-index member longer; mean Δ = −0.047 [−0.193, 0.095]; Wilcoxon over
  layers p = 0.61.
- Qwen3-Next is the same (48.8%).
- No sharing-slot convention fixes which member gets the longer timescale.

**B4, head index** (held-layer CV, descriptive).
- One-hot head index: R² −0.007, within-layer ρ −0.04. Key-head index: −0.013, −0.11. Pair position:
  −0.002, −0.01.
- θ's increment over conv is the same with head index in the base: +0.074 [−0.001, 0.139] vs +0.069.

**B5, channel ordering (registered).**
- q/k channels were jointly permuted per key head, and v/z channels jointly per value head: a
  function-preserving relabelling.
- It moves θ latents by a median 0.23–0.36 D_between.
- θ^R over conv: ΔR² **+0.077 [0.003, 0.144]**, N2 p = 0.002 at the floor. The P version is +0.069, so
  the drop P − R is −0.008 [−0.015, −0.003].
- **Systematic channel ordering does not explain the signal** (`ordering_explains_signal = false`). The
  permuted encoding does marginally *better*.

## 5. Stage C — stronger conventional baselines (Qwen4; `results/stage_c_baselines.json`)

Descriptive, held-layer CV, 960 heads. 95% CIs are layer bootstrap (2000 draws).

| set | R² [95% CI] | within-layer Spearman [95% CI] |
|---|---|---|
| depth | 0.007 | — (constant within layer) |
| head index (one-hot) | −0.007 | −0.04 [−0.10, 0.02] |
| key-head index | −0.013 | −0.11 [−0.17, −0.06] |
| conv (Cartography III) | 0.202 [0.122, 0.279] | 0.46 [0.37, 0.55] |
| **aug** | 0.192 [0.062, 0.298] | 0.52 [0.43, 0.61] |
| θ | 0.207 [0.156, 0.258] | 0.59 [0.54, 0.64] |
| rp | 0.055 | 0.37 |
| conv+θ (Cartography III P3 strict) | 0.271 [0.170, 0.353] | 0.61 [0.54, 0.67] |
| **aug+θ** | 0.237 [0.059, 0.365] | 0.62 [0.54, 0.69] |
| aug+rp_s, s = 101…105 | 0.174 – 0.242 | 0.54 – 0.59 |

- **aug vs conv.** ΔR² is −0.010 [−0.085, 0.051], so absolute fit does not improve. Within-layer Spearman
  improves by +0.060 [0.016, 0.106]. The prespecified geometry helps *ranking* within a layer, not the
  absolute level.
- **Registered C2, θ over aug.** ΔR² = **+0.045**.
  - Layer-bootstrap CI **[−0.038, +0.112]**.
  - N2 (within-layer) p = 0.002 at the floor; null q95 0.020. N1 p = 0.002 at the floor; null q95 0.0036.
  - Random controls (N2, 200 permutations): rp +0.003, rp101 −0.002, rp102 −0.018, **rp103 +0.050
    (p = 0.005)**, rp104 +0.021, rp105 +0.014. Maximum +0.050.
  - **Reading (registered rule: p < 0.05 *and* CI > 0 *and* above every rp_s): fails on two counts.** The
    CI includes 0, and one random projection of the same raw tokens adds as much.
  - "Stronger conventional features account for the increment" on Qwen4. **Stop rule S4 triggered**, so the
    Qwen3-Next quantized Theta encodes in Stage G were skipped.
- **Registered R12, the Cartography III P3 strict increment under dependence-respecting nulls.**
  - Reproduced exactly: θ over conv ΔR² = +0.0687, as in Cartography III.
  - Under N2 (θ rows permuted within layer) p = 0.002 at the floor (null q95 0.0056, median −0.009), so
    **S3 is not triggered**. The within-layer association of θ with h0 beyond conv is not an artefact of
    the unrestricted null.
  - Its layer-bootstrap CI is [−0.007, +0.136]: the size of the gain varies strongly across layers.
  - Cartography III's N1 result (p = 0.002, null q95 0.0007) is preserved as originally reported. The
    tighter N1 null overstated how far the observed value lay from chance, not the direction.

## 6. Stage E — within-checkpoint replication (Qwen3-Next, 1152 heads; `results/stage_e_replication.json`)

| set | R² [95% CI] | within-layer Spearman [95% CI] |
|---|---|---|
| depth | 0.003 | — |
| head index | 0.010 | 0.13 [0.07, 0.19] |
| key-head index | 0.007 | 0.13 [0.06, 0.19] |
| conv | 0.311 [0.198, 0.388] | 0.63 [0.59, 0.68] |
| **aug** | 0.453 [0.398, 0.496] | 0.71 [0.67, 0.75] |
| θ | 0.399 [0.306, 0.468] | 0.67 [0.59, 0.73] |
| rp | 0.161 | 0.45 |
| conv+θ | 0.450 [0.373, 0.521] | 0.74 [0.69, 0.78] |
| **aug+θ** | 0.534 [0.460, 0.598] | 0.77 [0.73, 0.81] |
| aug+rp_s, s = 101…105 | 0.489 – 0.515 | 0.74 – 0.77 |

- **Registered E1** (N3: within-layer target permutation with full refit, 500 permutations, Holm over 2):
  - E1a aug: observed 0.707, null q95 0.057, p = 0.002 at the floor, Holm 0.004, R² CI > 0. **Passes.**
  - E1b aug+θ: 0.774, null q95 0.053, p = 0.002 at the floor, Holm 0.004. **Passes.**
  - **The relationship replicates** in a separately pretrained, independently initialized checkpoint, and it
    is stronger there than in Qwen4.
- **Registered E2, θ over aug.** ΔR² **+0.081 [0.043, 0.127]**, N2 p = 0.002 at the floor (null q95 0.010).
  - *Descriptive, untested:* the five aug+rp_s sets add +0.036 to +0.062. Theta exceeds the best random view
    by about 0.02.
  - On Qwen3-Next, then, Theta does add value beyond the augmented geometry, but most of that increment is
    matched by random projections of the same raw tokens.
- **Secondary.**
  - Single-role θ over conv: q −0.008, k −0.002, **v +0.160, z +0.119**. All roles together +0.139
    [0.077, 0.221].
  - Pairs: 576 pairs, 200 permutations each. Δaug v-side Spearman **0.79** [0.75, 0.82]; Δθ v-side 0.65
    [0.53, 0.73]; Δrp v-side 0.53 (descriptive). θ adds +0.045 [0.026, 0.062] to aug in the pair model.
  - No systematic within-pair ordering: mean Δlog10 h0 (i=0 − i=1) = −0.065 [−0.190, 0.054]; 48.8% of pairs
    have i=0 longer; Wilcoxon over layers p = 0.57.
  - A small head-index effect within layers (0.13) exists in Qwen3-Next but not in Qwen4 (−0.04).

## 7. Stage F — frozen transfer Qwen4 → Qwen3-Next (`results/stage_f_transfer.json`)

Setup:
- Each predictor is fitted once on all 960 Qwen4 heads with the Cartography III procedure (alpha by inner
  grouped CV). Coefficients are saved in `results/stage_f_frozen_models.npz`.
- `FrozenRidge` reproduces `features.fit_predict` exactly: max |Δ| = 0.0.
- It is then applied unchanged to the 1152 Qwen3-Next heads. No target-model standardization, no refit, and
  no padding or truncation was needed.

| frozen set | R² | within-layer Spearman [95% CI] | mean bias (pred − true, log10) | slope (y on pred) | sd(pred)/sd(y) |
|---|---|---|---|---|---|
| rel. depth | −0.000 | — | +0.09 | — | 0.14 |
| conv | 0.175 | 0.55 [0.50, 0.61] | +0.40 | 1.11 | 0.49 |
| **aug** | **0.245** | **0.57 [0.51, 0.63]** | +0.16 | 0.87 | 0.60 |
| θ | 0.010 | 0.14 [0.07, 0.21] | −0.21 | 0.77 | 0.28 |
| rp | −0.025 | −0.08 [−0.14, −0.01] | −0.01 | — | 0.14 |
| conv+θ | 0.159 | 0.49 [0.43, 0.54] | +0.38 | 1.12 | 0.46 |
| **aug+θ** | 0.147 | 0.49 [0.42, 0.55] | +0.32 | 0.88 | 0.55 |
| aug+rp_s (5 seeds) | 0.025 – 0.235 | 0.45 – 0.57 | +0.10 – +0.38 | | |
| aug, z excluded | −0.298 | 0.58 [0.51, 0.64] | **+0.88** | 1.00 | 0.54 |
| θ, z excluded | 0.004 | 0.20 [0.15, 0.26] | −0.30 | | |
| aug+θ, z excluded | −0.160 | 0.50 [0.43, 0.56] | +0.74 | | |

- **Registered F1** (N4: frozen predictions, within-layer target permutation, 10,000 permutations, Holm
  over 2):
  - F1a aug: 0.568, null q95 0.051, p = 1.0e-4 at the floor. Within-layer CI excludes 0. **Transfers in
    ranking.**
  - F1b aug+θ: 0.488, p = 1.0e-4 at the floor. **Transfers in ranking.**
- **Theta's increment does not transfer, and it hurts.**
  - aug → aug+θ changes ΔR² by −0.099 [−0.123, −0.078] and within-layer Spearman by −0.080 [−0.100, −0.060].
    The z-excluded version: −0.078 [−0.102, −0.054].
  - θ is worse than aug in 31 of 36 layers.
  - θ alone carries timescale information *within* each checkpoint (Qwen4 0.59, Qwen3-Next 0.67 after
    refit), but its map from latent to h0 is checkpoint-specific. The geometry map is largely shared.
- **Error structure (aug).**
  - The within-layer Spearman is positive in all 36 layers (median 0.58, minimum 0.23).
  - Mean error is largest in the earliest layers (+0.6 log10 at blocks 0, 2, 4); Spearman(error, depth)
    = −0.31.
  - Predictions are shrunk towards the Qwen4 mean (Spearman(error, y) = −0.80). Mean error by target
    quartile: +1.12, +0.38, −0.10, −0.77.
  - No difference between the two members of a pair (|error| 0.738 vs 0.739).
- **Calibration.** Excluding z keeps the ranking (0.58) but introduces a +0.88 log10 offset. The z features
  carry most of the level calibration, and that calibration is checkpoint-specific. This fits the silu vs
  sigmoid gate difference, although Cartography IV cannot test that explanation.
- **F-recal (separately labelled; not zero-shot).** Affine recalibration of the frozen predictions, with
  held-layer CV on Qwen3-Next: conv 0.290, aug 0.268, aug-noz 0.287, aug+θ 0.225, θ 0.042.

## 8. Stage G — numerical robustness (`results/stage_g_precision.json`)

Prespecified scheme (as in Cartography III Addendum A2): every outer fold trains on BF16 features of its
training layers and predicts its held-out layers from **quantized** features. Separately, **within**
precision, everything is refitted. Precision effects are reported within one checkpoint only and never mixed
with checkpoint differences.

**Qwen4** (all 30 GDN layers). Precisions:
- **stock q4**: UD-Q4_K_M, whose GDN tensors are Q8_0;
- **rq_Q4_K**: plain requant.

| set | BF16 ref R² | G1 within q4 | G1 within rq_Q4_K | **G2 frozen BF16→q4: loss [CI]** | G2 BF16→rq_Q4_K: loss [CI] |
|---|---|---|---|---|---|
| **aug** | 0.192 | 0.209 | 0.198 | **−0.004 [−0.010, 0.002]** | −0.002 [−0.004, −0.000] |
| **aug+θ** | 0.237 | 0.237 | 0.242 | **−0.004 [−0.010, 0.002]** | −0.004 [−0.009, 0.002] |
| conv (Cartography III) | 0.202 | 0.209 | 0.209 | **+2.42 [1.83, 3.05]** (R² −2.22) | +0.000 |
| conv+θ (Cartography III) | 0.271 | 0.272 | 0.280 | **+3.82 [2.94, 4.80]** (R² −3.55) | −0.001 |

(Loss = BF16 reference R² − transferred R²; negative means no loss.)

- **Registered G3**: BF16 → stock q4 loss < 0.034 for both aug and aug+θ. Results: −0.004 and −0.004.
  **Passes.** The revised feature set does not show the failure, tested prospectively.
- **Cartography III's failure is preserved as a registered failure, not corrected.** The Addendum A2 F2c
  numbers reproduce here exactly (conv+θ R² −3.5492, conv −2.2211).
- **Mechanism (diagnostic).** Cartography III's `near_zero_frac` (|w| < 10⁻³ sd) shifts by a median 45–83
  BF16 standard deviations per role under stock q4. Its Q8_0 GDN tensors contain a median 1.0% (max 3.7%)
  exact zeros, against 0 in BF16. Exact-zero statistics are reported only as a labelled diagnostic and are
  never used as a predictor.
  - The largest remaining shift in aug is the median quantile (q50/sd, 0.53–0.68 sd). It does not affect
    transfer.
  - The prespecified geometry features shift by at most 0.001 sd (q4) and 0.08 sd (rq_Q4_K).
- **Within precision, θ over aug** (N2, 200 permutations): q4 +0.028 [−0.062, 0.103]; rq_Q4_K +0.044
  [−0.029, 0.108]; BF16 +0.045 [−0.038, 0.112]. All are at the permutation floor (p = 0.005), and every
  layer-bootstrap CI includes 0, the same pattern as C2.

**Qwen3-Next** (prespecified common roster: GDN layers [::3], 12 layers, 384 heads).
- Plain requants Q8_0 and Q4_K. The Theta arm was skipped under S4, so aug only.
- BF16 R² 0.460; within Q8_0 0.457; within Q4_K 0.457.
- Frozen BF16→Q8_0 loss −0.003 [−0.009, 0.000]; BF16→Q4_K loss +0.004 [−0.002, 0.007].
- Exact zeros: Q8_0 median 0.8%, Q4_K below 0.01%.
- **The relationship is robust to these precisions in both checkpoints.**

## 9. Exploratory — where the signal lives (`results/exploratory_signal_location.json`; labelled exploratory, no p-values)

This partitions the frozen aug set into prespecified groups. It does not search features or select a
predictor.

| group | n | Qwen4 CV within ρ | Qwen3-Next CV within ρ | frozen transfer within ρ |
|---|---|---|---|---|
| q/k side (incl. qk cross) | 120 | 0.26 | 0.32 | 0.24 |
| **v/z side (incl. vz cross)** | 121 | 0.49 | 0.72 | 0.56 |
| v scale (6 log-magnitude) | 6 | 0.44 | 0.64 | 0.52 |
| v conv shape (30) | 30 | 0.41 | 0.71 | **0.61** |
| v geometry: S / E / RR / RC / CA / N | 6/3/3/2/6/2 | 0.32 / 0.23 / 0.23 / 0.36 / 0.46 / 0.13 | 0.50 / 0.40 / 0.44 / 0.57 / 0.59 / 0.20 | 0.38 / 0.43 / 0.44 / **0.59** / 0.47 / 0.08 |
| z scale | 6 | 0.22 | 0.09 | 0.02 |
| z conv shape | 30 | 0.39 | 0.53 | 0.19 |
| z geometry: S / E / RR / RC / CA / N | | 0.28 / 0.03 / 0.25 / 0.06 / 0.35 / 0.16 | 0.22 / 0.13 / 0.04 / 0.03 / 0.47 / 0.22 | 0.18 / 0.02 / −0.01 / −0.03 / 0.25 / 0.01 |
| v/z cross (5) | 5 | 0.20 | 0.37 | 0.18 |

- **Sign agreement.** For single features, all **52 of 52** with |within-layer ρ| > 0.2 in *both* models
  have the same sign in both (191 of 247 overall).
- **The shared pattern.** Heads with longer static half-lives have value projections with:
  - a more anisotropic spectrum: lower stable rank, smaller s4…s7 relative to s1, larger
    log(λ1/median);
  - more concentrated input-column correlation (colcorr top share: ρ 0.37 / 0.59);
  - more variable row norms (rownorm CV 0.32 / 0.31).
- **What transfers and what does not.** v-side groups transfer (0.4–0.6). z-side groups predict within each
  model but transfer weakly or not at all.
- These are statistical regularities of the static weights. They are not mechanisms.

## 10. Final assessment (§17)

Answers distinguish **registered** results (PROTOCOL §H) from descriptive and **exploratory** ones.

**1. Does independent v encoding preserve the observed timescale signal?**
Not established.
- Registered A1 passes: θ_v(I) over conv ΔR² +0.019, Holm p = 0.006 (floor). But its layer CI
  [−0.012, 0.046] includes 0, and it is a third of the paired v increment.
- Stop rule **S2 is triggered**: the I-condition latents move 1.13 × D_between. Under the frozen rule,
  Theta's role encoding is instrument-unstable and **no role attribution is made**.
- Outside Theta (exploratory §9), the per-matrix v-projection geometry carries the timescale signal in both
  checkpoints (v-side groups reach within-layer ρ 0.46 on Qwen4 and 0.71 on Qwen3-Next, CV), and it is the part that transfers (0.61).

**2. Does independent z encoding preserve it?**
- Registered A2 passes: θ_z(I) ΔR² +0.085 [0.030, 0.136], Holm p = 0.006 (floor), larger than paired
  (+0.047).
- The same S2 verdict applies: no role attribution.
- Exploratory: per-matrix z geometry predicts within each checkpoint (z-side up to 0.39 / 0.53) but does
  **not** transfer between them (≤ 0.25). This is consistent with z's different gate nonlinearity, which
  is not tested here.

**3. How much of the earlier role attribution reflects shared-window conditioning?**
- Not quantifiable: the prespecified ratio c_r = 1 − ΔI/ΔP has uninformative CIs (v 0.67 [−1.48, 1.99]).
- It is demonstrably non-zero for v. Windowed with another head's z, the v-slot latent predicts *that*
  head's timescale (R² +0.150 [0.100, 0.213] over paired).
- So Cartography III Addendum A2's reading that every role is a "redundant carrier" cannot be split into
  per-matrix contributions. The v-slot share is confounded with z content in the same window.
- The z slot shows no such leakage.
- The *combined* signal does not depend on pairing: I − P = +0.008 [−0.070, 0.086]; registered A3 passes.

**4. Can differences between value heads sharing q/k predict their relative timescales?**
**Yes (registered B1).**
- Δ(v/z geometry) → Δlog10 h0: Spearman 0.63 [0.55, 0.70], sign right in 75% of 480 Qwen4 pairs.
  Qwen3-Next: 0.79 [0.75, 0.82], 576 pairs.
- Δθ: 0.58 and 0.65. Δ random projection: 0.54 and 0.53.
- Head index, key-head index and slot position carry nothing. Which member of a pair is longer-lived is
  not fixed by convention (49% and 49%).
- Systematic channel ordering does not explain the signal (B5).

**5. Do stronger conventional features explain the observed relationship?**
Yes. The relationship itself is a conventional-geometry relationship.
- On Qwen4, the prespecified aug set equals conv in R² (0.19 vs 0.20) and improves within-layer ranking
  (+0.06 [0.02, 0.11]).
- On Qwen3-Next it reaches R² 0.45 and ranking 0.71 without Theta.
- By the registered C2 rule, stronger conventional features account for **Theta's increment** on Qwen4:
  CI includes 0, and it does not exceed one of six random projections.

**6. Does Theta still provide incremental predictive value?**
Small, checkpoint-specific, and largely generic.
- Against within-layer nulls, θ's increment exists in every within-checkpoint test: R12 +0.069 (S3 not
  triggered); C2 +0.045; E2 +0.081; pairs +0.085 / +0.045.
- But its Qwen4 layer CIs include 0.
- Random projections of the same raw tokens add +0.036 to +0.062 on Qwen3-Next and up to +0.050 on Qwen4.
- Theta *reduces* frozen cross-checkpoint transfer (−0.08 ranking; worse in 31 of 36 layers).
- There is no robust evidence that Theta's learned representation adds transferable timescale information
  beyond a random high-dimensional view of the weights.

**7. Does the relationship replicate in a second checkpoint?**
**Yes (registered E1).**
- Qwen3-Next aug: within-layer 0.71, R² 0.45 [0.40, 0.50]. aug+θ: 0.77, R² 0.53. N3 nulls q95 ≈ 0.05,
  p at the floor, Holm 0.004.
- The checkpoint is a separate pretraining run with independently initialized GDN rows, but from the same
  lab and recipe family. This is replication across runs, not across unrelated design traditions.

**8. Does a frozen Qwen4 predictor transfer?**
**Yes, in ranking (registered F1); partly in absolute terms.**
- Frozen aug: within-layer 0.57 [0.51, 0.63], N4 p = 1e-4 (floor), positive in all 36 layers.
- R² 0.245. Mean bias +0.16 log10. Shrinkage towards the Qwen4 mean (slope 0.87, prediction sd 0.60 ×).
- Errors are largest in the earliest layers.
- Excluding z keeps the ranking (0.58) but adds a +0.88 offset. Calibration lives in checkpoint-specific
  z features.
- Theta-only frozen transfer is weak (0.14). Random projection does not transfer (−0.08).

**9. Is the relationship robust to numerical precision?**
**Yes, for the revised feature set (registered G3).**
- BF16 → stock q4 frozen loss −0.004 for aug and aug+θ (threshold 0.034).
- Within-precision fits unchanged in both checkpoints (Q8_0, Q4_K).
- Cartography III's registered failure (conv+θ R² −3.55 under stock q4) reproduces exactly and stays a
  failure. Its cause is diagnosed (a near-zero-fraction statistic; Q8_0 exact zeros), not retroactively
  corrected.

**10. What architectural interpretation is justified?**
A statistical one.
- In trained gated-delta-rule layers, a head's learned static decay offset (A_log, dt_bias) and the geometry
  of its value/gate input projections are not independent.
  - Training produces a reproducible joint configuration.
  - It is visible between heads that share their q/k inputs.
  - It recurs, with the same feature signs, in two separately trained models.
  - Its value-side part maps across them.
- Longer static memory goes with value projections whose spectrum is more anisotropic (lower stable rank)
  and whose input-column correlation is more concentrated.
- For learned recurrent architectures, this means per-head timescale and projection geometry behave as
  **coupled** design dimensions of the trained solution. Initializing, constraining or analyzing timescales
  separately from projections ignores a regularity that training reliably produces.
- Cartography IV cannot say *which way* the coupling runs: whether timescales shape projections,
  projections shape timescales, or both follow an optimizer- or initialization-level cause. That is the
  AR-Prime question.

**11. What remains unsupported?**
- Any causal direction, functional necessity or memory claim, including that heads *use* this geometry or
  that it affects behaviour.
- Anything about realized (data-dependent) decay. Only the static offset at a_t = 0 was studied.
- Semantic or functional head labels. None were made.
- Role-level attribution through Theta (S2).
- Theta capturing transferable timescale information beyond random views.
- An explanation of the z-side calibration shift. The silu vs sigmoid gate is a hypothesis, not a test.
- Generality beyond one lab's GDN lineage: no compatible unrelated checkpoint was found.
- That the specific geometric features are the right description, as opposed to correlates of something
  not measured.
- Any statement about Qwen4 inference or behaviour.

**12. What is the smallest useful future AR-Prime experiment?**
- **Arm B** (fixed, heterogeneous per-head timescales, randomly assigned and frozen) and **arm C** (learned,
  input-independent timescales).
- One G19-scale GDN hybrid with at least 16 value heads per layer, AdamW, 5 seeds per arm.
- At log-spaced checkpoints, measure whether the frozen `geometry.py` features of each head's projections
  come to predict its assigned timescale (held-layer within-layer Spearman against a within-layer shuffle).
- Random assignment makes arm B the identifying test of the timescale → projection direction. Arm C asks
  whether letting timescales move changes it.
- Order of magnitude: 10 GPU-hours. Details, other arms (A, D), metrics and the Muon screen are in
  `AR_PRIME_TEMPORAL_COADAPTATION_PROPOSAL.md`.

## 11. Statistical notes and dependence

- **Units.** The independent units are layers (Qwen4 30, Qwen3-Next 36), not heads.
  - Every CV holds out whole layers (outer layer mod 5, inner grouped by layer).
  - Normalization and PCA are fitted on training layers only.
  - CIs resample whole layers.
- **Nulls.**
  - Increments use N2: the added block is permuted *within* layer, which preserves layer composition.
  - Associations use N3: within-layer target permutation with full refit.
  - Frozen transfer uses N4.
  - Pairs use a within-layer permutation of the Δ rows.
  - Cartography III's N1 (unrestricted) is reported alongside N2 for comparability.
- **Shared q/k.**
  - In the pair analyses, the shared q/k features cancel by construction.
  - In head-level analyses the two heads of a pair share q/k features. Nulls are within layer, so pairs stay
    inside one permutation stratum.
  - The q/k-side groups carry little signal (§9).
- **Multiplicity.** Holm within each registered family (A, B1, E1, F1).
- **Two checkpoints are not independent replications in the strong sense.** They share a lab, a recipe
  family and the same Theta instrument, whose training data includes architectural relatives of both.
- **Permutation floors.** All registered p-values at the floor are flagged `at_permutation_floor` in the
  JSON. They are reported with effect sizes and CIs; they do not stand alone.
- **Errata carried, Cartography III files not modified.** Cartography III's `size_gdn` float64 reference used
  silu for the Qwen4 output gate; the native gate is sigmoid (`qwen4exp.cpp`). This does not affect any
  Cartography III conclusion: the reference was used only for the permutation-invariance check, which is
  gate-agnostic.
