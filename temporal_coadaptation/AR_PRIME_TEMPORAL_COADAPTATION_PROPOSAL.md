# AR-Prime proposal — learned computational–temporal co-adaptation in small recurrent networks

Status: **proposal only**. No network was trained, and no AR-Prime file was modified. This study would need
its own preregistration, scheduling, and authorization for GPU use and budget inside AR-Prime. It must not be
read as a result of Cartography IV.

Grounding read (read-only): AR-Prime `slm/RESEARCH_DESIGN.md` §2.3 (G / G-match arms), §E1 (the G19 geometry),
the optimizer findings it carries over from `bdh-optimizers`, `slm/config.py::GDNConfig`, and
`slm/gated_delta_reference.py` (log_decay = −exp(A_log)·softplus(a + dt_bias)). Repository head at reading:
`ar-prime` 307281c.

## 1. What Cartography IV contributes, and what it cannot

Read-only observations on two trained GDN checkpoints from separate pretraining runs: Qwen4-35B-A3B and
Qwen3-Next-80B-A3B. Their GDN rows are not aligned, i.e. independent initialization. Full numbers are in
`REPORT.md`.

- **Static decay offsets are predictable from input-projection geometry**, ranked within layer.
  - Prespecified conventional and geometric features of the q/k/v/z projections give held-layer within-layer
    Spearman of 0.52 (Qwen4) and 0.71 (Qwen3-Next).
  - Depth and head index give about 0.
- **This holds between heads that share one q/k head.**
  - Within-pair differences of v/z geometry predict within-pair differences of log half-life: 0.63 and 0.79.
  - There is no systematic pair-position effect.
- **It transfers.** A predictor fitted on Qwen4 and frozen ranks Qwen3-Next heads within layer at 0.57,
  positive in all 36 layers. The absolute level is miscalibrated.
- **The transferable part is on the value side.**
  - v-projection anisotropy: lower stable rank and more concentrated input-column correlation for
    longer-memory heads, with the same sign in both models.
  - z-side features predict within each model but do not transfer. The z gate is silu in one model and
    sigmoid in the other.
- **A learned weight encoder (Theta-200M) adds little that a random projection of the same weights does
  not.**
  - Its Qwen4 increment over the stronger geometry is not distinguishable from zero across layers.
  - Its latent-to-timescale map does not transfer between checkpoints.
- **For this proposal:** measure correspondence with the conventional, precision-robust geometry
  (`geometry.py`), not with Theta. Give the v projection priority over z, and use within-layer ranking as
  the primary statistic.

Cartography IV is observational and post hoc. It uses two trained checkpoints, Qwen4-35B-A3B and
Qwen3-Next-80B-A3B, from one organization's broad architectural family. Any statistical correspondence
between projection geometry and the static half-life h0 could come from several sources:

1. **Projections adapting to timescales.** The training signal shapes v/z after the decay has settled.
2. **Timescales adapting to projections.** The decay settles to fit what v/z already encode.
3. **A shared cause.** Initialization scale, the optimizer's per-parameter preconditioning, the layer's
   depth, or an unrelated objective pressure moves both.

None of these can be told apart from finished checkpoints. The experiment below separates them, because in
it the timescale is **assigned at random and frozen**, so it cannot depend on the projections.

## 2. Question

When a recurrent network is trained with per-head timescales, do its input projections (v, z, and q/k
where they exist) come to carry information about each head's timescale? If so:

- When does that correspondence appear?
- Does it depend on whether the timescales were assigned, learned, or input-dependent?
- Is it associated with better retention or state-tracking?
- Does the optimizer (AdamW vs Muon) change it?

## 3. Arms (one backbone, four timescale regimes)

The backbone is a GDN hybrid at the AR-Prime G19 scale (d = 256, 9 GDN + 3 attention blocks, FF = 704,
FLA 0.5.2 chunked kernel). It has one change, needed for measurement: **at least 16 value heads per GDN
layer**, so that within-layer ranking has enough units. For example, H = 16 with key/value head dimensions
of 16/32 at an unchanged parameter budget; the exact geometry would be frozen in the preregistration.

`GDNConfig` currently requires n_value_heads == n_heads, so the default has no q/k sharing. A shared-q/k
variant (two value heads per key head, as in Qwen4 and Qwen3-Next) would be a **separately named
config**. It is needed only if the within-pair analysis (Cartography IV Stage B) is to be replicated.

| arm | decay g_t = exp(−exp(A_log)·softplus(a_t + dt_bias)) | trainable timescale parameters | what it isolates |
|---|---|---|---|
| **A — fixed homogeneous** | a_t ≡ 0; A_log, dt_bias frozen, **same h0 for every head** (the geometric mean of B's spectrum) | none | baseline: the projections cannot specialize to timescale, because there is none to specialize to |
| **B — fixed heterogeneous, randomly assigned** | a_t ≡ 0; per-head h0 drawn from a prespecified log-uniform spectrum (e.g. 10^0.3 to 10^3.5 tokens, covering Qwen4's 1–99% range), **assigned to heads by a seeded random permutation**, frozen | none | **timescale → projection**. Assignment is random, so any v/z–h0 correspondence that appears is produced by training. This is the identifying arm. |
| **C — learned, input-independent** | a_t ≡ 0; A_log and dt_bias trainable (initialized as in B) | A_log, dt_bias | both directions are allowed: do learned timescales move toward what the projections encode? |
| **D — jointly learned, input-dependent** | full GDN: a_t = W_a x_t, plus trainable A_log and dt_bias | W_a, A_log, dt_bias | the production regime (Qwen4/Qwen3-Next); h0 becomes a static offset of a dynamic decay |

**Compute matching.** All arms keep the `W_a` projection and its FLOPs. In A–C its output is multiplied
by a constant 0 under stop-gradient, so forward and backward FLOPs, activation memory and parameter
storage are identical. Trainable parameter counts differ by 9·H·d (about 0.2%), and this is reported in
every run header. Token budget, batch, schedule, data order (by seed), and evaluation are identical
across arms.

**Arm B control (required): B-shuffle.** This is the same run as B. At analysis time, correspondence is
also tested against a **within-layer permuted** h0 assignment. This gives the null for "correspondence
with *this* head's timescale" against "with timescale in general". It needs no extra training.

## 4. Data and tasks

All tasks are deterministic and generated from a seed. No proprietary data.

1. **LM**: the AR-Prime deterministic pilot corpus. Report held-out loss at fixed token checkpoints.
2. **Delayed recall** (retention): K key–value pairs, then a gap of d filler tokens, then queries. The
   gap d is drawn from a prespecified mixture over 2^0 … 2^10 during training and evaluated up to 2^12
   (extrapolation).
3. **Multi-query associative recall** with controlled gaps (MQAR-style).
4. **State tracking** (state-transition correctness): composition in S_3 and S_5, and modular counting
   mod 3/5. Score per-step state accuracy and first-error position.
5. **Mixed-delay probe set**: a fixed held-out battery for every checkpoint, spanning every delay bin and
   task.

The training mixture (for example 70% LM and 30% synthetic) is fixed across arms and seeds and frozen
in the preregistration.

## 5. Metrics

| family | metric | unit of analysis |
|---|---|---|
| retention | accuracy against delay d; **d50** (delay at which accuracy halves); area under the retention curve | run (seed) |
| delays / extrapolation | accuracy at d > max training delay; slope of log-odds against log d | run |
| state-transition correctness | per-step accuracy; mean first-error position; length extrapolation | run |
| generalization | held-out LM loss; held-out task families (unseen K, unseen group) | run |
| computational utilization | per head: readout norm ‖W_o[:,h]‖·E‖o_h‖; zero-ablation Δloss on the probe set (these are the study's own networks, so ablation is allowed); entropy of the utilization-weighted h0 distribution (the effective number of timescales in use) | head nested in layer nested in run |
| timescale–delay match | Spearman correlation between each head's h0 (A–C) or median realized h_t (D) and the delay at which that head's ablation hurts most | head, aggregated per run |
| **emergence of correspondence** | at each retained checkpoint: held-layer CV prediction of per-head log10 h0 from the Cartography IV **augmented conventional** feature set (v/z/q/k projection-block geometry, precision-robust; frozen code `temporal_coadaptation/scripts/geometry.py`). Reports within-layer Spearman, R², and the B-shuffle null. Theta-200M encodings are **not** used: Cartography IV found no robust, transferable Theta increment (§1). | run; curve over checkpoints |

**Primary estimand (registered):** in arm B, the within-layer Spearman between the held-layer predicted
and the assigned log10 h0 at the final checkpoint, minus the same statistic under B-shuffle. This is
averaged over seeds, with a seed-level bootstrap CI. At initialization it is 0 by construction.

**Secondary:**
- the same estimand for C and D;
- the checkpoint at which the arm-B estimand first exceeds its preregistered threshold, compared with
  the checkpoints at which d50 and S_5 accuracy cross theirs (order of emergence);
- arm differences in d50, S_5 accuracy and LM loss (A vs B: does heterogeneity help? B vs C: does
  learning the timescales help? C vs D: does input dependence help?).

## 6. Seeds, checkpoints, statistics

- **Seeds: at least 5 per arm** for the primary comparison. AR-Prime already established that its stack is
  not run-reproducible at a fixed seed, so every claim rests on seed batteries. Seeds vary
  initialization, data order and (in B) the timescale assignment. Report seed-paired differences where
  data order is shared.
- **Checkpoints:** step 0, then log-spaced (2^k updates) up to 2^10, then every 5% of the token budget,
  plus the final checkpoint. Each must be a complete retained checkpoint (weights only are enough for
  correspondence; the probe set is evaluated online).
- **Independence:** the unit is the run. Heads and layers are nested inside it. Within-run tests use the
  Cartography IV procedures: held-layer CV, grouped inner CV, train-only standardization/PCA, and
  within-layer permutation nulls. Across-run inference uses the seed bootstrap.
- **Multiplicity:** Holm across the four arms for the primary estimand; the secondary tests are labeled
  exploratory.

## 7. Optimizer axis (AdamW vs Muon)

The relevance is direct. Muon's Newton–Schulz step orthogonalizes each matrix update, which flattens the
singular spectra of the update. Those spectra are among the features (the S/E families) on which the
correspondence is measured. An optimizer that reshapes projection geometry can therefore create or erase
a geometric correspondence regardless of what the network computes.

AR-Prime's own evidence (`bdh-optimizers`, carried over in RESEARCH_DESIGN) is that Muon changes access
kinetics in a different organism and task, and that its recipe matters. It does not cover recurrent
timescales.

Proposed:
- **Primary: AdamW**, using the frozen AR-Prime E1 recipe (β = 0.9/0.95, ε = 1e-8, wd = 0.1), for arms
  A–D.
- **Secondary, separately named screen: Muon** on the matrix parameters (q/k/v/z/W_a/W_o and FFN), with
  an AdamW sidecar on embeddings, the head, and the scalar A_log/dt_bias. Run on arms B and D only, with
  5 seeds.
- Report, per run, which tensors received Newton–Schulz.
- Compare the arm-B estimand across optimizers. Include a **spectral-only control**: the
  correspondence computed from rotation-invariant features alone (the S/E families), against the full
  aug set.

## 8. Smallest useful experiment

**Arm B and arm C, AdamW, 5 seeds each, one G19-scale geometry with 16 value heads per GDN layer, and the
correspondence measured on retained checkpoints.**

- B tests directly whether training makes projections reflect a randomly assigned, frozen timescale.
  Observation cannot test this.
- C tests whether letting the timescales move changes that.
- Arms A and D and the Muon screen are added only if B shows a correspondence above B-shuffle with a CI
  that excludes 0.

Compute is a first-order estimate only, not a quote: 6·N·T ≈ 6 × 2×10^7 parameters × 5×10^8 tokens
≈ 6×10^16 FLOPs per run, which is on the order of an hour per run on one current consumer GPU at modest
utilization. 10 runs therefore come to roughly 10 GPU-hours plus evaluation. Real scheduling must go
through AR-Prime's admission process.

## 9. Interpretation boundaries (carried from Cartography IV)

- A correspondence in arm B shows that **training made projection geometry carry information about an
  assigned timescale**. It does not show that the network uses that information, or that it serves
  memory.
- Ablation-based utilization is about these small networks only. It must not be transferred to
  Qwen4/Qwen3-Next heads.
- No semantic labels for heads.
- If B shows no correspondence, the Cartography IV correspondence (whatever its size) is not evidence
  that timescale assignment drives projection geometry, at least at this scale and in this regime.

## 10. Stop rules

- **S-prime-1.** If at step 0 the arm-B correspondence is non-zero beyond its null (an initialization
  artifact), halt and fix the initialization.
- **S-prime-2.** If arms A–D differ in any compute ledger entry beyond the documented trainable-parameter
  difference, halt.
- **S-prime-3.** If the probe-set evaluation is not bit-reproducible from a retained checkpoint on the
  same device, the arm comparisons stay descriptive.
