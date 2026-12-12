# Addendum A1 — Theta-1B replication of P3 on GDN heads (frozen before any 1B latent)

**Status.** Post hoc and user-authorized (2026-12-11). The user requested it after seeing the Theta-200M P3 result.

It overrides the frozen PROTOCOL.md §8 Baseline stop. That rule forbade a larger checkpoint once P1 failed, and it is recorded as deviation 9 in PROTOCOL.md §10.

Its results do not change the frozen P1–P4 conclusions. They answer one question: does a larger Theta replicate and strengthen the only positive primary result, and is it more stable?

## Instrument

- **Model.** Theta-1B, `weightspacelabs/theta-1B` @ `93e53379c0107bf235c4e0d9e543004cc3cc3694`, `model/model.safetensors` sha256 `2ca23496ba17618cb3cc18fe59cbd0c42d2026b8f41133be8bcf09f6f1f17180`. Configuration: d_model 1536, 16 layers, 12 heads.
- **Shared with 200M.** The same vendored code and the same LAPE store (byte-identical across sizes). Execution is CPU fp32, posterior mean, `WSA_THREADS` = 16.
- **Scope.** Only Theta-1B is fetched (`scripts/fetch_theta.py 1B`). Theta-3B is not fetched or run in this assignment.

## Replication (identical to P3)

All of the following are identical to PROTOCOL.md §3–§6 P3:
- the 960 value heads of the 30 GDN layers,
- the geometry, the metadata strings and the strict and primary feature sets,
- the target, log10 h0,
- the held-layer folds (`layer mod 5`), inner grouped CV, and the ridge with PCA ≤ 16 per block,
- the 500-permutation increment test.

The conventional and random-projection blocks are independent of Theta's size and are identical.

- **R1.** The 1B increment of Theta over conventional, for both strict and primary. Replication means strict ΔR² > 0 with p < 0.05.
- **R2 (size effect).** The paired difference R²(conv+Theta-1B) − R²(conv+Theta-200M), from the same folds. Its 95% CI comes from 2000 bootstrap resamples over the 30 layers (seed 0), for both variants.
- **R3.** The same paired difference for Theta alone.
- **Decision.** "1B materially improves P3" holds only if the R2 CI excludes 0 in the strict variant **and** R1 replicates. Anything else is reported as "no material improvement".

## Qualification at both sizes (bounded)

Two GDN layers are pre-chosen: **8 and 24**. Each size encodes them with the frozen geometry.

- **Q1, reproducibility.** Repeat encodes of layer 8 must be bit-identical (max \|Δ\| ≤ 1e-3 × token std).
- **Q2, symmetry.** Two function-preserving permutations, each applied to every head of the layer.
  - (a) Key dimensions: the same π_k on the rows of every q_k and k_k. The conv1d q/k channels, not encoded, are permuted alike.
  - (b) Value dimensions: the same π_v on the rows of every v_j and z_j. The shared `ssm_norm` weight, the conv1d v channels and the matching `ssm_out` columns, none of them encoded, are permuted alike.
  - Function preservation is checked numerically in float64 on real weights of one head, with a gated delta-rule reference.
  - Two measures are reported.
    - The per-head strict-embedding displacement divided by `D_between`, the median pairwise strict-embedding distance among the layer's 32 heads. The B4 thresholds apply: pass < 0.5, narrow 0.5–1, stop ≥ 1.
    - The change in held-out predicted log10 h0. The model is fit on the other 29 layers' unpermuted heads, with Theta-only and conv+Theta strict blocks. The change is divided by the within-layer SD of log10 h0.
- **Q3, metadata.** Zero LAPE vs the frozen `v_proj` string for every strict role of the two layers. Displacement is divided by `D_between`.
- **Q4, cost.** Encode seconds per window and peak RSS.
- **Interpretation.** Size improves symmetry or metadata robustness only if the 1B median ratio is below 0.5 × the 200M median, or crosses a B4 threshold downward.

## Budget and stopping

1,470 windows are expected for the full 1B GDN set. The projected cost is about 2.3 s per window, about 56 minutes.

Before the full run, encode two windows and time them. If the measured encode cost exceeds 4 s per window, stop and report rather than run.

No latent optimization or editing. Qwen4 is never executed; its weights are only read into bounded in-memory copies.
