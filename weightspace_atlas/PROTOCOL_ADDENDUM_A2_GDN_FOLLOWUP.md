# Addendum A2 — GDN timescale follow-up at Theta-200M (frozen before its analyses)

**Status.** User-requested follow-up (2026-12-12) to the one positive primary result. P3 strict: Theta increment over conventional +0.069 (p = 0.002), replicated at Theta-1B (+0.037).
- This is post hoc with respect to PROTOCOL.md and is logged as deviation 15.
- The P3 results are known. The role-level and quantization results below were not computed before this file was frozen.
- No primary conclusion of PROTOCOL.md or Addendum A1 changes because of this addendum.

## Fixed elements

Everything is identical to P3 (PROTOCOL.md §6) unless stated:
- **Instrument.** Theta-200M (pinned), CPU fp32, posterior mean.
- **Units.** The 960 value heads.
- **Target.** log10 h0 at alpha = 0, from the Cartography II recomputation.
- **CV.** Held-layer outer CV (`layer mod 5`) and inner grouped CV.
- **Model.** Ridge, with ≤ 16 PCA components per block fitted on training folds only.
- **Increment test.** 500 permutations of the added block.
- **Intervals.** Layer-bootstrap 95% CIs (2000 draws, seed 0).
- **Variant.** Strict (q, k, v, z) is primary throughout. Never used: `ssm_a`, `ssm_dt`, conv1d, `ssm_norm`, `ssm_out`, beta and alpha.

## F1 — which projection carries the increment (BF16, existing latents)

- **F1a, single role.** For each role r ∈ {q, k, v, z}, test the Theta block of role r alone (pooled, 128-d) over the full strict conventional block, as in P3.
  - 4 tests of 500 permutations each, Holm-corrected across the 4.
  - Matched control: the random-projection block of role r over the same base (200 permutations).
- **F1b, leave one role out.** ΔR² = R²(conv + Theta[all four]) − R²(conv + Theta[three roles without r]), with a paired layer-bootstrap CI.
- **Reading.** Role r *carries* increment if its F1a Holm-adjusted p < 0.05 and its F1b CI excludes 0. Roles that pass F1a but not F1b are *redundant carriers*. Roles that pass neither are *uninformative*. No role is interpreted mechanistically.
- **Secondary.** The same point estimates on the existing Theta-1B latents (no permutations).

## F2 — stability under quantization

Released quantizations available locally:
- **Stock UD-Q4_K_M (`q4`).** Its GDN q/k/v/z tensors are Q8_0. It is the only released file whose GDN tensors exist locally in full. Other releases (DASLab, DavidAU) hold only 4 KB sampled ranges, and downloads are excluded.
- **Plain requant Q4_K (`rq_Q4_K`).** ggml_quantize_chunk of BF16, imatrix = NULL. This is a harsher stress control. It is not a released file.

Each precision is encoded for all 30 GDN layers with the frozen geometry: 49 windows per layer, about 1,470 windows per precision. Conventional and random-projection features are recomputed from the quantized arrays.

- **F2a, displacement.** Per-head strict embedding shift from BF16, divided by D_between: the layer's BF16 median pairwise strict distance, computed separately for Theta, conventional and random projection. Report median and max. B-thresholds apply: < 0.5 is negligible relative to head differences.
- **F2b, P3 re-run within precision.** Conventional and Theta both come from the quantized arrays. Report the increment of Theta over conventional (500 permutations).
- **F2c, cross-precision transfer.** Every fold's model is trained on BF16 features of the training layers and predicts held-out layers from quantized features. Report R²(conv + Theta). Paired difference vs BF16→BF16 with a layer-bootstrap CI.
- **Decision (stock `q4`).** The increment is *stable under the released quantization* if F2b's increment is positive with p < 0.05 **and** the F2c point loss is smaller than half the BF16 increment (0.034). `rq_Q4_K` is reported descriptively by the same metrics.
- **Recorded fact.** Whether the stock Q8_0 GDN bytes equal a plain Q8_0 requant of BF16, checked on all q/k/v/z rows of layer 0.

## Not in scope

- **Stage G on other checkpoints.** No GDN tensors are locally available, and downloads are excluded.
- **Theta-3B.**
- **Any GPU use.** The earlier authorization covered the Addendum A1 benchmark only.

## Budget

- About 2,940 CPU windows at about 0.41 s each, roughly 20 min.
- F1 and F2 analyses take about 10 min.
- Total about 30 min wall at `WSA_THREADS` = 16.
