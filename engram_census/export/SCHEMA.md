# `mri.engram_census/1` — export envelope for Project MRI

Produced by `engram_census/scripts/mri_export.py` from `engram_census/results/*.json` (no recomputation).
Directory: `export/engram_census_v1/`. `manifest.json` lists every file with its SHA-256, size, section,
census class and MRI evidence class, plus the implementation hashes and provenance.

## Envelope (every file)

```json
{
  "schema": "mri.engram_census/1",
  "census_version": "engram-census/1.0",
  "section": "ple25_coverage",
  "census_class": "measured_distribution",
  "evidence_class": "descriptive_statistic",
  "sources": [{"path": "engram_census/results/ple25_coverage.json", "sha256": "…"}],
  "data": { … }
}
```

- `data` lists are capped at 200 entries; a capped list ends with `{"_truncated": <n omitted>}`.
  Nothing is resampled to fit.
- `provenance` blocks are dropped from `data` (they remain in the source results).

## Class mapping (census → MRI `mri/evidence.py`)

| census_class | MRI evidence_class | used for |
|---|---|---|
| verified_static_fact | static_checkpoint_parameter | addressing config, table statistics, PLE25 bytes/bitmap/patch checks |
| measured_distribution | descriptive_statistic | address distributions, overlap, minimal pairs, surface forms, PLE25 coverage, retention |
| reconstructed_static_value | reconstructed_computation | row geometry, static projected values, gate join, block-0 write weights |
| hypothetical_replacement_diagnostic | exploratory_interpretation | static replacement diagnostics (PLE25 fallback rows and labelled hypothetical controls) |
| proposed_experiment | proposed_experiment | comparison groups and the future native protocol |
| oracle_label | oracle_ground_truth | assay dependency classes used to label spans |

Proposal for Gemini: add a dedicated `hypothetical_static_diagnostic` class so that replacement diagnostics are not
folded into `exploratory_interpretation`; until then the `census_class` field carries the distinction.

## Sections

| file | key fields |
|---|---|
| corpora | per store: sequences, tokens, populations, source repo/commit, tokenizer, content hashes |
| addressing | multipliers, head offsets/sizes, hash/table/padding rows, verification (native fixtures, scalar vs vectorised) |
| table_head_stats | per head: row count, mean norm, head-mean norm, PLE25 kept/dropped mean norms, norm histogram |
| per_head_and_concentration | per population: distinct rows (pooled/bigram/trigram), contexts, fraction of table; pooled metrics under event / prefix / origin / content-only weighting; per-head metrics |
| frequency_curves | cumulative lookup share vs top rows (fraction of distinct and of full table), event and origin weighting |
| scaffold_attribution | per region: lookup share, distinct rows, share of cross-origin reuse |
| collisions | per head: observed vs uniform-hash expected collided contexts, lookup share on collided rows |
| overlap_matrices | category sizes; full-population Jaccard / weighted Jaccard / containment / event coverage (bigram, trigram; all vs content-only); matched-subsample Jaccard with 2.5–97.5% bands |
| minimal_pairs | per family: changed lookups, context-changed positions, conv-support footprint, retokenization, attribution to dependency classes, static value cosines; alias/copy context recurrence |
| surface_forms | per family × transform: token edit size, novel-row shares, row Jaccard, far-change check; value change at aligned changed positions |
| row_geometry | per row class × order: norms, head-mean alignment, pairwise cosine, participation ratio, Q4 vs BF16 error |
| projected_values | per position group: e norm, value RMS, bigram/trigram value shares, key stream cosines; gate join summary |
| replacement_diagnostics | per group × arm: e / value / conv-input-direction / key cosines, value norm ratio, value cos by missing-head count |
| ple25_verification | identity, bitmap, rank/bytes, fallbacks (+ requantization check), patch static analysis, main-decoder windows, llama.cpp relation |
| ple25_coverage | per group / region / role span: retained events, distinct rows, all-16 / any-missing, missing histogram; minimal-pair contrast |
| retention_simulation | split sizes; per target × basis × budget: global / per-head / order-balanced / random / task-specific / cross-task (+ PLE25 at 25%) |
| logebo_static_check | coordinator vs LoGebo vs ours: L0 inject, LM-head and MTP norms; block-0 write-weight distribution |
| future_experiments | comparison row groups with matched controls; protocol (proposal only) |
