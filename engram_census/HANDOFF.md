# HANDOFF — Project Cartography II (Engram address census)

**State:** complete static census. CPU only. No model inference, no GPU, no runtime or checkpoint change. Full write-up: `REPORT.md`. This file covers what exists, how to use it, and what is still open.

## What exists

| path | content |
|---|---|
| `scripts/census_common.py` | Constants, vectorized native addressing (`contexts_np`, `rows_np`), prefix keys, store I/O, provenance. Reuses `../scripts/engram.py` and `carto_common.py`. |
| `scripts/build_*_corpus.py` | Assays (dev realizations, archived IDs, oracle-labelled spans), historical Vivisection (sealed paths refused), reference (WikiText-2 test, CPython stdlib, npm JS). |
| `scripts/enumerate_addresses.py` | rows / contexts / prefix keys per position, plus verification against 829 native snapshots. |
| `scripts/access_stats.py`, `overlap.py` | §6–§9 distributions, weighting, scaffolding, collisions, cross-task overlap. |
| `scripts/minimal_pairs.py`, `surface_forms.py` | §10–§11 counterfactual and surface-form address geometry. |
| `scripts/table_stream.py`, `geometry.py` | §12–§13, §17 full-table head statistics, row geometry, projected values, replacement diagnostics, gate join. |
| `scripts/ple25_fetch.py`, `ple25_verify.py`, `iq4nl_replica_check.py`, `ple25_coverage.py` | §14–§15 PLE25 verification and coverage. |
| `scripts/retention_sim.py` | §16 dev/eval origin-split retention curves. |
| `scripts/logebo_check.py` | §20 static checks for the LoGebo addendum. |
| `scripts/future_experiments.py` | §18–§19 comparison groups and protocol (proposal). |
| `scripts/mri_export.py`, `export/SCHEMA.md` | §21 versioned export (`export/engram_census_v1/`) and corpus manifest (`manifest/corpus_manifest.v1.json`). |
| `scripts/make_census_figures.py` | `figures/*.png`. |
| `run_all.sh` | All stages in order. |
| `data/`, `external/` | Git-ignored. Derived arrays (1.5 GB) and cached third-party slices (≈ 137 MB). Regenerate with `run_all.sh`. |

## Key numbers to carry forward

- Assays: 564,417 distinct rows (0.35% of the table). Top 1% → 67% of lookups; scaffold 27% of lookups.
- Historical: 1.35 M rows (0.84%). Reference: 4.27 M rows (2.7%).
- Edits change rows only within two tokens. Renames move 3–42% of addresses; answer-changing edits move 0.7–5.5%.
- PLE25: bytes, rank and anchors verified. 25.0% per head. Main shard differs only in blk.40. Fallback recipe not reproducible from our bytes.
- PLE25 coverage of assay lookups: 27.8% (uniform 25%). Chat scaffolding 86–100%, WikiText prose 68.9%. Minimal-pair head contrast collapses in 54–64% of changed lookups.
- Retention: a 1%-of-table mask ranked on dev origins keeps 97.4% of held-out assay lookups. Cross-task ranking at 25% keeps 48.5%; PLE25 27.8%.
- Block-0 write weights: streams 0–2 < 0.001 for 99.7% of token events; stream 3 median 0.059. This corrects Cartography I §3.2 (erratum in REPORT §17).

## For the coordinator

- **Astra / Phase IX-Q.** Nothing here assumes which assays qualify. The §19 protocol consumes Astra's qualified list when it exists. Comparison groups (`results/future_experiments.json`) are ready as row lists with matched controls.
- **Gemini / MRI.** The export follows `export/SCHEMA.md`. Its evidence classes map onto MRI's nine. Suggested addition: a `hypothetical_static_diagnostic` class. MRI was not modified.
- **Kimi.** The failed cardinality probes were not reopened. No per-stream cardinality regression was run.
- **PLE25.** External artifact, not authorized as a replacement model. Hazard: the bitmap alone on our stock table would be accepted in unpacked mode and read padding rows as fallbacks (REPORT §9).

## Open items / caveats

1. The PLE25 fallback rows match head means only at IQ4_NL precision. To identify the exact recipe (averaging set, precision, imatrix), ask the author or fetch their build script; do not guess.
2. The main-shard comparison is a bounded window check (16 KiB start/mid/end of every tensor), not a full-shard hash.
3. PLE25's calibration corpora are unpublished. Its WikiText-2 evaluation overlaps our reference prose source.
4. The gate join covers 6,328 dependent snapshot positions (Phases IV–VI). The frequency/gate correlations are descriptive.
5. Surface-form controls use 48 items per family and one base rendering (Python / comment / raw).
6. The alias/copy analysis covers binding statements. The "aliasing vs copying" overlap category is the binding statement only.

## Proposed next steps (need authorization)

- Capture `ple_gate-1` / `ple_conv_out-1` and `hc_inject-L` (Cartography I A0/E1) before any replacement experiment, so direct and conv paths can be separated.
- Run the §19 arms on Phase IX-Q-qualified assays, with origin-level bootstrap and pre-registered thresholds on the dev half.
