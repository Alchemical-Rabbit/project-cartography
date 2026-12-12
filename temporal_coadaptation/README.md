# Cartography IV — learned computational–temporal co-adaptation (`temporal_coadaptation/`)

CPU-only, read-only weight-space study. It asks whether the static recurrent half-life of gated-delta-rule
(GDN) value heads can be predicted from the geometry of their input projections, and how well that
prediction holds up. It extends the Cartography III GDN result (`../weightspace_atlas/`, P3 + Addenda A1/A2)
by testing it against stronger baselines, under alternative role encodings, on a second checkpoint, under
frozen transfer, and across numerical precision.

| file | what |
|---|---|
| `PROTOCOL.md` | frozen protocol (sha256 in `results/protocol_freeze.sha256`), registered tests §H, stop rules §I, deviations §K |
| `REPORT.md` | results and the §17 final assessment (12 questions) |
| `HANDOFF.md` | state, how to re-run, open items |
| `AR_PRIME_TEMPORAL_COADAPTATION_PROPOSAL.md` | proposed training study for AR-Prime (not run) |
| `run_all.sh` | full re-run, in order |
| `scripts/` | `tc_common` (paths, provenance), `q3n_source` (pinned Qwen3-Next range reads + layout), `geometry` (frozen augmented features), `tc_data` (encodes, static features, assembly), `tc_stats` (CV, nulls, bootstrap, frozen ridge), `stage_[a-g]_*.py` (registered stages), `stage_x_exploratory.py` (labelled exploratory), `encode_all.py`, `mri_export.py` |
| `results/` | one JSON per stage (each with provenance), `resources.jsonl`, logs, `stage_f_frozen_models.npz` |
| `export/temporal_coadaptation_v1/` | machine-readable export for Project MRI (`mri.temporal_coadaptation/1`) |
| `external/` | **git-ignored**: range-read Qwen3-Next tensors, fetch log, latent/static caches (regenerable) |

Run everything from this directory with `../weightspace_atlas/.venv/bin/python -I` and
`CUDA_VISIBLE_DEVICES=""`. No subject-model inference, weight modification, recurrent-state intervention or
training is performed anywhere in this directory.
