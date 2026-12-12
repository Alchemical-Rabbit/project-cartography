# Cartography IV — handoff

**State.** All registered stages (A–G) ran, plus one labelled exploratory analysis. The report, the AR-Prime
proposal and the MRI export are written.

- Branch `temporal-coadaptation` (project-cartography), based on `weightspace-atlas` / `main` @ 2e1eb5b.
- **Nothing is committed or pushed yet.** Commit only on request, after the privacy grep in "Before
  committing".
- All work is under `temporal_coadaptation/`, plus two lines in the repo `.gitignore`.

## What exists

| item | where |
|---|---|
| Frozen protocol. sha256 `735d0f9c…` covers its first 22,664 bytes; deviations D1–D6 are appended in §K | `PROTOCOL.md`, `results/protocol_freeze.sha256` |
| Results, and the 12 answers to §17 | `REPORT.md` §10 |
| Proposed AR-Prime training study (not run) | `AR_PRIME_TEMPORAL_COADAPTATION_PROPOSAL.md` |
| Every measured number, each with provenance (script/protocol hashes, git head, resources, `protocol_frozen_prefix_ok`) | `results/*.json` |
| Frozen Qwen4-fitted predictors (standardization, PCA, ridge coefficients) | `results/stage_f_frozen_models.npz` |
| Per-run resources (cumulative per process) | `results/resources.jsonl` |
| Logs, including the two failed runs (D2, D6) | `results/logs/` |
| MRI export (`mri.temporal_coadaptation/1`) | `export/temporal_coadaptation_v1/` |
| Full re-run, in order | `run_all.sh` |

## Second subject and bytes

- **Model.** `Qwen/Qwen3-Next-80B-A3B-Instruct` @ `9c7f2fbe84465e40164a94cc16cd30b6999b0cc7` (Apache-2.0).
  Only these four GDN tensors per layer were range-read, for 36 layers:
  - `linear_attn.in_proj_qkvz`
  - `linear_attn.in_proj_ba`
  - `A_log`
  - `dt_bias`
- **Diagnostic.** One 16 MiB tensor of `Qwen/Qwen3.5-35B-A3B` @ `2508b243…` (layer 0 `in_proj_z`), for the
  lineage diagnostic only.
- **Size.** 1.726 GiB fetched in total (`external/fetch_log.jsonl`, with per-range sha256). No full
  checkpoint was downloaded, and no remote code was fetched or executed.
- **Hashes.** Per-tensor sha256 are in `results/stage_d_subject.json`.
- **Pinned native sources.** llama.cpp @ `f7c9e791…`, with file hashes: `qwen3next.cpp`, `qwen4exp.cpp`,
  `delta-net-base.cpp`, `conversion/qwen.py`.

## Git-ignored and regenerable (`external/`)

| path | contents | size |
|---|---|---|
| `external/qwen3next/` | range-read tensor bytes (cache keyed by byte range) | 1.8 GB |
| `external/qwen35moe/` | lineage-diagnostic tensor; `pinned_revision.txt` | 17 MB |
| `external/cache/` | Theta latents (I/Z/S/R for Qwen4; P for Qwen3-Next) and static features per layer and precision | 130 MB |
| `external/fetch_log.jsonl` | every HTTP range: URL, revision, bytes, sha256 | |

- The Qwen4 P latents are read from Cartography III's cache: `weightspace_atlas/external/cache/200M/gdn/`.
- Deleting `external/cache` forces recomputation. Encodes are bit-identical on repeat (Stage A
  reproducibility, at 8 and 16 threads).

## Resources (CPU only; GPU not used)

- **Compute.** About 30 CPU-hours over about 2.2 process-hours of wall time (concurrent jobs, at most two
  16-thread processes plus one 8-thread process). Peak RSS 4.7 GiB.
- **Largest item.** The Qwen4 I/Z/S/R Theta encodes: one process, 4,141 s wall, about 16.5 CPU-hours,
  8,640 windows.
- **Reading `resources.jsonl`.** Records are cumulative per process, so where one process wrote several
  files, take the last record. `static_qwen4_bf16.json` was first computed at 314 s; its later 1.7 s
  record is a cache hit.

## Re-run

```bash
cd temporal_coadaptation && ./run_all.sh        # CPU only; uses ../weightspace_atlas/.venv; python -I everywhere
```

- Without caches, the full re-run takes about 2.5 h of wall time at 16 threads, plus about 1.7 GiB of range
  reads.
- `run_all.sh` checks the frozen files and the protocol's frozen prefix first.

## Open items and follow-ups (none started)

1. **AR-Prime proposal.** This is the recommended next experiment: arms B and C, 5 seeds each. It needs its
   own preregistration and GPU authorization inside AR-Prime.
2. **Instrument.** Theta-200M role attribution was unstable (S2). Any future role-level Theta question needs
   a window design that does not change attended context: for example an attention mask over padding.
   That means a change to upstream Theta code and is out of scope here.
3. **A third checkpoint from an unrelated lab** with a compatible GDN layout. None was found with identical
   geometry. Qwen3.8-Flash-Next (hidden 2560, 48 value heads) would need a re-geometry rule, not frozen
   transfer.
4. **Erratum for Cartography III** (recorded here; Cartography III files are not modified). Its `size_gdn`
   float64 reference used silu for Qwen4's output gate, whose native gate is sigmoid. No conclusion changes.

## Before committing

- Run `grep -rIn -e "$HOME" -e "$USER" -e "$(git config user.email)" --exclude-dir=external temporal_coadaptation .gitignore`.
  It must return nothing. Results JSON and the export already replace the home path with `~`.
- Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
