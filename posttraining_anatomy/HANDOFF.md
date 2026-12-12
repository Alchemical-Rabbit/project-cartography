# Cartography V — handoff

**State.** Every registered stage ran (A–I, §11, §13, §15, §18), and the report, scope documents, Temperance handoff,
native-acquisition proposal and MRI export are written. No stopping rule fired. Deviations K1–K7 are appended to PROTOCOL §K.

- Branch `posttraining-anatomy` (project-cartography), based on `temporal-coadaptation` @ 6d63119. Pushed; not merged.
- All work is under `posttraining_anatomy/`, plus one line in the repo `.gitignore` (`/posttraining_anatomy/external/`) and
  one index line in the repo `README.md`.

## What exists

| Item | Where |
|---|---|
| Frozen protocol (SHA-256 `535788761946107416bb295665ee610522e452e1c85f5b934911f7f519074a92` over the first 20,472 bytes; §K appended after) | `PROTOCOL.md`, `results/protocol_freeze.sha256` |
| Findings and the 18 answers required by §27 | `REPORT.md` (§21) |
| Scope verdicts | `SWIFT_MODIFICATION_SCOPE.md`, `THINKINGCAP_MODIFICATION_SCOPE.md` |
| Temperance prioritised configurations (§20) | `TEMPERANCE_COMPONENT_SELECTION_HANDOFF.md` |
| Gemini/Astra native acquisition proposal (not run) | `NATIVE_COMPARATIVE_ACQUISITION_PROPOSAL.md` |
| Registry, correspondence | `ARTIFACT_REGISTRY.json`, `TENSOR_CORRESPONDENCE.json`, `results/stage_b_verification.json` |
| Equality/coverage ledger | `results/scope_{swift,tc}.json`, `results/scope_summary.json`, `results/scope_expert_units.json` |
| Delta atlas, concentration, alignment, low-rank, GDN, quantisation | `results/delta_atlas_*.json`, `concentration_atlas.json`, `gdn_head_deltas.json`, `alignment.json`, `lowrank.json`, `gdn_temporal*.json`, `timescale_dependence.json`, `quant_controls.json` |
| Acquisition records | `results/acquisition_plan.json` (roster SHA `7b07f524…`), `results/acq_*.json`, `results/identity_map_*.json` |
| Resources and open items | `results/resource_accounting.json`, `results/resources.jsonl`, `results/unresolved.json` |
| MRI export (`mri.posttraining_anatomy/1`, 12 sections, manifest with SHA-256 per file) | `export/posttraining_anatomy_v1/` |
| Logs | `logs/` |

## Re-running

`./run_all.sh` from `posttraining_anatomy/` runs A → B → identity maps → plan → acquisition (V P F1 F2 F3 H F5 F4 F6 F7 H) →
C/D scope → E → F → LR → G → Q → Z summary → MRI export, with `CUDA_VISIBLE_DEVICES=''` and
`../weightspace_atlas/.venv/bin/python -I`. Fetched bytes are cached under the git-ignored `external/bytes/` with a ledger at
`external/fetch_log.jsonl`. With a warm cache, cached ranges are served locally. The budget check in `pa_common.fetch`
(a running total seeded from the ledger) caps further densification: with the existing ledger only ≈ 0.25 GiB of budget
remains. A cold re-run re-fetches ≈ 11.75 GiB and is bounded by the same 12 GiB check. F7's residual block choice depends
on ledger state (PROTOCOL §K K4). Analysis
needs the read-only local stock at `/data/qwen4-reference/stock` and the local stock GGUFs resolved by `scripts/carto_common.py`.
Stage Q uses the pinned ggml library from the external-checkpoint study (`external_checkpoint/scripts/xc_common.py`).

## Open items (`results/unresolved.json`)

1. Routed-expert bytes not proven or read: Swift 14.08 GB (+1.51 GB MTP experts), ThinkingCap 4.23 GB. Closing them needs
   full ranged reads (≈ 15.6 GB for Swift) — beyond this assignment's budget — or publisher-side chunk hashes.
2. Swift Engram parts 120–127 (2.41 GB) and vision remainders: sampled-identical only.
3. Dynamic questions (recruitment, gating, Engram use, realised GDN decay): need native inference — see the proposal.
4. Training method of either release: undisclosed and not inferable from released weights.

## Constraints honoured

CPU only; no subject-model inference, training, adapter construction, merging, steering, recurrent-state or Engram
intervention; no complete quantised checkpoint; no dense F32 copy of a subject model; Theta not used; MRI and AR-Prime not
modified; downloads only into git-ignored `external/`, never executed; every payload response verified as an exact 206 range.

## Addendum A1 (2026-12-12, appended; the text above is unchanged)

Open item 2 is closed for the Engram table only. Swift Engram parts 120–127 were fetched in full (2,407,003,381 B, separate 3 GiB
A1 allowance and ledger `external/a1/fetch_log.jsonl`) and compared with stock. Every byte matches, and an independent whole-file LFS SHA-256
test agrees. Disposition **PASS**, see `addenda/A1_swift_ple/` (certificate, report, Gemini handoff). Vision remainders and
routed-expert bytes remain as listed above.
