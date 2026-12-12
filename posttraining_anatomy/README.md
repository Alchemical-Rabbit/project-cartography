# Cartography V — comparative anatomy of reasoning-efficiency post-training (`posttraining_anatomy/`)

CPU-only, read-only static census of what two released Qwen4-35B-A3B derivatives — Swift (`ukisai`, `b4be5d49`) and
ThinkingCap (`bottlecapai`, `9273e6f8`) — actually changed relative to the pinned stock (`c93e56b8`). It uses exact BF16
comparisons, Xet chunk identity and bounded HTTP range reads (11.75 GiB of a 12 GiB budget). It does not run inference or
training.

| File | Contents |
|---|---|
| `PROTOCOL.md` | frozen analysis plan (prefix hash in `results/protocol_freeze.sha256`), deviations in §K |
| `REPORT.md` | all results and the 18 answers required by §27 |
| `HANDOFF.md` | state, re-running, open items |
| `SWIFT_MODIFICATION_SCOPE.md`, `THINKINGCAP_MODIFICATION_SCOPE.md` | per-derivative scope verdicts |
| `TEMPERANCE_COMPONENT_SELECTION_HANDOFF.md` | prioritised LoRA/component configurations for Temperance (no training authorised) |
| `NATIVE_COMPARATIVE_ACQUISITION_PROPOSAL.md` | proposed native measurement for Gemini/Astra (not run) |
| `ARTIFACT_REGISTRY.json`, `TENSOR_CORRESPONDENCE.json` | pinned artifacts, HF↔GGUF correspondence with transforms |
| `results/` | one JSON per stage, each with provenance; `resources.jsonl` |
| `export/posttraining_anatomy_v1/` | Project MRI export (`mri.posttraining_anatomy/1`) |
| `scripts/` | `pa_common` (paths, ranged fetch + ledger + budget), `xet_identity`/`identity_map` (Xet chunk identity), `acquisition_plan`/`acquire` (phased bounded reads), `anatomy`/`metrics` (component map, delta metrics), `stage_*.py` (registered stages), `mri_export.py` |
| `external/` | **git-ignored**: fetched byte ranges, fetch ledger, Xet plans, SVD/feature caches (regenerable) |

Headline: Swift's release changes exactly the 130 QSA/GDN computational projections. ThinkingCap's changes those 130 plus
GDN `in_proj_a/b` and the shared experts, and it carries the pre-update stock MTP. Neither changes GDN timescales, routers,
hyper-connections or Engram. The two updates are mutually orthogonal and high-rank. See `REPORT.md` §0.
