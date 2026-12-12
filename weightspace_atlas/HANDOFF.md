# Cartography III — handoff

**State.** Complete. All runs finished and the reports are written. Everything is committed on branch `weightspace-atlas` and pushed to `origin`. It is not merged into `main`. The branch is `weightspace-atlas` (project-cartography), and all work is under `weightspace_atlas/` plus two lines in the repo `.gitignore`.

## What exists

| Item | Where |
|---|---|
| Frozen protocol, sha256 `f5355d99…a5bc94` (§10 appended after the runs) | `PROTOCOL.md` |
| Addendum A1, the user-authorized Theta-1B check of P3, sha256 `6bd8b16e…` | `PROTOCOL_ADDENDUM_1B_GDN.md` |
| Addendum A2, the user-requested GDN follow-up (role ablation, quantization stability), sha256 `411d2138…` | `PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md` |
| Results, with the 12 answers in §15 | `REPORT.md` |
| Every measured number (protocol, script and git hashes, resources) | `results/*.json`, `results/resources.jsonl` |
| Manifests: Theta checkpoints and source, subject byte ranges | `manifest/*.v1.json` |
| MRI export (`mri.weightspace_atlas/1`) | `export/weightspace_atlas_v1/` |
| Prioritized proposals | `proposals.json` |
| Pipeline | `run_all.sh`, run in order |
| Optional GPU env (torch 2.15.0 CUDA build) for the user-authorized Theta encoder benchmark; git-ignored | `.venv-gpu/`, `scripts/gpu_benchmark.py` |

## Git-ignored and regenerable (`external/`)

| Path | Contents | Size |
|---|---|---|
| `external/theta-src/` | Upstream clone @ `c9470aa` | — |
| `external/hf/theta-200M/` | Theta-200M model (0.86 GB) plus the shared metadata (LAPE) store (1.6 GB) | 2.5 GB |
| `external/hf/theta-1B/` | Theta-1B model; uses the 200M directory's LAPE store, which is byte-identical | 3.77 GB |
| `external/cache/{200M,1B,1B-cuda}/` | Latent caches (`1B-cuda`: GPU latents, used only for timing and agreement) | — |

- **Hashes.** Every file is hashed in `manifest/theta_checkpoints.v1.json`.
- **Caches.** Delete them to force re-encoding. The results do not depend on them: B1 and Addendum Q1 showed bit-identical repeat encodes.
- **Not fetched.** Theta-3B, 13.1 GB, was never downloaded.

## Resume or extend

```bash
cd weightspace_atlas && uv sync
uv run --project . python -I scripts/<stage>.py      # always -I; WSA_THREADS caps all thread pools (default 16)
```

- **Stage F full mode** (`stage_f_engram.py --full`). The 7 × 64-row Engram population atlas. Its populations are defined and frozen in the script. It is **not recommended**: Stage F found Theta unsuitable for individual rows.
- **P2.** Needs new routing data, which this assignment could not generate. Follow `proposals.json → routing_acquisition_spec`, and only on Astra's schedule. Once the data exist, `recruitment.py` re-evaluates the §7 rule unchanged.
- **GDN line.** The best-supported line. The Addendum A2 follow-up is done (REPORT §10a): the signal sits in v and z and survives quantization. The next step is Stage G on GDN heads of other checkpoints, which needs download authorization. Reuse `stage_d_gdn.py <size>`, `size_gdn.py` and `gdn_followup.py`, and keep the P3 design (held-layer CV, strict variant, matched random projection). Drop exact-zero statistics (`near_zero_frac`) from any conventional baseline that is compared across precisions (deviation 16).

## Open items and cautions

- **Not merged.** `weightspace-atlas` is pushed but not merged into `main`. The branch is based on the external-checkpoint commit `b370e8b`.
- **Permutation-pool CPU before Addendum A1.** The CPU time of the permutation-pool workers was not recorded before Addendum A1 (deviation 11). It is bounded by 16 single-threaded workers × wall time.
- **Theta is position-sensitive.** Do not read Theta distances between experts as functional similarity: they move 0.5–0.7 × D_between under exact hidden-unit permutations (B4). Any cross-checkpoint expert comparison (Stage G) needs alignment first.
- **The P3 strict increment is real but modest** (R² 0.20 → 0.27). It is a property of the learned code, not a mechanism claim.
- **GPU use was a one-off.** The RTX 4090 ran only Theta's encoder, after the user confirmed it was idle and authorized its use (deviation 14). It encodes about 26–28× faster than 16 CPU threads. Any future GPU use needs Astra's schedule. The default device stays CPU, and `WSA_DEVICE=cuda` must be set explicitly.
- **Read-only boundaries held throughout.** No Qwen4 forward pass was run, and no Phase IX-O outcome or sealed population was read. Nothing outside `project-cartography/weightspace_atlas/` (and `.gitignore`) was written.
