# Cartography III — learned weight-space atlas (Theta)

This sub-project asks whether the Theta weight-space autoencoder (weightspacelabs, MIT) reveals computational organization in Qwen4-35B-A3B that conventional weight statistics do not. It runs CPU only. Only Theta's encoder and decoder are executed. Qwen4 and every other language model are never executed.

| Path | What |
|---|---|
| `PROTOCOL.md` | Frozen protocol (rosters, geometry, metadata rules, primary tests, thresholds). §10 is the deviations log. |
| `PROTOCOL_ADDENDUM_1B_GDN.md` | Addendum A1 (user-authorized): Theta-1B replication of P3 on GDN heads, frozen before any 1B latent. |
| `PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md` | Addendum A2 (user-requested): which projection carries the P3 increment; stability under quantization. |
| `REPORT.md` | Results and the 12 required answers (§23). |
| `HANDOFF.md` | State, how to resume, open items. |
| `proposals.json` | Prioritized future studies (Stage G, §17–§19, routing acquisition spec). |
| `vendor/theta_core/` | Upstream Theta core @ `c9470aa`, unmodified, read before execution (`vendor/VENDORED.md`). |
| `scripts/theta_runtime.py` | Offline Theta loader, encode/decode, deterministic posterior mean. |
| `scripts/gguf_adapter.py` | Read-only GGUF→Theta adapter: exact logical slices with byte provenance, verified against HF. |
| `scripts/lape_rules.py` | Frozen metadata (LAPE) selection rules. Every string is an existing store entry. |
| `scripts/features.py` | Conventional features, matched random projection, grouped-CV ridge, permutation increment test. |
| `scripts/stage_*.py` | Stages A–F. |
| `scripts/stage_e_uncertainty.py` | P4 bootstrap intervals recomputed from the saved Stage E units. |
| `scripts/fetch_theta.py` | Pinned, hash-verified Theta checkpoint download (used for 1B only). |
| `scripts/size_gdn.py` | Addendum A1: GDN symmetry/metadata qualification at 200M and 1B; 1B vs 200M comparison. |
| `scripts/gpu_benchmark.py` | User-authorized Theta-1B encoder benchmark on the GPU; CPU/GPU agreement (timing only). |
| `scripts/gdn_followup.py` | Addendum A2: role ablation (F1) and quantization stability (F2) of the GDN timescale signal. |
| `scripts/recruitment.py` | Routing profiles from released captures only. |
| `scripts/manifests.py`, `manifest/` | Theta checkpoint/source manifests and hashes of the subject bytes read. |
| `scripts/mri_export.py`, `export/weightspace_atlas_v1/` | `mri.weightspace_atlas/1` export (MRI itself is not modified). |
| `results/` | Every measured number, with provenance; `resources.jsonl` holds per-run wall/CPU/RSS. |
| `external/` (git-ignored) | Theta source clone, pinned HF checkpoint files, derived latent caches. |

## Reproduce

```bash
cd weightspace_atlas
uv sync                                   # CPU torch from the pytorch-cpu index (pyproject.toml)
# Pinned inputs under external/: theta-src @ c9470aa; hf/theta-200M @ 1ca50ef0 (hashes in manifest/)
./run_all.sh                              # WSA_THREADS=16 by default
```

Run every script as `uv run --project . python -I scripts/<name>.py`. With `-I`, each script inserts its own directory into `sys.path` before importing the shared modules.

## Policy

- CPU by default: `CUDA_VISIBLE_DEVICES=''` is forced before torch is imported. The one exception is the user-authorized Theta-1B encoder benchmark (`WSA_DEVICE=cuda`, separate `.venv-gpu`, `scripts/gpu_benchmark.py`; PROTOCOL §10 item 14). Its latents are used only for timing and CPU/GPU agreement, never for results.
- Threads are bounded: torch, BLAS and OpenMP pools are capped at `WSA_THREADS`.
- No Qwen4 or other subject-model inference, including Qwen3-Embedding-8B, the model behind Theta's LAPE metadata.
- Qwen4 weights are only memory-mapped and copied into bounded in-memory arrays. No dense F32 copy is made, and no checkpoint is modified.
- No routing observation is generated. Only released Phase III/IV (and, descriptively, Phase V and MRI temporal) captures are read.
- No sealed population and no Phase IX-O outcome is read.
- Downloaded third-party bytes stay in `external/`. Only reviewed code is executed.
