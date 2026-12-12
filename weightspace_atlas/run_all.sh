#!/usr/bin/env bash
# Cartography III — learned weight-space atlas. CPU only; Theta encoder/decoder only; no Qwen4 execution.
# Prerequisite: external/theta-src @ c9470aa (read-only reference) and external/hf/theta-200M @ 1ca50ef0
# (see manifest/theta_checkpoints.v1.json for hashes). Threads: WSA_THREADS (default 16).
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=""
PY=(uv run --project . python -I)
"${PY[@]}" scripts/gguf_adapter.py            # §7 adapter verification
"${PY[@]}" scripts/stage_a_contract.py        # Stage A contract + cost
for s in b1 b2 b3 b4 b5 b6; do "${PY[@]}" scripts/stage_b_controls.py "$s"; done
"${PY[@]}" scripts/recruitment.py             # §11 profiles + §7 rule (existing captures only)
"${PY[@]}" scripts/stage_c_experts.py         # Stage C + P1 (+ §9 baselines)
"${PY[@]}" scripts/stage_d_gdn.py             # Stage D + P3
"${PY[@]}" scripts/stage_e_hc.py              # Stage E + P4
"${PY[@]}" scripts/stage_e_uncertainty.py     # P4 bootstrap intervals (from saved units)
"${PY[@]}" scripts/stage_f_engram.py          # Stage F (contract-only; --full not run)
# Addendum A1 (user-authorized, PROTOCOL_ADDENDUM_1B_GDN.md): Theta-1B replication of P3 only
"${PY[@]}" scripts/fetch_theta.py 1B          # 3.77 GB, pinned revision, sha256-verified
"${PY[@]}" scripts/size_gdn.py qualify 200M
"${PY[@]}" scripts/size_gdn.py qualify 1B     # stops if encode > 4 s/window
"${PY[@]}" scripts/stage_d_gdn.py 1B
"${PY[@]}" scripts/size_gdn.py compare
# Addendum A2 (PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md): GDN timescale follow-up at Theta-200M
"${PY[@]}" scripts/gdn_followup.py roles      # F1 role ablation (existing BF16 latents)
"${PY[@]}" scripts/gdn_followup.py encode     # F2 encodes: stock q4 + plain requant Q4_K
"${PY[@]}" scripts/gdn_followup.py quant      # F2 analysis
# Optional, user-authorized GPU benchmark (PROTOCOL §10 item 14); needs .venv-gpu (torch 2.15.0 CUDA build) and an idle GPU:
#   WSA_THREADS=4 WSA_DEVICE=cuda .venv-gpu/bin/python -I scripts/gpu_benchmark.py encode
#   "${PY[@]}" scripts/gpu_benchmark.py compare
"${PY[@]}" scripts/manifests.py
"${PY[@]}" scripts/mri_export.py              # §20 export (reads results only)
