#!/usr/bin/env bash
# Cartography V — comparative post-training anatomy. CPU only; ranged reads only; 12 GiB payload budget enforced in
# scripts/pa_common.fetch. Re-running reuses the byte cache under external/ (git-ignored) and the Xet plan cache.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=''
PY="../weightspace_atlas/.venv/bin/python -I"
S=scripts

# Stage A/B (metadata only; before the protocol freeze)
$PY $S/stage_a_registry.py
$PY $S/stage_b_correspondence.py
$PY $S/identity_map.py
$PY $S/acquisition_plan.py

# Acquisition (PROTOCOL.md §ACQ order; acquire.py refuses to run if the frozen protocol prefix changed)
for ph in V P F1 F2 F3 H F5 F4 F6 F7 H; do $PY $S/acquire.py $ph; done

# Analysis
$PY $S/stage_cd_scope.py
$PY $S/stage_e_anatomy.py
$PY $S/stage_f_alignment.py
$PY $S/stage_lr_lowrank.py
$PY $S/stage_g_temporal.py
$PY $S/stage_q_quant.py
$PY $S/stage_z_summary.py
$PY $S/mri_export.py
