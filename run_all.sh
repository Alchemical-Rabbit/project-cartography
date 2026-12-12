#!/usr/bin/env bash
# Reproduce every cartography result from scratch. CPU only; no model inference; no GPU.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-32}"
uv sync --quiet
for s in inventory state_anatomy engram_verify_native engram_gates_population engram_static \
         streams_structure hc_pathways recurrent_timescales make_figures; do
  echo "== $s"
  uv run python "scripts/$s.py" > "results/$s.log" 2>&1
  tail -n 3 "results/$s.log"
done
