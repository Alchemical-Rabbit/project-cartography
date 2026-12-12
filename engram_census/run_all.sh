#!/usr/bin/env bash
# Project Cartography II — Engram address census. CPU-only; no model inference, no GPU.
# Every stage reads archived token IDs, the immutable checkpoint (memory-mapped) and cached external
# slices; nothing downloaded is executed. Stages are idempotent and run in dependency order.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=''
PY="uv run python -I"
S=engram_census/scripts
run() { echo "== $*"; OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} $PY "$@"; }

run $S/ple25_fetch.py                 # cached ranged reads (refetches only missing files)
run $S/build_assays_corpus.py         # assays dev realizations -> data/assays.*
run $S/build_historical_corpus.py     # Vivisection archives (sealed paths refused) -> data/historical.*
run $S/build_reference_corpus.py      # WikiText-2 test, CPython stdlib, npm JS -> data/reference.*
run $S/enumerate_addresses.py         # rows/contexts/prefix keys + native-fixture verification
run $S/table_stream.py                # full-table per-head statistics (1M-row blocks)
run $S/access_stats.py dist curves scaffold collisions
run $S/overlap.py
run $S/minimal_pairs.py
run $S/surface_forms.py
run $S/ple25_verify.py
run $S/iq4nl_replica_check.py
run $S/ple25_coverage.py
run $S/retention_sim.py
run $S/geometry.py
run $S/logebo_check.py
run $S/future_experiments.py
run $S/make_census_figures.py
run $S/mri_export.py
