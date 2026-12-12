#!/usr/bin/env bash
# Cartography IV — full re-run, CPU only. Run from temporal_coadaptation/.
# Requires: weightspace_atlas venv + Cartography III caches (Theta-200M, Qwen4 GGUF adapters), network for the
# pinned Qwen3-Next range reads (~1.7 GiB into external/, git-ignored). Order matters: C writes the S4 flag read by G.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" WSA_THREADS="${WSA_THREADS:-16}"
PY="../weightspace_atlas/.venv/bin/python -I"
# frozen files: geometry/tc_data/tc_stats must match exactly; PROTOCOL.md is append-only after §K (first 22664 bytes frozen)
grep -v "^[0-9]\{4\}-" results/protocol_freeze.sha256 | grep -v PROTOCOL.md | sha256sum -c - || echo "WARNING: frozen scripts differ from the freeze record; see PROTOCOL.md §K"
[ "$(head -c 22664 PROTOCOL.md | sha256sum | cut -d' ' -f1)" = "$(grep PROTOCOL.md results/protocol_freeze.sha256 | cut -d' ' -f1)" ] && echo "PROTOCOL.md frozen prefix: OK" || echo "WARNING: PROTOCOL.md frozen prefix changed"
# Stage D — second subject: ranged reads + verification (writes results/stage_d_subject.json)
$PY scripts/stage_d_subject.py fetch
$PY scripts/stage_d_subject.py verify
# encodes and static features (cached under external/cache/)
$PY scripts/encode_all.py theta qwen4 I,Z,S,R bf16 all
$PY scripts/encode_all.py repro
for p in bf16 q4 rq_Q4_K; do $PY scripts/encode_all.py static qwen4 $p all; done
$PY scripts/encode_all.py static qwen3next bf16 all
$PY scripts/encode_all.py theta qwen3next P bf16 all
for p in rq_Q8_0 rq_Q4_K; do $PY scripts/encode_all.py static qwen3next $p roster; done
# analyses
$PY scripts/stage_a_roles.py
$PY scripts/stage_b_pairs.py
$PY scripts/stage_c_baselines.py
$PY scripts/stage_e_replication.py
$PY scripts/stage_f_transfer.py
$PY scripts/stage_x_exploratory.py     # exploratory, labelled; no p-values
# Stage G: Qwen3-Next roster Theta encodes only if C2 passed (stop rule S4)
if $PY -c "import json,sys; sys.exit(0 if json.load(open('results/stage_c_baselines.json'))['C2_reading']['stop_rule_S4_triggered'] else 1)"; then
  echo "S4 triggered: skipping Qwen3-Next quantized Theta encodes"
else
  for p in rq_Q8_0 rq_Q4_K; do $PY scripts/encode_all.py theta qwen3next P $p roster; done
fi
$PY scripts/stage_g_precision.py
$PY scripts/mri_export.py
