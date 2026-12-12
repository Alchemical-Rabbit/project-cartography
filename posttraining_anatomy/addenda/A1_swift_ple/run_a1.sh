#!/usr/bin/env bash
# Cartography V Addendum A1 — complete Swift Engram table equality (PROTOCOL_ADDENDUM.md). CPU only, no inference.
# Re-run from posttraining_anatomy/addenda/A1_swift_ple/. With the A1 cache present (external/a1/bytes/) no payload is
# re-fetched; a cold run fetches the 2,407,003,381-byte residual within the 3 GiB A1 allowance and never writes
# Cartography V's ledger or cache.
set -euo pipefail
cd "$(dirname "$0")"
PY="../../../weightspace_atlas/.venv/bin/python -I"
export CUDA_VISIBLE_DEVICES=''
mkdir -p logs
for step in preflight residual wholefile acquire compare context; do
  ionice -c3 nice -n 10 $PY scripts/verify_swift_ple.py "$step" 2>&1 | tee "logs/$step.log"
done
ionice -c3 nice -n 10 scripts/a1_crosscheck.sh 2>&1 | tee logs/crosscheck.log   # independent coreutils/standalone check
ionice -c3 nice -n 10 $PY scripts/a1_certificate.py 2>&1 | tee logs/certificate.log
