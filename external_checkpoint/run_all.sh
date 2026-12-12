#!/usr/bin/env bash
# External-checkpoint addendum: reproduce every result. CPU only; no inference; no GPU.
# Network: bounded HTTP range reads of the two pinned Hub revisions (cached in external/, git-ignored).
# Third-party templates are rendered only by sandboxed engines in resource-limited subprocesses;
# no downloaded code is executed.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
uv sync --quiet
for s in xc_headers xc_template xc_payloads xc_engram xc_engram_fullhash xc_daslab xc_hc_precision xc_findings; do
  echo "== $s"
  uv run --offline python -I "external_checkpoint/scripts/$s.py" > "external_checkpoint/results/$s.log" 2>&1
  tail -n 2 "external_checkpoint/results/$s.log"
done
