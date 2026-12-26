#!/usr/bin/env bash
# Independent cross-check sharing no code with verify_swift_ple.py: stock payload SHA-256 via coreutils (dd | sha256sum)
# and Swift payload SHA-256 by standalone reassembly of the served windows (A1 + Cartography V caches) for parts 120-126.
# Part 127 is not reassembled here (150,893,739 of its bytes are Xet-proven, not re-fetched).
set -euo pipefail
cd "$(dirname "$0")/../../.."          # posttraining_anatomy/
STOCK=$(python3 -I -c 'import sys; sys.path.insert(0, "../scripts"); import carto_paths; print(carto_paths.HF_STOCK)')
S="$STOCK/model-00011-of-00033.safetensors"
for i in 120 121 122 123 124 125 126 127; do
  off=$((1077955056 + (i - 120) * 320007168))
  printf 'part %s stock_dd_sha256 %s\n' "$i" "$(dd if="$S" iflag=skip_bytes,count_bytes skip=$off count=320007168 bs=16M status=none | sha256sum | cut -c1-64)"
done
python3 -I - <<'PY'
import json, hashlib
F = "model-00011-of-00033.safetensors"
a1 = [json.loads(x) for x in open("external/a1/fetch_log.jsonl") if x.strip()]
cv = [json.loads(x) for x in open("external/fetch_log.jsonl") if x.strip()]
wins = [("a1", r["range"]) for r in a1 if r["kind"] == "payload"] + \
       [("cv", r["range"]) for r in cv if r["key"] == "swift" and r["kind"] == "payload" and r["path"] == F]
for i in range(120, 127):
    lo = 1320 + (i - 120) * 320007168; hi = lo + 320007168
    h, pos = hashlib.sha256(), lo
    for a, b, s in sorted((r[0], r[1], s) for s, r in wins if lo <= r[0] and r[1] < hi):
        assert a <= pos, ("gap", i, a, pos)
        if b < pos:
            continue
        d = open(f"external/{'a1/bytes' if s == 'a1' else 'bytes'}/swift/{F}/r_{a}_{b - a + 1}.bin", "rb").read()
        h.update(d[pos - a:]); pos = b + 1
    print(f"part {i} swift_served_reassembly_sha256 {h.hexdigest()} {'complete' if pos == hi else 'INCOMPLETE'}")
PY
