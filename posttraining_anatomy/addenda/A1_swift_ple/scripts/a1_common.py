"""Cartography V Addendum A1: separate allowance, separate ledger, strict ranged reads, provenance (PROTOCOL_ADDENDUM §A1.5).

Reuses Cartography V's pinned subjects, local-stock access, header parsing and range-read primitive (pa_common), but never
writes Cartography V's ledger (external/fetch_log.jsonl), cache (external/bytes/), results/ or resources.jsonl:
* A1 ledger:  posttraining_anatomy/external/a1/fetch_log.jsonl   (git-ignored)
* A1 bytes:   posttraining_anatomy/external/a1/bytes/            (git-ignored)
* A1 results: posttraining_anatomy/addenda/A1_swift_ple/results/
The A1 allowance (3 GiB of payload) is enforced in code against the A1 ledger only; Cartography V's 12 GiB accounting is
read, never changed. Every payload/header response must be HTTP 206 with Content-Range "bytes a-b/<registered size>" and
Content-Length b-a+1, else the connection is closed before the body is read and the run aborts.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import os
import sys
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

A1 = Path(__file__).resolve().parent.parent
PA_SCRIPTS = A1.parent.parent / "scripts"
sys.path.insert(0, str(PA_SCRIPTS))
import pa_common as P  # noqa: E402  (CPU policy + thread caps)

W = P.W
RESULTS = A1 / "results"
RESULTS.mkdir(exist_ok=True)
EXT = P.EXTERNAL / "a1"
BYTES = EXT / "bytes"
LEDGER = EXT / "fetch_log.jsonl"
EXT.mkdir(exist_ok=True)
PROTOCOL = A1 / "PROTOCOL_ADDENDUM.md"
FREEZE = RESULTS / "protocol_addendum_freeze.sha256"
ALLOWANCE_BYTES = 3 * 2**30            # A1 incremental payload allowance (directive §3)
CV_ALLOWANCE_BYTES = P.BUDGET_BYTES    # Cartography V original allowance (12 GiB), unchanged
PHASE = "Cartography V Addendum A1 (swift_ple)"
SWIFT_FILE = "model-00011-of-00033.safetensors"
TABLE_PREFIX = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_"
N_PARTS, PART_ROWS, PART_COLS = 128, 1250028, 128
PART_BYTES = PART_ROWS * PART_COLS * 2
CONTEXT = ["model.language_model.layers.1.ple." + s for s in (
    "ple_embedding.layer_multipliers", "ple_embedding.ngram_heads_offsets", "ple_embedding.ngram_heads_vocab_sizes",
    "key_proj.weight", "value_proj.weight", "conv1d.weight", "norm_conv.weight", "norm_key.weight", "norm_query.weight")]


def part_name(i: int) -> str:
    return f"{TABLE_PREFIX}{i}.weight"


# ---------------------------------------------------------------- protocol state
def addendum_freeze() -> dict:
    line = FREEZE.read_text().split()
    sha, spec = line[0], line[1]
    n = int(spec.split("[0:")[1].rstrip("]"))
    ok = hashlib.sha256(PROTOCOL.read_bytes()[:n]).hexdigest() == sha
    return {"sha256": sha, "bytes": n, "frozen_prefix_ok": ok}


def cv_protocol() -> dict:
    return {"file": "posttraining_anatomy/PROTOCOL.md", "frozen_prefix_bytes": P.FROZEN_PROTOCOL_BYTES,
            "frozen_prefix_sha256": P.FROZEN_PROTOCOL_SHA, "frozen_prefix_ok": P.protocol_frozen_prefix_ok(),
            "whole_file_sha256": P.protocol_sha()}


# ---------------------------------------------------------------- ledgers
def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def a1_rows() -> list[dict]:
    return _rows(LEDGER)


def a1_payload_bytes() -> int:
    return sum(r["bytes"] for r in a1_rows() if r["kind"] == "payload")


def cv_payload_bytes() -> int:
    """Cartography V's payload total from its own ledger (read only)."""
    return P.payload_bytes()


_LOCK = threading.Lock()
_RESERVED = [0]


def _log(rec: dict) -> None:
    with _LOCK:
        with open(LEDGER, "a") as f:
            f.write(json.dumps(rec) + "\n")


# ---------------------------------------------------------------- remote access
def _strict_range(url: str, a: int, b: int, total: int) -> tuple[bytes, dict]:
    req = urllib.request.Request(url, headers={**P.UA, "Range": f"bytes={a}-{b}"})
    with urllib.request.urlopen(req, timeout=600) as r:
        st, cr, cl = r.status, r.headers.get("Content-Range", ""), r.headers.get("Content-Length")
        if st != 206 or cr != f"bytes {a}-{b}/{total}" or cl is None or int(cl) != b - a + 1:
            r.close()
            raise P.RangeNotHonored(f"range not honored: status={st} content-range={cr!r} content-length={cl}")
        data = r.read()
    if len(data) != b - a + 1:
        raise IOError(f"short range read {len(data)} != {b - a + 1}")
    return data, {"http_status": st, "content_range": cr, "content_length": int(cl)}


def ranged(key: str, path: str, a: int, b: int, total: int, kind: str, label: str | None = None,
           cache: bool = True) -> bytes:
    """Inclusive [a, b] of a pinned file. kind payload counts against the A1 allowance. cache=False: fresh re-read
    (logged, not stored) used to re-resolve headers independently of the Cartography V cache."""
    local = BYTES / key / path.replace("/", "__") / f"r_{a}_{b - a + 1}.bin"
    if cache and local.exists():
        return local.read_bytes()
    n = b - a + 1
    if kind == "payload":
        with _LOCK:
            if a1_payload_bytes() + _RESERVED[0] + n > ALLOWANCE_BYTES:
                raise RuntimeError(f"A1 allowance exceeded: {a1_payload_bytes()} + {_RESERVED[0]} + {n} > {ALLOWANCE_BYTES}")
            _RESERVED[0] += n
    try:
        u = P.resolve_url(key, path)
        for attempt in range(5):
            try:
                data, meta = _strict_range(P._final_url(u), a, b, total)
                break
            except P.RangeNotHonored:
                raise
            except Exception:
                if attempt == 4:
                    raise
                with P._LOCK:
                    P._FINAL.pop(u, None)
                time.sleep(3 * (attempt + 1))
        if cache:
            local.parent.mkdir(parents=True, exist_ok=True)
            tmp = local.with_suffix(f".part{os.getpid()}_{threading.get_ident()}")
            tmp.write_bytes(data)
            tmp.rename(local)
        _log({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "allowance": "A1", "key": key,
              "repo": P.ALL_KEYS[key][0], "rev": P.ALL_KEYS[key][1], "path": path, "range": [a, b], "bytes": len(data),
              "kind": kind, "label": label, "cached": cache, "sha256": hashlib.sha256(data).hexdigest(), **meta})
        return data
    finally:
        if kind == "payload":
            with _LOCK:
                _RESERVED[0] -= n


def whole_small(key: str, path: str, label: str) -> bytes:
    """Fresh GET of a small non-payload file at the pinned revision (logged as meta, not cached; refuses > 4 MiB)."""
    u = P.resolve_url(key, path)
    with urllib.request.urlopen(urllib.request.Request(u, headers=P.UA), timeout=120) as r:
        cl = r.headers.get("Content-Length")
        if cl is None or int(cl) > 4 * 2**20:
            r.close()
            raise RuntimeError(f"refusing whole-file fetch of {path} (Content-Length {cl})")
        data, st = r.read(), r.status
    _log({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "allowance": "A1", "key": key,
          "repo": P.ALL_KEYS[key][0], "rev": P.ALL_KEYS[key][1], "path": path, "range": None, "bytes": len(data),
          "kind": "meta", "label": label, "cached": False, "sha256": hashlib.sha256(data).hexdigest(), "http_status": st})
    return data


def head_pinned(key: str, path: str) -> dict:
    """HEAD on the pinned /resolve/ URL without following the redirect. Returns only non-secret headers
    (the redirect target is a presigned URL: only its host is kept)."""
    u = urllib.parse.urlsplit(P.resolve_url(key, path))
    c = http.client.HTTPSConnection(u.netloc, timeout=60)
    c.request("HEAD", u.path, headers=P.UA)
    r = c.getresponse()
    h = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    loc = h.get("location")
    out = {"http_status": r.status, "x_repo_commit": h.get("x-repo-commit"), "x_linked_etag": h.get("x-linked-etag"),
           "x_linked_size": int(h["x-linked-size"]) if h.get("x-linked-size") else None, "etag": h.get("etag"),
           "x_xet_hash": h.get("x-xet-hash"), "redirect_host": urllib.parse.urlsplit(loc).netloc if loc else None}
    _log({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "allowance": "A1", "key": key,
          "repo": P.ALL_KEYS[key][0], "rev": P.ALL_KEYS[key][1], "path": path, "range": None, "bytes": 0,
          "kind": "head", "label": "V7", "cached": False, **out})
    return out


# ---------------------------------------------------------------- output
def write_json(name: str, obj: dict, script: str) -> Path:
    prov = W.provenance(script, {
        "phase": PHASE, "cartography_v_protocol": cv_protocol(), "protocol_addendum": addendum_freeze(),
        "payload_bytes": {"a1_to_date": a1_payload_bytes(), "cartography_v": cv_payload_bytes(),
                          "cumulative": a1_payload_bytes() + cv_payload_bytes()}})
    path = RESULTS / name
    path.write_text(json.dumps(W._clean({"provenance": prov, **obj}), indent=1, cls=W._Enc) + "\n")
    with open(RESULTS / "resources_A1.jsonl", "a") as f:
        f.write(json.dumps({"result": name, "script": Path(script).name, "utc": prov["utc"], **W.resources()}) + "\n")
    print(f"wrote {path.relative_to(P.CARTO)}  {W.resources()}", flush=True)
    return path


def read(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())
