"""Shared paths, provenance and JSON output for Cartography IV (temporal_coadaptation/).

Reuses Cartography III's policy module (weightspace_atlas/scripts/wsa_common.py) read-only:
CPU only (CUDA_VISIBLE_DEVICES='' unless explicitly overridden; no override is used here), bounded
BLAS/torch threads (WSA_THREADS, default 16), no subject-model inference, no checkpoint writes.
Everything this phase writes lives under temporal_coadaptation/; third-party bytes and derived latent
caches live in temporal_coadaptation/external/ (git-ignored). Cartography III files are only read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

TC = Path(__file__).resolve().parent.parent
CARTO = TC.parent
WSA = CARTO / "weightspace_atlas"
sys.path.insert(0, str(WSA / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import wsa_common as W  # noqa: E402  (sets CPU policy and thread caps before numpy/torch load)
# Pin this phase's geometry.py in sys.modules before any Cartography III / external_checkpoint import puts
# engram_census/scripts (which has an unrelated geometry.py) at sys.path[0]. Logged in PROTOCOL.md §K (D2).
import geometry as _tc_geometry  # noqa: E402
assert Path(_tc_geometry.__file__).resolve().parent == Path(__file__).resolve().parent, _tc_geometry.__file__
import numpy as np  # noqa: E402

RESULTS = TC / "results"
RESULTS.mkdir(exist_ok=True)
EXTERNAL = TC / "external"
CACHE = EXTERNAL / "cache"
CACHE.mkdir(parents=True, exist_ok=True)
PROTOCOL = TC / "PROTOCOL.md"
WSA_CACHE = W.CACHE                      # Cartography III latent cache (read-only use)


FROZEN_PROTOCOL_BYTES = 22664
FROZEN_PROTOCOL_SHA = "735d0f9cef3b76779d206bc2b07c1da06abfb4fe1775a432baf75d56d19a3e9e"


def protocol_sha() -> str | None:
    return W.sha256_file(PROTOCOL) if PROTOCOL.exists() else None


def protocol_frozen_prefix_ok() -> bool:
    """PROTOCOL.md is append-only after freezing (deviations in §K): its first FROZEN_PROTOCOL_BYTES must be unchanged."""
    import hashlib
    return hashlib.sha256(PROTOCOL.read_bytes()[:FROZEN_PROTOCOL_BYTES]).hexdigest() == FROZEN_PROTOCOL_SHA


def write_json(name: str, obj: dict, script: str, extra: dict | None = None) -> Path:
    prov = W.provenance(script, {"phase": "Cartography IV (temporal_coadaptation)",
                                 "protocol_sha256_at_run": protocol_sha(),
                                 "protocol_frozen_prefix_ok": protocol_frozen_prefix_ok(), **(extra or {})})
    path = RESULTS / name
    obj = {"provenance": prov, **obj}
    path.write_text(json.dumps(W._clean(obj), indent=1, cls=W._Enc) + "\n")
    with open(RESULTS / "resources.jsonl", "a") as f:
        f.write(json.dumps({"result": name, "script": Path(script).name, "utc": prov["utc"], **W.resources()}) + "\n")
    print(f"wrote {path.relative_to(CARTO)}  {W.resources()}", flush=True)
    return path


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def dbetween(X: np.ndarray) -> float:
    """Median pairwise Euclidean distance between rows (one layer's units)."""
    X = np.asarray(X, np.float64)
    d = np.linalg.norm(X[:, None] - X[None], axis=-1)
    return float(np.median(d[np.triu_indices(len(X), 1)]))
