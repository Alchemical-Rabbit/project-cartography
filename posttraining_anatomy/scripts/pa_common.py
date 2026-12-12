"""Shared paths, pinned subjects, verified HTTP range reads, local stock access and JSON output (Cartography V).

Policy (recorded in every result):
* CPU only. Cartography III's policy module (weightspace_atlas/scripts/wsa_common.py) is imported read-only:
  it forces CUDA_VISIBLE_DEVICES='' and caps BLAS threads (WSA_THREADS, default 16).
* No subject-model inference, no training, no checkpoint writes, no executable adapters. Weights are only read.
* Stock Qwen4 values come from the local, read-only HF BF16 safetensors copy (STOCK_LOCAL), whose 33 shards are
  verified against the pinned stock LFS SHA-256 values in Stage A before any value is used.
* Derivative bytes come only from revision-pinned HTTP range reads (fetch()). Every ranged response must be
  HTTP 206 with the exact Content-Range; anything else is aborted before the body is read (no accidental whole-shard
  transfer). Every read is cached under posttraining_anatomy/external/ (git-ignored) and logged with its SHA-256 in
  external/fetch_log.jsonl. A hard payload budget (BUDGET_BYTES) is enforced in code.
* No remote code is downloaded or executed. Python runs with -I.
"""
from __future__ import annotations

import hashlib
import json
import mmap
import os
import struct
import sys
import threading
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

PA = Path(__file__).resolve().parent.parent
CARTO = PA.parent
WSA = CARTO / "weightspace_atlas"
TCD = CARTO / "temporal_coadaptation"
sys.path.insert(0, str(WSA / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import wsa_common as W  # noqa: E402  (CPU policy + thread caps before numpy loads)
import numpy as np  # noqa: E402

RESULTS = PA / "results"
RESULTS.mkdir(exist_ok=True)
EXTERNAL = PA / "external"
EXTERNAL.mkdir(exist_ok=True)
CACHE = EXTERNAL / "cache"
CACHE.mkdir(exist_ok=True)
PROTOCOL = PA / "PROTOCOL.md"
LEDGER = EXTERNAL / "fetch_log.jsonl"

STOCK_LOCAL = Path("/data/qwen4-reference/stock")
REPOS = {
    "stock": ("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8"),
    "swift": ("ukisai/Swift-Qwen4-35B-A3B", "b4be5d497ee6c2ac6312aa32f88fdfead364422e"),
    "tc": ("bottlecapai/ThinkingCap-Qwen4-35B-A3B", "9273e6f8463052c255d8af74e48e11306859032c"),
}
# historical stock revision (before the 2026-12-07/08 MTP weight update); metadata + small samples only
HIST = {"stock_849378c8": ("Qwen/Qwen4-35B-A3B", "849378c8db0d4537b7c6731738147378729d8920")}
ALL_KEYS = {**REPOS, **HIST}
LABEL = {"stock": "Qwen4 (stock)", "swift": "Swift", "tc": "ThinkingCap", "stock_849378c8": "Qwen4 stock @849378c8 (pre-MTP-update)"}
DERIVS = ("swift", "tc")
UA = {"User-Agent": "cartography-pa/0.1 (research; ranged reads only)"}
BUDGET_BYTES = 12 * 2**30          # authorized remote payload budget (§23), across both derivatives (+ any stock read)

# frozen-protocol prefix (filled in when PROTOCOL.md is frozen; None before)
FROZEN_PROTOCOL_BYTES: int | None = 20472
FROZEN_PROTOCOL_SHA: str | None = "535788761946107416bb295665ee610522e452e1c85f5b934911f7f519074a92"


# ---------------------------------------------------------------- output
def protocol_sha() -> str | None:
    return W.sha256_file(PROTOCOL) if PROTOCOL.exists() else None


def protocol_frozen_prefix_ok() -> bool | None:
    if FROZEN_PROTOCOL_BYTES is None:
        return None
    return hashlib.sha256(PROTOCOL.read_bytes()[:FROZEN_PROTOCOL_BYTES]).hexdigest() == FROZEN_PROTOCOL_SHA


def write_json(name: str, obj: dict, script: str, extra: dict | None = None, results_dir: Path | None = None) -> Path:
    prov = W.provenance(script, {"phase": "Cartography V (posttraining_anatomy)", "protocol_sha256_at_run": protocol_sha(),
                                 "protocol_frozen_prefix_ok": protocol_frozen_prefix_ok(),
                                 "remote_payload_bytes_to_date": payload_bytes(), **(extra or {})})
    out_dir = results_dir or RESULTS
    path = out_dir / name
    obj = {"provenance": prov, **obj}
    path.write_text(json.dumps(W._clean(obj), indent=1, cls=W._Enc) + "\n")
    with open(RESULTS / "resources.jsonl", "a") as f:
        f.write(json.dumps({"result": name, "script": Path(script).name, "utc": prov["utc"], **W.resources()}) + "\n")
    print(f"wrote {path.relative_to(CARTO)}  {W.resources()}", flush=True)
    return path


def read_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# ---------------------------------------------------------------- remote access
def resolve_url(key: str, path: str) -> str:
    repo, rev = ALL_KEYS[key]
    return f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"


def api_json(url: str, headers: dict | None = None, want_headers: bool = False):
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=120) as r:
                body = json.loads(r.read())
                return (body, dict(r.headers)) if want_headers else body
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404) or attempt == 4:
                raise
        except Exception:
            if attempt == 4:
                raise
        time.sleep(3 * (attempt + 1))


_FINAL: dict[str, tuple[str, float]] = {}
_LOCK = threading.Lock()


def _final_url(u: str) -> str:
    """Resolve the pinned /resolve/ URL to its storage URL once (HEAD, no body); refreshed every 20 minutes."""
    with _LOCK:
        hit = _FINAL.get(u)
        if hit and time.time() - hit[1] < 1200:
            return hit[0]
    req = urllib.request.Request(u, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        fin = r.geturl()
    with _LOCK:
        _FINAL[u] = (fin, time.time())
    return fin


class RangeNotHonored(IOError):
    pass


def _get_range(u: str, a: int, b: int) -> tuple[bytes, dict]:
    """Exact inclusive byte range [a, b]. Aborts (without reading the body) unless HTTP 206 + exact Content-Range."""
    h = {**UA, "Range": f"bytes={a}-{b}"}
    req = urllib.request.Request(u, headers=h)
    with urllib.request.urlopen(req, timeout=600) as r:
        status = r.status
        cr = r.headers.get("Content-Range", "")
        cl = r.headers.get("Content-Length")
        if status != 206 or not cr.startswith(f"bytes {a}-{b}/") or (cl is not None and int(cl) != b - a + 1):
            r.close()
            raise RangeNotHonored(f"range not honored: status={status} content-range={cr!r} content-length={cl}")
        data = r.read()
    if len(data) != b - a + 1:
        raise IOError(f"short range read {len(data)} != {b - a + 1}")
    return data, {"http_status": status, "content_range": cr}


def _ledger_rows() -> list[dict]:
    if not LEDGER.exists():
        return []
    return [json.loads(x) for x in LEDGER.read_text().splitlines() if x.strip()]


def payload_bytes(by: str | None = None):
    rows = [r for r in _ledger_rows() if r.get("kind") == "payload"]
    if by is None:
        return sum(r["bytes"] for r in rows)
    out: dict[str, int] = {}
    for r in rows:
        out[r[by]] = out.get(r[by], 0) + r["bytes"]
    return out


_BUDGET_LOCK = threading.Lock()
_RESERVED = [0]
_PAYLOAD_TOTAL: list = [None]      # running in-process payload total, seeded once from the ledger (acquisitions run serially)


def _payload_total() -> int:
    if _PAYLOAD_TOTAL[0] is None:
        _PAYLOAD_TOTAL[0] = payload_bytes()
    return _PAYLOAD_TOTAL[0]


def _local_path(key: str, path: str, rng) -> Path:
    sub = "whole" if rng is None else f"r_{rng[0]}_{rng[1] - rng[0] + 1}.bin"
    return EXTERNAL / "bytes" / key / path.replace("/", "__") / sub


def fetch(key: str, path: str, rng=None, kind: str = "meta", label: str | None = None, stage: str | None = None) -> bytes:
    """Pinned remote bytes (whole small file, or inclusive byte range), cached and logged. kind: meta | header | payload."""
    local = _local_path(key, path, rng)
    if local.exists():
        return local.read_bytes()
    if kind == "payload":
        n = rng[1] - rng[0] + 1
        with _BUDGET_LOCK:
            if _payload_total() + _RESERVED[0] + n > BUDGET_BYTES:
                raise RuntimeError(f"remote payload budget exceeded (protocol §ACQ): {_payload_total()} + {n} > {BUDGET_BYTES}")
            _RESERVED[0] += n
    try:
        u = resolve_url(key, path)
        meta = {}
        for attempt in range(5):
            try:
                if rng is None:
                    with urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=300) as r:
                        cl = r.headers.get("Content-Length")
                        if cl is not None and int(cl) > 64 * 2**20:
                            r.close()
                            raise RuntimeError(f"refusing whole-file fetch of {path} ({cl} bytes)")
                        data = r.read()
                        meta = {"http_status": r.status}
                else:
                    data, meta = _get_range(_final_url(u), rng[0], rng[1])
                break
            except RangeNotHonored:
                raise
            except RuntimeError:
                raise
            except Exception:
                if attempt == 4:
                    raise
                with _LOCK:
                    _FINAL.pop(u, None)
                time.sleep(3 * (attempt + 1))
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(f".part{os.getpid()}_{threading.get_ident()}")
        tmp.write_bytes(data)
        tmp.rename(local)
        rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "key": key, "repo": ALL_KEYS[key][0], "rev": ALL_KEYS[key][1],
               "path": path, "range": list(rng) if rng else None, "bytes": len(data), "kind": kind, "label": label,
               "stage": stage, "sha256": hashlib.sha256(data).hexdigest(), **meta}
        with _LOCK:
            with open(LEDGER, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if kind == "payload":
            with _BUDGET_LOCK:
                _PAYLOAD_TOTAL[0] = _payload_total() + len(data)
        return data
    finally:
        if kind == "payload":
            with _BUDGET_LOCK:
                _RESERVED[0] -= rng[1] - rng[0] + 1


# ---------------------------------------------------------------- safetensors headers (remote + local)
@lru_cache(maxsize=None)
def remote_header(key: str, shard: str) -> tuple[int, dict, str]:
    n = struct.unpack("<Q", fetch(key, shard, (0, 7), kind="header"))[0]
    assert 0 < n < 50 * 2**20
    raw = fetch(key, shard, (8, 8 + n - 1), kind="header")
    return n, json.loads(raw), hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=None)
def local_header(shard: str) -> tuple[int, dict, str]:
    with open(STOCK_LOCAL / shard, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        raw = f.read(n)
    return n, json.loads(raw), hashlib.sha256(raw).hexdigest()


@lru_cache(maxsize=None)
def weight_map(key: str) -> dict:
    if key == "stock_local":
        return json.loads((STOCK_LOCAL / "model.safetensors.index.json").read_text())["weight_map"]
    return json.loads(fetch(key, "model.safetensors.index.json"))["weight_map"]


def tensor_loc(key: str, name: str) -> dict:
    """File, dtype, shape and absolute byte range [a, b) of one tensor. key: stock_local | stock | swift | tc."""
    shard = weight_map(key)[name]
    n, hdr, _ = local_header(shard) if key == "stock_local" else remote_header(key, shard)
    h = hdr[name]
    a, b = h["data_offsets"]
    return {"file": shard, "dtype": h["dtype"], "shape": h["shape"], "start": 8 + n + a, "end": 8 + n + b, "bytes": b - a}


# ---------------------------------------------------------------- local stock values (memory-mapped, read-only)
_MM: dict[str, mmap.mmap] = {}


def _mm(shard: str) -> mmap.mmap:
    m = _MM.get(shard)
    if m is None:
        with open(STOCK_LOCAL / shard, "rb") as f:
            m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        _MM[shard] = m
    return m


def stock_bytes(name: str, lo: int = 0, hi: int | None = None) -> bytes:
    """Raw bytes of a stock tensor (relative byte window [lo, hi) within the tensor)."""
    t = tensor_loc("stock_local", name)
    hi = t["bytes"] if hi is None else hi
    return _mm(t["file"])[t["start"] + lo: t["start"] + hi]


def stock_file_bytes(shard: str, a: int, b: int) -> bytes:
    return _mm(shard)[a:b]


def decode(raw: bytes, dtype: str, shape) -> np.ndarray:
    """Exact float32 (BF16/F32) or int64 values in stored shape."""
    if dtype == "BF16":
        arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F32":
        arr = np.frombuffer(raw, np.float32)
    elif dtype == "I64":
        arr = np.frombuffer(raw, np.int64)
    else:
        raise ValueError(dtype)
    return arr.reshape(shape)


def stock_raw(name: str) -> np.ndarray:
    """Zero-copy read-only uint16 (BF16) / native view of a stock tensor in stored shape (only touched pages are read)."""
    t = tensor_loc("stock_local", name)
    dt = {"BF16": np.uint16, "F32": np.float32, "I64": np.int64}[t["dtype"]]
    n = t["bytes"] // np.dtype(dt).itemsize
    return np.frombuffer(_mm(t["file"]), dtype=dt, count=n, offset=t["start"]).reshape(t["shape"])


def bf16_f32(u16: np.ndarray) -> np.ndarray:
    return (np.asarray(u16, np.uint16).astype(np.uint32) << 16).view(np.float32)


def stock_tensor(name: str) -> np.ndarray:
    t = tensor_loc("stock_local", name)
    raw = stock_raw(name)
    return bf16_f32(raw) if t["dtype"] == "BF16" else np.array(raw)


def deriv_tensor_bytes(key: str, name: str, stage: str) -> bytes:
    t = tensor_loc(key, name)
    return fetch(key, t["file"], (t["start"], t["end"] - 1), kind="payload", label=name, stage=stage)


def deriv_tensor(key: str, name: str, stage: str) -> np.ndarray:
    t = tensor_loc(key, name)
    return decode(deriv_tensor_bytes(key, name, stage), t["dtype"], t["shape"])


def cached_deriv_tensor(key: str, name: str) -> np.ndarray | None:
    """The derivative tensor if its full byte range is already cached (no network); else None."""
    t = tensor_loc(key, name)
    p = _local_path(key, t["file"], (t["start"], t["end"] - 1))
    return decode(p.read_bytes(), t["dtype"], t["shape"]) if p.exists() else None
