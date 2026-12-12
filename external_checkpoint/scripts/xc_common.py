"""Shared paths, pinned revisions, logged range reads and GGUF access for the
external-checkpoint addendum (DavidAU "Turbo Brilliance 2.0 200x NEO" and
ISTA-DASLab GSQ-RCO GGUFs, compared with our immutable stock checkpoint).

Rules this module enforces:
  * Remote files are read through pinned commit revisions with HTTP range reads,
    cached under ``external/`` (git-ignored) one directory per remote file, and
    every network read is logged with its URL, byte range, size and SHA-256.
  * Nothing downloaded is executed. GGUF headers are parsed by the pure-Python
    ``engram_census/scripts/gguf_head.py``; tensor payloads are decoded by the
    runtime's own pinned gguf-py (llama.cpp f7c9e791) as numpy arrays.
  * Local model files are opened read-only (numpy memmap). No inference, no GPU.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
XC = HERE.parent
CARTO = XC.parent
sys.path.insert(0, str(CARTO / "engram_census" / "scripts"))
sys.path.insert(0, str(CARTO / "scripts"))
import carto_common as C  # noqa: E402  (pins gguf-py from the runtime checkout)
import gguf  # noqa: E402
import gguf_head as G  # noqa: E402

EXT = XC / "external"          # downloaded third-party bytes (git-ignored, re-fetchable)
RESULTS = XC / "results"
XC_VERSION = "external-checkpoint/1.0"

os.environ["CUDA_VISIBLE_DEVICES"] = ""

# Pinned Hub revisions (commit SHAs observed 2026-12-11).
REPOS = {
    "davidau": ("DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-V2.0-200x-NEO-GGUF",
                "09af7728e89bf8479988fccb07bf40f27277b4dd"),
    "daslab": ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
               "5ad37d0645bfce69cab202c1077fad1243e25bed"),
}

STOCK_MAIN = C.Q4_SHARDS[0]
STOCK_ENGRAM = C.Q4_SHARDS[1]
STOCK_BF16 = C.BF16_GGUF
STOCK_ENGRAM_SHA256 = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"

# Block geometry for every ggml type, from the pinned gguf-py.
for _qt, (_be, _bb) in gguf.GGML_QUANT_SIZES.items():
    G.BLOCK.setdefault(_qt.name, (_be, _bb))
    G.GGML_TYPES.setdefault(int(_qt), _qt.name)

UA = {"User-Agent": "cartography-xc/0.1 (research; ranged reads only)"}
LOG_FILE = EXT / "fetch_log.jsonl"


# --------------------------------------------------------------------------
# network: pinned, cached, logged range reads
# --------------------------------------------------------------------------
def hf_url(key: str, path: str) -> str:
    repo, rev = REPOS[key]
    return f"https://huggingface.co/{repo}/resolve/{rev}/{urllib.parse.quote(path)}"


def api_url(key: str, what: str = "tree") -> str:
    repo, rev = REPOS[key]
    if what == "tree":
        return f"https://huggingface.co/api/models/{repo}/tree/{rev}?recursive=true&expand=true"
    return f"https://huggingface.co/api/models/{repo}/revision/{rev}"


_FINAL: dict[str, tuple[str, float]] = {}


def _final_url(u: str) -> str:
    """Resolve the CDN redirect once (signed URLs expire; refresh after 30 min)."""
    hit = _FINAL.get(u)
    if hit and time.time() - hit[1] < 1800:
        return hit[0]
    req = urllib.request.Request(u, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        fin = r.geturl()
    _FINAL[u] = (fin, time.time())
    return fin


def _get(u: str, rng: tuple[int, int] | None) -> bytes:
    h = dict(UA)
    if rng is not None:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(u, headers=h)
            with urllib.request.urlopen(req, timeout=300) as r:
                data = r.read()
            if rng is not None and len(data) != rng[1] - rng[0] + 1:
                raise IOError(f"short range read {len(data)} != {rng[1] - rng[0] + 1}")
            return data
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def _local_path(key: str, path: str, rng: tuple[int, int] | None) -> Path:
    d = EXT / key / path.replace("/", "__")
    return d / ("whole" if rng is None else f"r_{rng[0]}_{rng[1] - rng[0] + 1}.bin")


def fetch(key: str, path: str, rng: tuple[int, int] | None = None) -> bytes:
    """Bytes of a pinned remote file (or an inclusive byte range of it), cached and logged."""
    local = _local_path(key, path, rng)
    if local.exists():
        return local.read_bytes()
    u = hf_url(key, path)
    src = _final_url(u) if rng is not None else u
    data = _get(src, rng)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(local)
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with LOG_FILE.open("a") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "repo": REPOS[key][0],
                            "rev": REPOS[key][1], "path": path,
                            "range": list(rng) if rng else None, "bytes": len(data),
                            "sha256": hashlib.sha256(data).hexdigest()}) + "\n")
    return data


def fetch_api(key: str, what: str = "tree") -> object:
    local = EXT / key / f"api_{what}.json"
    if not local.exists():
        req = urllib.request.Request(api_url(key, what), headers=UA)
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(data)
        with LOG_FILE.open("a") as f:
            f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "repo": REPOS[key][0],
                                "rev": REPOS[key][1], "path": f"<api:{what}>", "range": None,
                                "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}) + "\n")
    return json.loads(local.read_bytes())


def lfs_index(key: str) -> dict:
    """path -> {size, sha256 (LFS oid) or None}."""
    out = {}
    for e in fetch_api(key, "tree"):
        if e.get("type") == "file":
            out[e["path"]] = {"size": e.get("size"), "sha256": (e.get("lfs") or {}).get("oid")}
    return out


# --------------------------------------------------------------------------
# GGUF headers (remote prefix or local file), parsed without executing anything
# --------------------------------------------------------------------------
STEP = 4 * 2**20


def remote_header(key: str, path: str, keep_array: int = 64) -> tuple[dict, bytes]:
    """Parse a remote GGUF header from the smallest 4 MiB-multiple prefix that holds it."""
    chunks: list[bytes] = []
    k = 0
    while True:
        a = k * STEP
        chunks.append(fetch(key, path, (a, a + STEP - 1)))
        prefix = b"".join(chunks)
        try:
            return G.parse(prefix, keep_array=keep_array), prefix
        except EOFError:
            k += 1
            if k > 16:
                raise


def small_header(key: str, path: str, n: int = 65536) -> tuple[dict, bytes]:
    b = fetch(key, path, (0, n - 1))
    return G.parse(b, keep_array=64), b


def local_header(path: Path, keep_array: int = 64) -> tuple[dict, bytes]:
    n = STEP
    with open(path, "rb") as f:
        while True:
            f.seek(0)
            b = f.read(n)
            try:
                return G.parse(b, keep_array=keep_array), b
            except EOFError:
                n += STEP


def tensor_map(hdr: dict) -> dict:
    return {t["name"]: t for t in hdr["tensors"]}


def local_bytes(path: Path, a: int, n: int) -> bytes:
    with open(path, "rb") as f:
        f.seek(a)
        return f.read(n)


# --------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------
def qtype(name: str) -> gguf.GGMLQuantizationType:
    return gguf.GGMLQuantizationType[name]


def dequant(raw: bytes, type_name: str) -> np.ndarray:
    """Flat float32 values of whole blocks."""
    a = np.frombuffer(raw, dtype=np.uint8)
    if type_name == "F32":
        return a.view(np.float32).astype(np.float32)
    if type_name == "F16":
        return a.view(np.float16).astype(np.float32)
    return gguf.quants.dequantize(a, qtype(type_name)).astype(np.float32).reshape(-1)


def quantize_ref(values: np.ndarray, type_name: str) -> bytes:
    """Reference (no-imatrix) quantization by the pinned gguf-py, for exactness tests."""
    q = gguf.quants.quantize(np.asarray(values, dtype=np.float32).reshape(1, -1), qtype(type_name))
    return q.tobytes()


@lru_cache(maxsize=None)
def _ggml():
    """The runtime's own ggml-base library (pinned build), CPU quantizer only."""
    import ctypes
    lib = ctypes.CDLL(str(C.LLAMA_CPP / "build/bin/libggml-base.so"))
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.ggml_quantize_requires_imatrix.restype = ctypes.c_bool
    lib.ggml_quantize_requires_imatrix.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    return lib


def ggml_requant(values: np.ndarray, type_name: str, n_per_row: int) -> bytes | None:
    """Quantize float32 values with the runtime's ggml_quantize_chunk and no importance matrix.

    This is what llama-quantize does for a tensor when no imatrix is supplied. Returns None for
    types that require an imatrix. Blocks are quantized independently without an imatrix, so a
    block-aligned window reproduces the corresponding bytes of a whole-tensor quantization."""
    lib = _ggml()
    qt = int(qtype(type_name))
    if lib.ggml_quantize_requires_imatrix(qt):
        return None
    v = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    assert v.size % n_per_row == 0
    nrows = v.size // n_per_row
    be, bb = G.BLOCK[type_name]
    out = np.zeros(v.size // be * bb + 64, dtype=np.uint8)
    lib.ggml_quantize_init(qt)
    n = lib.ggml_quantize_chunk(qt, v.ctypes.data, out.ctypes.data, 0, nrows, n_per_row, None)
    return out[:n].tobytes()


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32)


def block_window(t: dict, frac: float, max_bytes: int) -> tuple[int, int, int]:
    """A block-aligned window inside tensor t at relative position frac.

    Returns (byte offset within the tensor, byte length, element offset within the tensor)."""
    be, bb = G.BLOCK[t["type"]]
    nblocks = t["n_bytes"] // bb
    wb = max(1, min(nblocks, max_bytes // bb))
    b0 = int(round(frac * (nblocks - wb)))
    return b0 * bb, wb * bb, b0 * be


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def implementation_hashes() -> dict:
    out = {p.name: C.sha256_file(p) for p in sorted(HERE.glob("*.py"))}
    out["engram_census/scripts/gguf_head.py"] = C.sha256_file(CARTO / "engram_census/scripts/gguf_head.py")
    return out


def _default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, Path):
        return str(o).replace(str(Path.home()), "~")
    raise TypeError(type(o))


def write_json(name: str, obj: dict, script: str) -> Path:
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    prov = C.provenance(script, {"xc_version": XC_VERSION, "pinned_revisions": REPOS,
                                 "implementation_sha256": implementation_hashes()})
    text = json.dumps({"provenance": prov, **obj}, indent=1, default=_default)
    path.write_text(text.replace(str(Path.home()), "~") + "\n")
    return path


def sha(b: bytes | str) -> str:
    if isinstance(b, str):
        b = b.encode()
    return hashlib.sha256(b).hexdigest()
