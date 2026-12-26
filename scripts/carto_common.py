"""Shared paths and read-only helpers for Project Cartography.

Everything here reads files only.  No model is loaded for inference, no GPU
is touched, and nothing is written outside project-cartography.

Conventions
-----------
* ggml stores a 2-D weight with ne = [n_in, n_out]; numpy views it with shape
  (n_out, n_in), so ``W @ x`` applies the projection to an ``n_in`` vector.
* ``source='q4'`` reads the pinned stock UD-Q4_K_M deployment shards (the exact
  bytes every Vivisection/MRI run used); ``source='bf16'`` reads the BF16 GGUF
  conversion of the original checkpoint.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import struct
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from carto_paths import ASSAYS, CARTO, HF_STOCK, LLAMA_CPP, MODELS, MRI, ROOT, SNAP, VIV

LLAMA_CPP_COMMIT = "f7c9e791ea1695e3c3ae5912e387d707d37284d3"

Q4_SHARDS = [
    MODELS / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
    MODELS / "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",
]
BF16_GGUF = MODELS / "float/Qwen4-35B-A3B-BF16.gguf"
TOKENIZE_BIN = LLAMA_CPP / "build/bin/llama-tokenize"

RESULTS = CARTO / "results"
FIGURES = CARTO / "figures"
INVENTORY = CARTO / "inventory"

if not (LLAMA_CPP / "gguf-py" / "gguf").is_dir():
    raise FileNotFoundError(f"Missing {LLAMA_CPP}/gguf-py/gguf. Set CARTO_LLAMA_CPP as described in REPRODUCING.md.")
sys.path.insert(0, str(LLAMA_CPP / "gguf-py"))
import gguf  # noqa: E402  (pinned gguf-py from the runtime's own checkout)


# --------------------------------------------------------------------------
# GGUF access
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _reader(path: str) -> "gguf.GGUFReader":
    return gguf.GGUFReader(path)


@lru_cache(maxsize=None)
def tensor_index(source: str = "q4") -> dict:
    """name -> (path, ReaderTensor) for one model representation."""
    paths = Q4_SHARDS if source == "q4" else [BF16_GGUF]
    out = {}
    for p in paths:
        r = _reader(str(p))
        for t in r.tensors:
            assert t.name not in out, t.name
            out[t.name] = (str(p), t)
    return out


def fields(source: str = "q4") -> dict:
    p = Q4_SHARDS[0] if source == "q4" else BF16_GGUF
    r = _reader(str(p))
    out = {}
    for k, f in r.fields.items():
        if k.startswith("tokenizer.ggml.") and k.split(".")[-1] in ("tokens", "token_type", "merges"):
            out[k] = f"<array len={len(f.data)}>"
            continue
        try:
            out[k] = f.contents()
        except Exception as exc:  # pragma: no cover - diagnostic only
            out[k] = f"<unreadable {exc}>"
    return out


def numpy_shape(t) -> tuple:
    """Logical numpy shape (reverse of ggml ne)."""
    return tuple(int(x) for x in reversed([int(v) for v in t.shape]))


def tensor_f32(name: str, source: str = "q4") -> np.ndarray:
    """Dequantize a whole tensor to float32 with numpy shape (reverse ne)."""
    _, t = tensor_index(source)[name]
    data = np.asarray(t.data)
    qt = t.tensor_type
    if qt == gguf.GGMLQuantizationType.F32:
        arr = data.view(np.float32)
    elif qt == gguf.GGMLQuantizationType.F16:
        arr = data.view(np.float16).astype(np.float32)
    elif qt == gguf.GGMLQuantizationType.BF16:
        arr = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        arr = gguf.quants.dequantize(data, qt)
    return np.ascontiguousarray(arr.reshape(numpy_shape(t)), dtype=np.float32)


def tensor_rows_f32(name: str, rows, source: str = "q4") -> np.ndarray:
    """Dequantize selected rows (last numpy axis is the row) of a 2-D tensor."""
    _, t = tensor_index(source)[name]
    rows = np.asarray(rows, dtype=np.int64)
    data = np.asarray(t.data)  # memmap; for quantized types shape (n_rows, bytes_per_row)
    qt = t.tensor_type
    n_in = int(t.shape[0])
    if qt == gguf.GGMLQuantizationType.BF16:
        u16 = data.view(np.uint16) if data.dtype != np.uint16 else data
        sub = np.array(u16.reshape(-1, n_in)[rows])
        return (sub.astype(np.uint32) << 16).view(np.float32).reshape(len(rows), n_in)
    if qt == gguf.GGMLQuantizationType.F32:
        return np.array(data.reshape(-1, n_in)[rows], dtype=np.float32)
    if qt == gguf.GGMLQuantizationType.F16:
        return data.reshape(-1, n_in)[rows].astype(np.float32)
    sub = np.array(data[rows])
    return gguf.quants.dequantize(sub, qt).reshape(len(rows), n_in).astype(np.float32)


def tensor_type(name: str, source: str = "q4") -> str:
    return tensor_index(source)[name][1].tensor_type.name


# --------------------------------------------------------------------------
# HF safetensors (reference checkpoint) — header-only and BF16 tensor loads
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def hf_weight_map() -> dict:
    idx = json.loads((HF_STOCK / "model.safetensors.index.json").read_text())
    return idx["weight_map"]


@lru_cache(maxsize=None)
def hf_header(fname: str) -> tuple[int, dict]:
    with open(HF_STOCK / fname, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return 8 + n, h


def hf_tensor(name: str) -> np.ndarray:
    fname = hf_weight_map()[name]
    base, h = hf_header(fname)
    meta = h[name]
    a, b = meta["data_offsets"]
    with open(HF_STOCK / fname, "rb") as f:
        f.seek(base + a)
        raw = f.read(b - a)
    dt = meta["dtype"]
    if dt == "BF16":
        arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif dt == "F32":
        arr = np.frombuffer(raw, np.float32)
    elif dt == "I64":
        arr = np.frombuffer(raw, np.int64)
    elif dt == "F16":
        arr = np.frombuffer(raw, np.float16).astype(np.float32)
    else:
        raise NotImplementedError(dt)
    return arr.reshape(meta["shape"])


# --------------------------------------------------------------------------
# Provenance-carrying output
# --------------------------------------------------------------------------
def sha256_file(path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def provenance(script: str, extra: dict | None = None) -> dict:
    sp = Path(script).resolve()
    prov = {
        "script": str(sp.relative_to(CARTO)) if CARTO in sp.parents else str(sp),
        "script_sha256": sha256_file(sp),
        "common_sha256": sha256_file(Path(__file__).resolve()),
        "paths_sha256": sha256_file(CARTO / "scripts/carto_paths.py"),
        "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "checkpoint_record": str(VIV / "runs/checkpoint.json"),
        "gpu_used": False,
        "model_inference_used": False,
    }
    if extra:
        prov.update(extra)
    return prov


class _Enc(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path, obj, script: str, extra_prov: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"provenance": provenance(script, extra_prov), **obj}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, cls=_Enc, allow_nan=False) + "\n")
    os.replace(tmp, path)
    return path


def no_gpu_env() -> dict:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["LD_LIBRARY_PATH"] = str(LLAMA_CPP / "build/bin")
    return env
