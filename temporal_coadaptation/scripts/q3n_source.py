"""Read-only source adapter for the second subject checkpoint, Qwen3-Next-80B-A3B-Instruct (Stage D).

Bytes are obtained only by pinned HTTP range reads of individual safetensors tensors (no model code is
downloaded or executed; no full shard is fetched). Only the Gated DeltaNet tensors needed for the strict
features and the static timescale target are allowed (ALLOWED); a hard byte budget is enforced.
Every read is cached under temporal_coadaptation/external/<key>/ and logged with its sha256.

Native semantics (verified in stage_d_subject.py against the pinned llama.cpp f7c9e791 sources
src/models/qwen3next.cpp and conversion/qwen.py, and the HF in_proj_qkvz grouping):
  in_proj_qkvz.weight (12288, 2048): 16 key-head groups of 768 rows = [q 128 | k 128 | v 2x128 | z 2x128]
  in_proj_ba.weight   (64, 2048):    16 key-head groups of 4 rows   = [b 2 | a 2]
  value head h (0..31) = 2*g + i  (g = key head, i = 0/1);  value head h reads key head h // 2 (repeat-interleave)
  A_log, dt_bias (32,) indexed by value head h;  ssm_a = -exp(A_log);  g_t = softplus(a_t + dt_bias) * ssm_a
  static half-life at a = 0:  h0 = ln 2 / (exp(A_log) * softplus(dt_bias))  tokens
Arrays are returned in logical (n_out, n_in) orientation (PyTorch Linear layout), float32 from exact BF16.
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import time
import urllib.parse
import urllib.request
from functools import lru_cache

import numpy as np

import tc_common as T

REPOS = {
    "qwen3next": ("Qwen/Qwen3-Next-80B-A3B-Instruct", "9c7f2fbe84465e40164a94cc16cd30b6999b0cc7"),
    # lineage diagnostic only (Stage D): one GDN tensor of the not-selected candidate
    "qwen35moe": ("Qwen/Qwen3.5-35B-A3B", None),       # revision pinned at first use (stage_d_subject.py)
}
UA = {"User-Agent": "cartography-tc/0.1 (research; ranged reads only)"}
N_LAYERS = 48
FULL_ATTN_INTERVAL = 4
GDN_LAYERS = [i for i in range(N_LAYERS) if (i + 1) % FULL_ATTN_INTERVAL != 0]   # 36 layers
NK, NV, HD, D = 16, 32, 128, 2048
R = NV // NK                     # value heads per key head
GROUP = 2 * HD + 2 * R * HD      # 768 rows per key-head group in in_proj_qkvz
ALLOWED = re.compile(r"^model\.layers\.\d+\.linear_attn\.(in_proj_qkvz\.weight|in_proj_ba\.weight|A_log|dt_bias|"
                     r"conv1d\.weight|norm\.weight)$|^model\.language_model\.layers\.0\.linear_attn\.in_proj_z\.weight$")
BYTE_BUDGET = int(2.0 * 2**30)   # hard cap on tensor bytes fetched by this phase (protocol §D)


def _ext(key: str):
    return T.EXTERNAL / key


def rev(key: str) -> str:
    repo, r = REPOS[key]
    if r is None:
        pin = _ext(key) / "pinned_revision.txt"
        if not pin.exists():
            req = urllib.request.Request(f"https://huggingface.co/api/models/{repo}/revision/main", headers=UA)
            with urllib.request.urlopen(req, timeout=60) as resp:
                sha = json.loads(resp.read())["sha"]
            pin.parent.mkdir(parents=True, exist_ok=True)
            pin.write_text(sha + "\n")
        r = pin.read_text().strip()
    return r


def url(key: str, path: str) -> str:
    return f"https://huggingface.co/{REPOS[key][0]}/resolve/{rev(key)}/{urllib.parse.quote(path)}"


_FINAL: dict[str, tuple[str, float]] = {}


def _final_url(u: str) -> str:
    hit = _FINAL.get(u)
    if hit and time.time() - hit[1] < 1800:
        return hit[0]
    req = urllib.request.Request(u, method="HEAD", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        fin = r.geturl()
    _FINAL[u] = (fin, time.time())
    return fin


def _get(u: str, rng) -> bytes:
    h = dict(UA)
    if rng is not None:
        h["Range"] = f"bytes={rng[0]}-{rng[1]}"
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=600) as r:
                data = r.read()
            if rng is not None and len(data) != rng[1] - rng[0] + 1:
                raise IOError(f"short range read {len(data)} != {rng[1] - rng[0] + 1}")
            return data
        except Exception:
            if attempt == 4:
                raise
            _FINAL.pop(u, None)
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("unreachable")


def fetched_tensor_bytes() -> int:
    log = T.EXTERNAL / "fetch_log.jsonl"
    if not log.exists():
        return 0
    return sum(r["bytes"] for r in map(json.loads, log.read_text().splitlines()) if r.get("kind") == "tensor")


def fetch(key: str, path: str, rng=None, kind: str = "meta", label: str | None = None) -> bytes:
    """Pinned remote file bytes (or inclusive byte range), cached and logged with sha256."""
    local = _ext(key) / path.replace("/", "__") / ("whole" if rng is None else f"r_{rng[0]}_{rng[1] - rng[0] + 1}.bin")
    if local.exists():
        return local.read_bytes()
    if kind == "tensor":
        n = rng[1] - rng[0] + 1
        assert fetched_tensor_bytes() + n <= BYTE_BUDGET, "tensor byte budget exceeded (protocol §D)"
    u = url(key, path)
    data = _get(_final_url(u) if rng is not None else u, rng)
    local.parent.mkdir(parents=True, exist_ok=True)
    tmp = local.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(local)
    with open(T.EXTERNAL / "fetch_log.jsonl", "a") as f:
        f.write(json.dumps({"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "repo": REPOS[key][0],
                            "rev": rev(key), "path": path, "range": list(rng) if rng else None, "bytes": len(data),
                            "kind": kind, "tensor": label, "sha256": hashlib.sha256(data).hexdigest()}) + "\n")
    return data


@lru_cache(maxsize=None)
def weight_map(key: str = "qwen3next") -> dict:
    return json.loads(fetch(key, "model.safetensors.index.json"))["weight_map"]


@lru_cache(maxsize=None)
def config(key: str = "qwen3next") -> dict:
    return json.loads(fetch(key, "config.json"))


@lru_cache(maxsize=None)
def shard_header(key: str, shard: str) -> tuple[int, dict]:
    n = struct.unpack("<Q", fetch(key, shard, (0, 7)))[0]
    assert n < 50 * 2**20
    return n, json.loads(fetch(key, shard, (8, 8 + n - 1)))


def tensor_info(name: str, key: str = "qwen3next") -> dict:
    shard = weight_map(key)[name]
    n, hdr = shard_header(key, shard)
    h = hdr[name]
    a, b = h["data_offsets"]
    return {"name": name, "shard": shard, "dtype": h["dtype"], "shape": h["shape"],
            "abs_range": [8 + n + a, 8 + n + b - 1], "bytes": b - a}


_DT = {"BF16": None, "F32": np.float32, "F16": np.float16}


@lru_cache(maxsize=6)
def tensor(name: str, key: str = "qwen3next") -> np.ndarray:
    assert ALLOWED.match(name), f"tensor not allowed by protocol §D: {name}"
    ti = tensor_info(name, key)
    raw = fetch(key, ti["shard"], tuple(ti["abs_range"]), kind="tensor", label=name)
    if ti["dtype"] == "BF16":
        arr = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        arr = np.frombuffer(raw, _DT[ti["dtype"]]).astype(np.float32)
    return arr.reshape(ti["shape"])


def tensor_sha256(name: str, key: str = "qwen3next") -> str:
    ti = tensor_info(name, key)
    return hashlib.sha256(fetch(key, ti["shard"], tuple(ti["abs_range"]), kind="tensor", label=name)).hexdigest()


# ---------------------------------------------------------------- per-head logical slices
P = "model.layers.{L}.linear_attn."


def qkvz(L: int) -> np.ndarray:
    return tensor(P.format(L=L) + "in_proj_qkvz.weight")


def key_head(L: int, g: int) -> dict:
    W_ = qkvz(L)
    b = g * GROUP
    return {"q": np.ascontiguousarray(W_[b:b + HD]), "k": np.ascontiguousarray(W_[b + HD:b + 2 * HD])}


def value_head(L: int, h: int) -> dict:
    W_ = qkvz(L)
    g, i = divmod(h, R)
    b = g * GROUP + 2 * HD
    return {"v": np.ascontiguousarray(W_[b + i * HD:b + (i + 1) * HD]),
            "z": np.ascontiguousarray(W_[b + R * HD + i * HD:b + R * HD + (i + 1) * HD])}


def beta_alpha(L: int) -> dict:
    ba = tensor(P.format(L=L) + "in_proj_ba.weight")
    idx = np.arange(NV)
    g, i = idx // R, idx % R
    return {"beta": ba[g * 2 * R + i], "alpha": ba[g * 2 * R + R + i]}


def key_of(h):
    return np.asarray(h) // R


def static_layer(L: int) -> dict:
    """Static timescale of the 32 value heads, recomputed from Qwen3-Next's own parameters (float64)."""
    A_log = tensor(P.format(L=L) + "A_log").astype(np.float64)
    dt = tensor(P.format(L=L) + "dt_bias").astype(np.float64)
    a = -np.exp(A_log)
    g0 = np.logaddexp(0, dt) * a
    return {"A_log": A_log, "dt_bias": dt, "ssm_a": a, "g0": g0, "a0": np.exp(g0), "h0": np.log(2) / -g0}


def layer_tensors(L: int, precision: str = "bf16", perm_k=None, perm_v=None) -> list:
    """Strict GDN tensors of one layer in Cartography III's Theta order: q/k pairs, then v/z pairs (value head order h).
    precision: 'bf16' (exact) or 'rq_<T>' (plain ggml requant of the BF16 values, imatrix=NULL, then dequant)."""
    def prec(a):
        if precision == "bf16":
            return a
        import xc_common as X
        typ = precision[3:]
        raw = X.ggml_requant(a.reshape(-1), typ, a.shape[1])
        return X.dequant(raw, typ).reshape(a.shape).astype(np.float32)
    out = []
    for g in range(NK):
        kh = key_head(L, g)
        q, k = prec(kh["q"]), prec(kh["k"])
        if perm_k is not None:
            q, k = q[perm_k], k[perm_k]
        out += [(f"q{g}", q), (f"k{g}", k)]
    for h in range(NV):
        vh = value_head(L, h)
        v, z = prec(vh["v"]), prec(vh["z"])
        if perm_v is not None:
            v, z = v[perm_v], z[perm_v]
        out += [(f"v{h}", v), (f"z{h}", z)]
    return out
