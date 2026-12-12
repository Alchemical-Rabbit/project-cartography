"""Shared paths, vectorised native Engram addressing and corpus I/O for the Engram census.

The addressing here is a vectorised restatement of the verified scalar port in
``scripts/engram.py`` (qwen4exp.cpp:1315-1386 at llama.cpp f7c9e791). It does
not replace it: ``verify_addressing`` checks the two agree position for
position, and ``enumerate_addresses.py`` additionally checks them against the
native Engram convolution history archived in the Phase VII-O state blobs.

Native semantics, per position i of one sequence (whole sequence from rank 0):
  ctx0 = tok[i]
  ctx1 = tok[i-1], or EOS if i-1 is before the sequence start or tok[i-1] == EOS
  ctx2 = tok[i-2], or EOS if ctx1 was cut, i-2 is before the start, or tok[i-2] == EOS
  mixed2 = ctx0*m0 XOR ctx1*m1            (uint64, wrapping)
  mixed3 = mixed2 XOR ctx2*m2
  row[h] = mixed_{2 + h//8} % size[h] + offset[h]     (h = 0..15; 0-7 bigram, 8-15 trigram)
  logical[h] = row[h] - offset[h]

CPU only. No model is loaded for inference.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CENSUS = HERE.parent
CARTO = CENSUS.parent
sys.path.insert(0, str(CARTO / "scripts"))
import carto_common as C  # noqa: E402
import engram as E  # noqa: E402

EXTERNAL = CENSUS / "external"      # downloaded third-party artifacts (git-ignored, re-fetchable)
DATA = CENSUS / "data"              # derived corpus stores (git-ignored, rebuildable)
RESULTS = CENSUS / "results"
FIGURES = CENSUS / "figures"
EXPORT = CENSUS / "export"
MANIFEST = CENSUS / "manifest"
ASSAYS = C.ROOT / "computational-assays"

CENSUS_VERSION = "engram-census/1.0"

P = E.params()
N_HEADS = P["n_heads"]              # 16
PER_GRAM = P["per_gram"]            # 8
EOS = P["eos"]                      # 248044

# Per-token labels shared by every corpus store.
REGIONS = ["content_other", "chat_delimiter", "system_message", "empty_think", "think_delimiter",
           "answer_cue", "instruction", "code_fence", "format_marker", "header_comment", "layout",
           "program_statement", "query_expression", "reasoning_content", "answer_content",
           "user_content", "sequence_content"]
R = {n: i for i, n in enumerate(REGIONS)}
# common chat / prompt scaffolding (repeated formatting, not task content)
SCAFFOLD_REGIONS = ["chat_delimiter", "system_message", "empty_think", "think_delimiter", "answer_cue",
                    "instruction", "code_fence", "format_marker", "header_comment", "layout"]
SCAFFOLD_CODES = np.array([R[n] for n in SCAFFOLD_REGIONS])
CHANNEL_SCAFFOLD = {R["chat_delimiter"], R["system_message"], R["empty_think"], R["think_delimiter"],
                    R["answer_cue"]}
SEGMENTS = ["prompt_constructed", "teacher_forced_archived", "generated_stock", "forced_input",
            "constructed_suffix"]
S = {n: i for i, n in enumerate(SEGMENTS)}
SUBSPANS = ["none", "var", "const", "ref", "key", "value", "word", "opener"]
SUB = {n: i for i, n in enumerate(SUBSPANS)}
MULT = np.array(P["mult"], dtype=np.uint64)
OFFSETS = np.array(P["offsets"], dtype=np.int64)
SIZES = np.array(P["sizes"], dtype=np.uint64)
HASH_ROWS = int(max(o + s for o, s in zip(P["offsets"], P["sizes"])))   # 160,003,086
HEAD_OF_ROW_EDGES = np.array(list(P["offsets"]) + [HASH_ROWS], dtype=np.int64)
ORDER_OF_HEAD = np.array([2 + h // PER_GRAM for h in range(N_HEADS)])


# --------------------------------------------------------------------------
# addressing
# --------------------------------------------------------------------------
def contexts_np(tokens: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """[N, 3] native contexts (tok, prev1, prev2) for concatenated sequences.

    ``starts`` is a bool array marking the first position of each sequence."""
    t = np.asarray(tokens, dtype=np.int64)
    s = np.asarray(starts, dtype=bool)
    n = t.size
    p1 = np.empty(n, np.int64)
    p2 = np.empty(n, np.int64)
    p1[0] = EOS
    p1[1:] = t[:-1]
    missing1 = s.copy()                      # i-1 before start
    cut1 = missing1 | (p1 == EOS) | (p1 < 0)
    p1 = np.where(cut1, EOS, p1)
    p2[:2] = EOS
    p2[2:] = t[:-2]
    missing2 = missing1.copy()
    missing2[1:] |= s[:-1]                   # i-2 before start (i is the second position)
    if n:
        missing2[0] = True
    cut2 = cut1 | missing2 | (p2 == EOS) | (p2 < 0)
    p2 = np.where(cut2, EOS, p2)
    return np.stack([t, p1, p2], axis=1)


def mixed_np(ctx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    c = ctx.astype(np.uint64)
    with np.errstate(over="ignore"):
        m2 = (c[:, 0] * MULT[0]) ^ (c[:, 1] * MULT[1])
        m3 = m2 ^ (c[:, 2] * MULT[2])
    return m2, m3


def rows_np(ctx: np.ndarray, logical: bool = False) -> np.ndarray:
    """[N, 16] physical (or logical) table rows for native contexts."""
    m2, m3 = mixed_np(ctx)
    out = np.empty((ctx.shape[0], N_HEADS), np.int64)
    for h in range(N_HEADS):
        m = m2 if h < PER_GRAM else m3
        out[:, h] = (m % SIZES[h]).astype(np.int64)
    if not logical:
        out += OFFSETS[None, :]
    return out


def rows_for_sequences(tokens: np.ndarray, starts: np.ndarray) -> np.ndarray:
    return rows_np(contexts_np(tokens, starts))


def head_of_row(rows: np.ndarray) -> np.ndarray:
    return np.searchsorted(HEAD_OF_ROW_EDGES, rows, side="right") - 1


def verify_addressing(seqs: list[list[int]]) -> dict:
    """Vectorised rows vs the scalar port in scripts/engram.py, every position."""
    toks = np.concatenate([np.asarray(s, np.int64) for s in seqs])
    starts = np.zeros(toks.size, bool)
    starts[np.cumsum([0] + [len(s) for s in seqs[:-1]])] = True
    vec = rows_for_sequences(toks, starts)
    ref = np.concatenate([E.rows_for_tokens(s) for s in seqs])
    return {"positions": int(toks.size), "sequences": len(seqs), "rows_equal": bool((vec == ref).all())}


# --------------------------------------------------------------------------
# prefix identity (exact-prefix deduplication)
# --------------------------------------------------------------------------
_B1 = np.uint64(0x9E3779B97F4A7C15)
_B2 = np.uint64(0xC2B2AE3D27D4EB4F)


def _inv_u64(a: int) -> int:
    return pow(int(a), -1, 1 << 64)


def prefix_keys(tokens: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """[N, 3] uint64 key of the exact token prefix ending at each position.

    Two independent wrapping polynomial hashes over (token+1) plus the prefix
    length; equal keys <=> equal prefixes up to a ~2^-128 collision chance."""
    t = np.asarray(tokens, dtype=np.uint64) + np.uint64(1)
    n = t.size
    idx = np.arange(n, dtype=np.int64)
    seq_start = np.maximum.accumulate(np.where(starts, idx, 0))
    length = (idx - seq_start + 1).astype(np.uint64)
    keys = np.empty((n, 3), np.uint64)
    with np.errstate(over="ignore"):
        for k, b in enumerate((_B1, _B2)):
            binv = np.uint64(_inv_u64(int(b)))
            pw = np.empty(n, np.uint64)
            ipw = np.empty(n, np.uint64)
            pw[0] = 1
            ipw[0] = 1
            if n > 1:
                pw[1:] = b
                ipw[1:] = binv
                pw = np.cumprod(pw, dtype=np.uint64)
                ipw = np.cumprod(ipw, dtype=np.uint64)
            # S_i = sum_{j<=i} t_j * b^{-j};  H_i = b^i * (S_i - S_{start-1})
            s = np.cumsum(t * ipw, dtype=np.uint64)
            before = np.where(seq_start > 0, s[np.maximum(seq_start - 1, 0)], np.uint64(0))
            keys[:, k] = pw * (s - before)
    keys[:, 2] = length
    return keys


def unique_rows_first(keys: np.ndarray) -> np.ndarray:
    """Bool mask selecting the first occurrence of each distinct key row."""
    v = np.ascontiguousarray(keys).view(np.dtype((np.void, keys.dtype.itemsize * keys.shape[1]))).ravel()
    _, first = np.unique(v, return_index=True)
    m = np.zeros(keys.shape[0], bool)
    m[first] = True
    return m


# --------------------------------------------------------------------------
# corpus store: one .npz of token arrays + one .jsonl.gz of sequence records
# --------------------------------------------------------------------------
def save_store(name: str, arrays: dict, records: list[dict], meta: dict) -> dict:
    DATA.mkdir(parents=True, exist_ok=True)
    npz = DATA / f"{name}.npz"
    np.savez_compressed(npz, **arrays)
    rec = DATA / f"{name}.records.jsonl.gz"
    with gzip.open(rec, "wt") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    info = {"name": name, "npz": str(npz.relative_to(CENSUS)), "records": str(rec.relative_to(CENSUS)),
            "npz_sha256": C.sha256_file(npz), "records_sha256": C.sha256_file(rec),
            "token_sha256": hashlib.sha256(np.ascontiguousarray(arrays["tokens"]).astype("<i4").tobytes()).hexdigest(),
            "n_sequences": len(records), "n_tokens": int(arrays["tokens"].size), **meta}
    (DATA / f"{name}.store.json").write_text(json.dumps(info, indent=2, sort_keys=True))
    return info


def load_store(name: str) -> tuple[dict, list[dict], dict]:
    arr = dict(np.load(DATA / f"{name}.npz"))
    with gzip.open(DATA / f"{name}.records.jsonl.gz", "rt") as f:
        recs = [json.loads(l) for l in f]
    info = json.loads((DATA / f"{name}.store.json").read_text())
    return arr, recs, info


def starts_from_offsets(offsets: np.ndarray, n: int) -> np.ndarray:
    s = np.zeros(n, bool)
    s[np.asarray(offsets[:-1], np.int64)] = True
    return s


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
@lru_cache(maxsize=None)
def implementation_hashes() -> dict:
    return {
        "census_common.py": C.sha256_file(HERE / "census_common.py"),
        "scripts/engram.py": C.sha256_file(CARTO / "scripts/engram.py"),
        "scripts/carto_common.py": C.sha256_file(CARTO / "scripts/carto_common.py"),
    }


def write_json(path: Path, obj: dict, script: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prov = C.provenance(script, {"census_version": CENSUS_VERSION, "implementation_sha256": implementation_hashes()})
    out = {"provenance": prov, **obj}
    path.write_text(json.dumps(out, indent=2, sort_keys=False, default=_default) + "\n")


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))
