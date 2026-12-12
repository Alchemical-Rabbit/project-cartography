"""Read-only parser for native qwen4exp context-state blobs (llama_state_get_data).

The byte layout follows the pinned llama.cpp f7c9e791 writers exactly:

  llama_context::state_write_data            src/llama-context.cpp:4097
    u32 len + arch string ("qwen4exp")
    llama_memory_hybrid_idx::state_write      src/llama-memory-hybrid-idx.cpp:254
      1. attention KV cache                   src/llama-kv-cache.cpp:2388 (meta 2538, data 2571)
      2. recurrent memory                     src/llama-memory-recurrent.cpp:846 (meta 958, data 981)
         - per recurrent layer: GDN conv row (r_l), then the Engram/PLE conv history row (p_l) if any
         - per recurrent layer: GDN delta-rule state (s_l)
      3. indexer KV cache (same format as 1, K only) — a pure suffix

Every byte is accounted for; ``parse`` raises if the blob is not consumed exactly.
Nothing here executes the model.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field

import numpy as np

GGML_TYPE = {0: "F32", 1: "F16", 30: "BF16"}
TYPE_NP = {"F32": np.float32, "F16": np.float16}

# qwen4exp layer roles (n_layer = 40 trunk layers)
RECURRENT_LAYERS = [il for il in range(40) if (il + 1) % 4 != 0]   # 30 Gated DeltaNet layers
ATTENTION_LAYERS = [il for il in range(40) if (il + 1) % 4 == 0]   # 10 QSA full-attention layers
PLE_LAYER = 1


class _R:
    def __init__(self, buf: memoryview):
        self.b = buf
        self.o = 0

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.o)[0]; self.o += 4; return v

    def i32(self):
        v = struct.unpack_from("<i", self.b, self.o)[0]; self.o += 4; return v

    def u64(self):
        v = struct.unpack_from("<Q", self.b, self.o)[0]; self.o += 8; return v

    def raw(self, n):
        a = self.o; self.o += n
        if self.o > len(self.b):
            raise ValueError("read past end")
        return a, n


@dataclass
class KVSection:
    n_stream: int
    cell_count: int
    pos: np.ndarray            # [cells] i32
    ext: np.ndarray | None     # [cells, 3] (x, y, tok)
    v_trans: int = 0
    n_layer: int = 0
    n_rot: tuple = (0, 0)
    k: list = field(default_factory=list)   # (type, row_bytes, offset)
    v: list = field(default_factory=list)
    start: int = 0
    end: int = 0


@dataclass
class RecSection:
    cell_count: int
    pos: np.ndarray
    conv: list = field(default_factory=list)   # (layer, type, row_bytes, offset)
    ple: list = field(default_factory=list)    # (layer, row_bytes, offset)
    state: list = field(default_factory=list)  # (layer, type, row_bytes, offset)
    start: int = 0
    end: int = 0


@dataclass
class NativeState:
    path: str
    size: int
    arch: str
    attn: KVSection
    rec: RecSection
    idx: KVSection | None
    buf: object = None

    # ---- tensor views (float32 copies) ----
    def _arr(self, typ, off, n):
        dt = TYPE_NP[typ]
        return np.frombuffer(self.buf, dtype=dt, count=n // np.dtype(dt).itemsize, offset=off).astype(np.float32)

    def gdn_state(self, layer: int) -> np.ndarray:
        """Delta-rule memory, numpy (value_head=32, value_coord=128, key_coord=128)."""
        for il, typ, row, off in self.rec.state:
            if il == layer:
                return self._arr(typ, off, row).reshape(32, 128, 128)
        raise KeyError(layer)

    def gdn_conv(self, layer: int) -> np.ndarray:
        """Short-conv history, numpy (channels=8192 [q 2048 | k 2048 | v 4096], cols=3 oldest-first)."""
        for il, typ, row, off in self.rec.conv:
            if il == layer:
                return self._arr(typ, off, row).reshape(8192, 3)
        raise KeyError(layer)

    def ple_history(self) -> np.ndarray:
        """Engram conv history, numpy (channels=8192 = 4 streams x 2048, cols=9 oldest-first)."""
        il, row, off = self.rec.ple[0]
        n = row // 4
        return np.frombuffer(self.buf, np.float32, count=n, offset=off).astype(np.float32).reshape(8192, n // 8192)

    def kv_k(self, j: int) -> np.ndarray:
        typ, row, off = self.attn.k[j]
        return self._arr(typ, off, row * self.attn.cell_count).reshape(self.attn.cell_count, -1)

    def kv_v(self, j: int) -> np.ndarray:
        typ, row, off = self.attn.v[j]
        return self._arr(typ, off, row * self.attn.cell_count).reshape(self.attn.cell_count, -1)

    def idx_k(self, j: int) -> np.ndarray:
        typ, row, off = self.idx.k[j]
        return self._arr(typ, off, row * self.idx.cell_count).reshape(self.idx.cell_count, -1)

    def tokens(self) -> np.ndarray:
        return self.attn.ext[:, 2].copy()

    def component_bytes(self) -> dict:
        def s(lst, cells, kv=True):
            return int(sum(r * (cells if kv else 1) for _, r, _ in lst)) if kv else 0
        out = {
            "header_arch": 4 + len(self.arch),
            "attn_kv_meta": None, "attn_k": int(sum(r * self.attn.cell_count for _, r, _ in self.attn.k)),
            "attn_v": int(sum(r * self.attn.cell_count for _, r, _ in self.attn.v)),
            "gdn_conv": int(sum(r for _, _, r, _ in self.rec.conv)),
            "engram_conv_history": int(sum(r for _, r, _ in self.rec.ple)),
            "gdn_state": int(sum(r for _, _, r, _ in self.rec.state)),
            "indexer_k": int(sum(r * self.idx.cell_count for _, r, _ in self.idx.k)) if self.idx else 0,
        }
        payload = sum(v for k, v in out.items() if v is not None and k != "header_arch")
        out["attn_kv_meta"] = None
        out["structural_overhead"] = self.size - payload - out["header_arch"]
        return out


def _parse_kv(r: _R, with_v: bool) -> KVSection:
    start = r.o
    n_stream = r.u32()
    assert n_stream == 1, n_stream
    cell_count = r.u32()
    pos = np.empty(cell_count, np.int32)
    ext = np.empty((cell_count, 3), np.int32)
    for i in range(cell_count):
        pos[i] = r.i32()
        n_seq = r.u32()
        ext[i] = struct.unpack_from("<iii", r.b, r.o); r.o += 12   # has_cell_ext(): M-RoPE + PLE token ids
        for _ in range(n_seq):
            r.i32()
    sec = KVSection(n_stream, cell_count, pos, ext, start=start)
    if cell_count == 0:
        sec.end = r.o
        return sec
    sec.v_trans = r.u32()
    sec.n_layer = r.u32()
    sec.n_rot = (r.u32(), r.u32())
    for _ in range(sec.n_layer):
        t = GGML_TYPE[r.i32()]
        row = r.u64()
        off, _ = r.raw(row * cell_count)
        sec.k.append((t, row, off))
    if with_v:
        assert sec.v_trans == 0, "transposed V not handled"
        for _ in range(sec.n_layer):
            t = GGML_TYPE[r.i32()]
            row = r.u64()
            off, _ = r.raw(row * cell_count)
            sec.v.append((t, row, off))
    sec.end = r.o
    return sec


def _parse_rec(r: _R) -> RecSection:
    start = r.o
    cell_count = r.u32()
    pos = np.empty(cell_count, np.int32)
    for i in range(cell_count):
        pos[i] = r.i32()
        n_seq = r.u32()
        for _ in range(n_seq):
            r.i32()
    sec = RecSection(cell_count, pos, start=start)
    s_trans = r.u32()
    n_layer = r.u32()
    assert s_trans == 0 and n_layer == 40, (s_trans, n_layer)
    for il in RECURRENT_LAYERS:
        t = GGML_TYPE[r.i32()]
        row = r.u64()
        off, _ = r.raw(row * cell_count)
        sec.conv.append((il, t, row * cell_count, off))
        if il == PLE_LAYER:
            prow = r.u64()
            poff, _ = r.raw(prow * cell_count)
            sec.ple.append((il, prow * cell_count, poff))
    for il in RECURRENT_LAYERS:
        t = GGML_TYPE[r.i32()]
        row = r.u64()
        off, _ = r.raw(row * cell_count)
        sec.state.append((il, t, row * cell_count, off))
    sec.end = r.o
    return sec


def read_light(path: str, want_states: bool = False) -> dict:
    """Seek-based reader: token ids/positions, Engram history, optionally GDN conv+state.

    Reads only metadata and the requested rows (a few hundred KB instead of the whole blob)."""
    import os
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        def rd(n):
            b = f.read(n)
            if len(b) != n:
                raise ValueError("short read")
            return b
        u32 = lambda: struct.unpack("<I", rd(4))[0]
        i32 = lambda: struct.unpack("<i", rd(4))[0]
        u64 = lambda: struct.unpack("<Q", rd(8))[0]
        n = u32(); arch = rd(n).decode(); assert arch == "qwen4exp"
        assert u32() == 1
        cells = u32()
        meta = np.frombuffer(rd(24 * cells), dtype=np.int32).reshape(cells, 6)   # pos, n_seq, x, y, tok, seq (n_seq==1)
        assert np.all(meta[:, 1] == 1), "multi-sequence cells not handled by light reader"
        pos, toks = meta[:, 0].copy(), meta[:, 4].copy()
        v_trans, n_layer, _, _ = u32(), u32(), u32(), u32()
        assert v_trans == 0 and n_layer == 10
        for _ in range(2 * n_layer):              # K then V per layer
            i32(); row = u64(); f.seek(row * cells, 1)
        rc = u32(); assert rc == 1
        i32(); n_seq = u32(); f.seek(4 * n_seq, 1)
        assert u32() == 0 and u32() == 40
        out = {"path": path, "size": size, "cells": cells, "pos": pos, "tokens": toks}
        conv = {}
        for il in RECURRENT_LAYERS:
            t = GGML_TYPE[i32()]; row = u64()
            if want_states:
                conv[il] = np.frombuffer(rd(row), np.float32).reshape(8192, 3).copy()
            else:
                f.seek(row, 1)
            if il == PLE_LAYER:
                prow = u64()
                out["ple_history"] = np.frombuffer(rd(prow), np.float32).reshape(8192, -1).copy()
        if want_states:
            out["gdn_conv"] = conv
            states = {}
            for il in RECURRENT_LAYERS:
                t = GGML_TYPE[i32()]; row = u64()
                states[il] = np.frombuffer(rd(row), np.float32).reshape(32, 128, 128).copy()
            out["gdn_state"] = states
    return out


def parse(path: str) -> NativeState:
    with open(path, "rb") as f:
        data = f.read()
    mv = memoryview(data)
    r = _R(mv)
    n = r.u32()
    arch = bytes(mv[r.o:r.o + n]).decode(); r.o += n
    assert arch == "qwen4exp", arch
    attn = _parse_kv(r, with_v=True)
    rec = _parse_rec(r)
    idx = _parse_kv(r, with_v=False) if r.o < len(data) else None
    if r.o != len(data):
        raise ValueError(f"{path}: consumed {r.o} of {len(data)} bytes")
    st = NativeState(path, len(data), arch, attn, rec, idx, buf=data)
    # structural checks
    assert len(rec.conv) == 30 and len(rec.state) == 30 and len(rec.ple) == 1
    assert attn.n_layer == 10 and (idx is None or idx.n_layer == 10)
    if idx is not None:
        assert idx.cell_count == attn.cell_count and np.array_equal(idx.pos, attn.pos)
    return st
