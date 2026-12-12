"""Minimal GGUF header parser for a byte prefix of a remote file.

Reads the magic, version, key/value metadata and tensor infos without
touching tensor data, so a ranged download of the first few MiB is enough.
Large arrays (token lists) are summarised, not materialised.

Pure Python. It never executes anything from the file.
"""
from __future__ import annotations

import hashlib
import struct

# GGUF value types
_T = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32", 7: "bool",
      8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64"}
_FMT = {"u8": "<B", "i8": "<b", "u16": "<H", "i16": "<h", "u32": "<I", "i32": "<i",
        "f32": "<f", "bool": "<?", "u64": "<Q", "i64": "<q", "f64": "<d"}
# ggml type ids needed here (ggml.h)
GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
              16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
              22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4"}
# (block elements, block bytes) for the types whose sizes are needed
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q8_0": (32, 34), "IQ4_NL": (32, 18),
         "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210), "IQ4_XS": (256, 136),
         "Q4_0": (32, 18), "Q5_0": (32, 22), "Q3_K": (256, 110), "Q2_K": (256, 84), "I32": (1, 4),
         "MXFP4": (32, 17)}


class _Buf:
    def __init__(self, b: bytes):
        self.b, self.o = b, 0

    def take(self, n: int) -> bytes:
        if self.o + n > len(self.b):
            raise EOFError("header extends past the downloaded prefix")
        s = self.b[self.o:self.o + n]
        self.o += n
        return s

    def scalar(self, t: str):
        f = _FMT[t]
        return struct.unpack(f, self.take(struct.calcsize(f)))[0]

    def string(self) -> str:
        n = self.scalar("u64")
        return self.take(n).decode("utf-8", "replace")


def _value(buf: _Buf, vt: int, keep_array: int):
    t = _T[vt]
    if t == "str":
        return buf.string()
    if t == "arr":
        et = _T[buf.scalar("u32")]
        n = buf.scalar("u64")
        if et == "str":
            items = [buf.string() for _ in range(n)]
            if n > keep_array:
                h = hashlib.sha256("\x00".join(items).encode()).hexdigest()
                return {"array_of": "str", "len": n, "sha256": h}
            return items
        f = _FMT[et]
        raw = buf.take(struct.calcsize(f) * n)
        vals = list(struct.unpack("<" + f[1:] * n, raw)) if n else []
        if n > keep_array:
            return {"array_of": et, "len": n, "sha256": hashlib.sha256(raw).hexdigest()}
        return vals
    return buf.scalar(t)


def parse(prefix: bytes, keep_array: int = 64) -> dict:
    buf = _Buf(prefix)
    if buf.take(4) != b"GGUF":
        raise ValueError("not a GGUF file")
    version = buf.scalar("u32")
    n_tensors = buf.scalar("u64")
    n_kv = buf.scalar("u64")
    kv = {}
    for _ in range(n_kv):
        k = buf.string()
        vt = buf.scalar("u32")
        kv[k] = _value(buf, vt, keep_array)
    tensors = []
    for _ in range(n_tensors):
        name = buf.string()
        nd = buf.scalar("u32")
        ne = [buf.scalar("u64") for _ in range(nd)]
        tt = GGML_TYPES.get(buf.scalar("u32"), "?")
        off = buf.scalar("u64")
        tensors.append({"name": name, "ne": ne, "type": tt, "offset": off})
    align = int(kv.get("general.alignment", 32))
    data_start = (buf.o + align - 1) // align * align
    for t in tensors:
        n_el = 1
        for x in t["ne"]:
            n_el *= x
        be, bb = BLOCK.get(t["type"], (None, None))
        t["n_bytes"] = None if be is None else n_el // be * bb
        t["abs_offset"] = data_start + t["offset"]
    return {"version": version, "n_tensors": n_tensors, "n_kv": n_kv, "kv": kv,
            "tensors": tensors, "header_bytes": buf.o, "data_start": data_start, "alignment": align}
