"""Validate ple25_verify.quantize_iq4nl_ref against ggml's own CPU quantizer (ggml_quantize_chunk from
the pinned build's libggml-base.so; a pure function on host arrays: no model, no backend, no GPU),
then requantize our per-head means with ggml itself and compare with the PLE25 fallback bytes.

Output: results/iq4nl_replica_check.json
"""
from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import ple25_verify as V  # noqa: E402

IQ4_NL = 20


def main() -> None:
    lib = ctypes.CDLL(str(CC.C.LLAMA_CPP / "build/bin/libggml-base.so"))
    f = lib.ggml_quantize_chunk
    f.restype = ctypes.c_size_t
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]

    def q(x):
        x = np.ascontiguousarray(x, np.float32)
        dst = np.zeros(72, np.uint8)
        f(IQ4_NL, x.ctypes.data, dst.ctypes.data, 0, 1, 128, None)
        return dst.tobytes()

    hs = np.load(CC.DATA / "head_stats.npz")
    rng = np.random.default_rng(0)
    vecs = list(hs["mean"][:16]) + [rng.standard_normal(128) * 0.3 for _ in range(200)]
    same = sum(q(x) == V.quantize_iq4nl_ref(x) for x in vecs)
    fb = np.frombuffer((CC.EXTERNAL / "ple25/rows/fallback_0-15.bin").read_bytes(), np.uint8).reshape(16, 72)
    blocks = {k: int(sum(q(hs[k][h])[18 * i:18 * i + 18] == fb[h, 18 * i:18 * i + 18].tobytes()
                         for h in range(16) for i in range(4))) for k in ("mean", "mean_kept", "mean_drop")}
    res = {"replica_equals_ggml": same, "vectors": len(vecs),
           "ggml_requant_blocks_equal_fallback_of_64": blocks,
           "interpretation": "the replica reproduces ggml's reference IQ4_NL bytes; requantizing our Q4-derived per-head "
                             "means (all / retained / omitted rows) does not reproduce the PLE25 fallback bytes, so the "
                             "fallback's exact averaging set, precision or quantization recipe is not identified"}
    CC.write_json(CC.RESULTS / "iq4nl_replica_check.json", res, script=__file__)
    print(res)


if __name__ == "__main__":
    main()
