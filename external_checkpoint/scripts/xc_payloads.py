"""Step 3: sampled weight payloads -- template edit vs quantization vs weight change.

For every tensor of a remote main shard, one block-aligned window (position from a hash of
the tensor name, <= 16 KiB; tensors <= 64 KiB whole) is range-read and compared with the
same elements of our immutable BF16 GGUF (local, read-only):

  exact_requant   the window's bytes equal the runtime's own no-imatrix quantization
                  (ggml_quantize_chunk, libggml-base f7c9e791) of the BF16 values.
                  Exact equality means the weights are the official BF16 weights and the
                  quantizer used no importance matrix. Any edit of a weight by more than a
                  fraction of a quantization step would break it.
  relerr          ||dequant(window) - bf16|| / ||bf16||, for types that cannot be re-derived
                  (imatrix-weighted or imatrix-requiring types).

Positive control: the same test on our stock UD-Q4_K_M (local) reproduces its Q8_0 and
token_embd tensors exactly and fails on its imatrix-quantized expert tensors.

Files examined:
  A  DavidAU TBrill-2.0 Q4_K_M main shard       (the coordinator's target)
  B  DavidAU TBrill-2.0 Q8_0 main shard          (Q8_0 is imatrix-independent: decisive identity test)
  C  DavidAU GSQ-RCO-TBrill IQ2_S vs ISTA-DASLab GSQ-RCO IQ2_S (byte equality at equal offsets)
Outputs: results/payloads.json
"""
from __future__ import annotations

import collections
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402
import xc_headers as H  # noqa: E402
from inventory import component_of  # noqa: E402

WIN = 16384
WIN_PAIR = 4096
WHOLE = 65536
THREADS = 16


def frac_of(name: str, salt: str = "xc") -> float:
    return int(hashlib.sha256((salt + name).encode()).hexdigest()[:8], 16) / 2**32


def window(t: dict, max_bytes: int, salt: str = "xc") -> tuple[int, int, int, int]:
    """(byte offset in tensor, byte length, first element, element count)."""
    be, bb = X.G.BLOCK[t["type"]]
    if t["n_bytes"] <= WHOLE and max_bytes >= WIN:
        return 0, t["n_bytes"], 0, t["n_bytes"] // bb * be
    off, n, e0 = X.block_window(t, frac_of(t["name"], salt), max_bytes)
    # align the element window to 256 so any other file's block structure can cover it
    if be < 256 and e0 % 256:
        e0 -= e0 % 256
        off = e0 // be * bb
    nel = n // bb * be
    if be < 256 and nel % 256 and nel > 256:
        nel -= nel % 256
        n = nel // be * bb
    return off, n, e0, nel


class Ref:
    """Our immutable BF16 GGUF (read-only) and stock UD-Q4_K_M main shard."""

    def __init__(self):
        self.bf16, _ = X.local_header(X.STOCK_BF16)
        self.B = X.tensor_map(self.bf16)
        self.stock, _ = X.local_header(X.STOCK_MAIN)
        self.S = X.tensor_map(self.stock)

    def bf16_values(self, name: str, e0: int, nel: int) -> np.ndarray:
        t = self.B[name]
        if t["type"] == "BF16":
            return X.bf16_to_f32(X.local_bytes(X.STOCK_BF16, t["abs_offset"] + 2 * e0, 2 * nel))
        if t["type"] == "F32":
            return np.frombuffer(X.local_bytes(X.STOCK_BF16, t["abs_offset"] + 4 * e0, 4 * nel), dtype=np.float32)
        raise ValueError(t["type"])

    def stock_window(self, name: str, e0: int, nel: int) -> tuple[str, bytes] | None:
        t = self.S.get(name)
        if t is None:
            return None
        be, bb = X.G.BLOCK[t["type"]]
        if e0 % be or nel % be:
            return None
        return t["type"], X.local_bytes(X.STOCK_MAIN, t["abs_offset"] + e0 // be * bb, nel // be * bb)


def relerr(x: np.ndarray, ref: np.ndarray) -> float:
    d = float(np.linalg.norm(ref))
    return float(np.linalg.norm(x - ref) / d) if d > 0 else float(np.linalg.norm(x))


def exactness(raw: bytes, typ: str, ref: np.ndarray) -> dict:
    """Does raw equal the runtime's no-imatrix quantization of ref? Per-block match fraction too."""
    if typ == "F32":
        rq = ref.astype(np.float32).tobytes()
    else:
        rq = X.ggml_requant(ref, typ, ref.size)
    if rq is None:
        return {"exact_requant": None, "block_match_fraction": None}
    be, bb = X.G.BLOCK[typ]
    a = np.frombuffer(raw, dtype=np.uint8).reshape(-1, bb)
    b = np.frombuffer(rq, dtype=np.uint8).reshape(-1, bb)
    eq = (a == b).all(axis=1)
    return {"exact_requant": bool(eq.all()), "block_match_fraction": round(float(eq.mean()), 6)}


def examine_file(ref: Ref, key: str, path: str, hdr: dict, label: str, control: bool) -> list[dict]:
    X._final_url(X.hf_url(key, path))
    jobs = []
    for t in hdr["tensors"]:
        off, n, e0, nel = window(t, WIN)
        jobs.append((t, off, n, e0, nel))

    def one(job):
        t, off, n, e0, nel = job
        a = t["abs_offset"] + off
        raw = X.fetch(key, path, (a, a + n - 1))
        be, bb = X.G.BLOCK[t["type"]]
        raw = raw[: nel // be * bb]
        refv = ref.bf16_values(t["name"], e0, nel)
        dq = X.dequant(raw, t["type"])
        rec = {"name": t["name"], "component": component_of(t["name"])[0], "type": t["type"],
               "ref_type": ref.B[t["name"]]["type"], "e0": e0, "n_elements": nel,
               "relerr_vs_bf16": relerr(dq, refv), **exactness(raw, t["type"], refv)}
        if control:
            sw = ref.stock_window(t["name"], e0, nel)
            if sw is not None:
                st, sraw = sw
                sdq = X.dequant(sraw, st)
                rec["stock_type"] = st
                rec["stock_relerr_vs_bf16"] = relerr(sdq, refv)
                rec["stock_exact_requant"] = exactness(sraw, st, refv)["exact_requant"]
                rec["relerr_vs_stock"] = relerr(dq, sdq)
        return rec

    with ThreadPoolExecutor(THREADS) as ex:
        out = list(ex.map(one, jobs))
    print(label, "done", len(out), flush=True)
    return out


def summarise(recs: list[dict], stock: bool = False) -> dict:
    by = collections.defaultdict(list)
    for r in recs:
        by[(r["component"], r["type"])].append(r)
    rows = []
    for (comp, typ), rs in sorted(by.items()):
        ex = [r["exact_requant"] for r in rs if r["exact_requant"] is not None]
        row = {"component": comp, "type": typ, "n_tensors": len(rs),
               "exact_requant": f"{sum(ex)}/{len(ex)}" if ex else "n/a",
               "min_block_match": min((r["block_match_fraction"] for r in rs if r["block_match_fraction"] is not None),
                                      default=None),
               "median_relerr_vs_bf16": float(np.median([r["relerr_vs_bf16"] for r in rs]))}
        if stock:
            st = collections.Counter(r.get("stock_type") for r in rs)
            sx = [r["stock_exact_requant"] for r in rs if r.get("stock_exact_requant") is not None]
            row.update({"stock_types": dict(st),
                        "stock_exact_requant": f"{sum(sx)}/{len(sx)}" if sx else "n/a",
                        "median_stock_relerr_vs_bf16": float(np.median([r["stock_relerr_vs_bf16"] for r in rs
                                                                        if "stock_relerr_vs_bf16" in r] or [np.nan]))})
        rows.append(row)
    ex_all = [r["exact_requant"] for r in recs if r["exact_requant"] is not None]
    w = sum(r["n_elements"] for r in recs if r["exact_requant"])
    return {"tensors": len(recs), "re_derivable": len(ex_all), "exact": sum(ex_all),
            "elements_checked_exact": w,
            "not_exact": [r["name"] for r in recs if r["exact_requant"] is False],
            "by_component_type": rows}


def pair_compare(ref: Ref, a_hdr: dict, b_hdr: dict) -> dict:
    """ISTA-DASLab (a) vs DavidAU (b) GSQ-RCO IQ2_S: byte equality at the same tensor-relative windows."""
    ka, pa = H.MAIN_FULL["daslab_gsq_iq2s"]
    kb, pb = H.MAIN_FULL["davidau_gsq_iq2s"]
    X._final_url(X.hf_url(ka, pa))
    X._final_url(X.hf_url(kb, pb))
    A, B = X.tensor_map(a_hdr), X.tensor_map(b_hdr)

    def one(name):
        ta, tb = A[name], B[name]
        off, n, e0, nel = window(ta, WIN_PAIR, salt="pair")
        ra = X.fetch(ka, pa, (ta["abs_offset"] + off, ta["abs_offset"] + off + n - 1))
        rb = X.fetch(kb, pb, (tb["abs_offset"] + off, tb["abs_offset"] + off + n - 1))
        be, bb = X.G.BLOCK[ta["type"]]
        raw = ra[: nel // be * bb]
        refv = ref.bf16_values(name, e0, nel)
        rec = {"name": name, "component": component_of(name)[0], "type": ta["type"], "bytes": n,
               "identical": ra == rb, "relerr_vs_bf16": relerr(X.dequant(raw, ta["type"]), refv), "e0": e0,
               "n_elements": nel}
        rec.update(exactness(raw, ta["type"], refv))
        return rec

    with ThreadPoolExecutor(THREADS) as ex:
        recs = list(ex.map(one, [t["name"] for t in a_hdr["tensors"]]))
    by = collections.defaultdict(list)
    for r in recs:
        by[r["type"]].append(r)
    return {"tensors": len(recs), "bytes_compared_each": sum(r["bytes"] for r in recs),
            "identical": sum(r["identical"] for r in recs),
            "data_start": {"daslab": a_hdr["data_start"], "davidau": b_hdr["data_start"],
                           "delta": b_hdr["data_start"] - a_hdr["data_start"]},
            "daslab_exactness_by_type": {
                t: {"n": len(rs), "exact_requant": (f"{sum(1 for r in rs if r['exact_requant'])}/"
                                                    f"{sum(1 for r in rs if r['exact_requant'] is not None)}"),
                    "median_relerr_vs_bf16": float(np.median([r["relerr_vs_bf16"] for r in rs]))}
                for t, rs in sorted(by.items())},
            "not_identical": [r["name"] for r in recs if not r["identical"]]}


def main() -> None:
    ref = Ref()
    hdr = {}
    for lab in ("davidau_q4km", "davidau_q8_0", "davidau_gsq_iq2s", "daslab_gsq_iq2s"):
        k, p = H.MAIN_FULL[lab]
        hdr[lab], _ = X.remote_header(k, p)

    k, p = H.MAIN_FULL["davidau_q4km"]
    a = examine_file(ref, k, p, hdr["davidau_q4km"], "A davidau_q4km", control=True)
    k, p = H.MAIN_FULL["davidau_q8_0"]
    b = examine_file(ref, k, p, hdr["davidau_q8_0"], "B davidau_q8_0", control=False)
    c = pair_compare(ref, hdr["daslab_gsq_iq2s"], hdr["davidau_gsq_iq2s"])

    X.write_json("payloads.json", {
        "method": {"window_bytes": WIN, "whole_tensor_if_at_most": WHOLE, "pair_window_bytes": WIN_PAIR,
                   "reference": "local immutable BF16 GGUF (models/float), read-only",
                   "requantizer": "ggml_quantize_chunk from the runtime's libggml-base (f7c9e791), imatrix=NULL"},
        "A_davidau_q4km": {"summary": summarise(a, stock=True), "tensors": a},
        "B_davidau_q8_0": {"summary": summarise(b), "tensors": b},
        "C_gsq_iq2s_pair": c,
    }, __file__)
    for lab, s in (("A", summarise(a, True)), ("B", summarise(b))):
        print(lab, {k: s[k] for k in ("tensors", "re_derivable", "exact", "elements_checked_exact")},
              "not exact:", s["not_exact"][:10])
    print("C", {k: c[k] for k in ("tensors", "identical", "data_start")}, c["daslab_exactness_by_type"])


if __name__ == "__main__":
    main()
