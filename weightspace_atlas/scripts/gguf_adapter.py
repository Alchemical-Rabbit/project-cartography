"""Read-only GGUF -> Theta adapter for Qwen4-35B-A3B (PROTOCOL.md §2).

Every slice is cut from memory-mapped GGUF bytes (the immutable BF16 conversion or the stock
UD-Q4_K_M shards). It is returned as a bounded float32 array in logical (n_out, n_in) orientation,
the reverse of ggml ne, which is also PyTorch's Linear layout and therefore Theta's row
convention. The adapter never writes to a checkpoint and never materializes a dense F32 model.

Precision codes:
  bf16      BF16 GGUF bytes, exact
  q4        stock UD-Q4_K_M bytes, dequantized with the pinned gguf-py (Cartography's routine)
  rq_<T>    pinned-ggml ggml_quantize_chunk(BF16 values, imatrix=NULL) -> dequant  (plain requant)

`python gguf_adapter.py` runs the verification suite and writes results/adapter_verification.json.
"""
from __future__ import annotations

import sys
from pathlib import Path

import json
import struct
from dataclasses import dataclass, field, asdict
from functools import lru_cache

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import carto_common as C          # noqa: E402  (pinned gguf-py on path)
import xc_common as X             # noqa: E402  (ctypes requant into the pinned libggml-base)

gguf = C.gguf
N_EXP, I_EXP, D = 256, 512, 2048
NK, NV, HD = 16, 32, 128
HF_PREFIX = "model.language_model.layers.{L}."


@dataclass
class Slice:
    unit: str
    component: str
    role: str
    layer: int | None
    gguf_name: str
    hf_name: str | None
    rows: tuple[int, int]               # row range in the flattened (prod(ne[1:]), ne[0]) view
    logical_shape: tuple[int, ...]
    precision: str
    ggml_type: str
    file: str
    byte_range: tuple[int, int]         # absolute [start, end) in that file, of the source bytes
    expert: int | None = None
    value_head: int | None = None
    key_head: int | None = None
    normalization: str = "none (raw dequantized values; Theta applies none)"
    notes: dict = field(default_factory=dict)

    def record(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------- raw row access
def _src(precision: str) -> str:
    return "q4" if precision == "q4" else "bf16"


@lru_cache(maxsize=None)
def _tensor(name: str, source: str):
    path, t = C.tensor_index(source)[name]
    return path, t


def _row_view(name: str, source: str):
    """(path, ReaderTensor, 2-D view with one row per output row, bytes per row, n_in)."""
    path, t = _tensor(name, source)
    n_in = int(t.shape[0])
    data = np.asarray(t.data)
    qt = t.tensor_type
    if qt == gguf.GGMLQuantizationType.BF16:
        v = (data.view(np.uint16) if data.dtype != np.uint16 else data).reshape(-1, n_in)
        rb = 2 * n_in
    elif qt == gguf.GGMLQuantizationType.F32:
        v = data.view(np.float32).reshape(-1, n_in)
        rb = 4 * n_in
    elif qt == gguf.GGMLQuantizationType.F16:
        v = data.view(np.float16).reshape(-1, n_in)
        rb = 2 * n_in
    else:
        v = data.reshape(-1, data.shape[-1])
        rb = int(data.shape[-1])
    return path, t, v, rb, n_in


def read_rows(name: str, r0: int, r1: int, precision: str) -> tuple[np.ndarray, dict]:
    """float32 rows [r0, r1) of the flattened (n_rows, n_in) view, plus byte provenance."""
    source = _src(precision)
    path, t, v, rb, n_in = _row_view(name, source)
    qt = t.tensor_type
    sub = np.array(v[r0:r1])
    if qt == gguf.GGMLQuantizationType.BF16:
        arr = (sub.astype(np.uint32) << 16).view(np.float32)
    elif qt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        arr = sub.astype(np.float32)
    else:
        arr = gguf.quants.dequantize(sub, qt).reshape(r1 - r0, n_in).astype(np.float32)
    prov = {"file": path.split("/")[-1], "ggml_type": qt.name,
            "byte_range": (int(t.data_offset) + r0 * rb, int(t.data_offset) + r1 * rb)}
    if precision.startswith("rq_"):
        typ = precision[3:]
        raw = X.ggml_requant(arr.reshape(-1), typ, n_in)
        assert raw is not None, f"requant to {typ} failed (row length {n_in})"
        arr = X.dequant(raw, typ).reshape(arr.shape).astype(np.float32)
        prov["ggml_type"] = f"{typ} (requant of BF16, imatrix=NULL)"
    return np.ascontiguousarray(arr), prov


def _slice(unit, component, role, layer, name, hf, r0, r1, shape, precision, **kw):
    arr, prov = read_rows(name, r0, r1, precision)
    arr = arr.reshape(shape)
    s = Slice(unit=unit, component=component, role=role, layer=layer, gguf_name=name, hf_name=hf,
              rows=(r0, r1), logical_shape=tuple(shape), precision=precision, ggml_type=prov["ggml_type"],
              file=prov["file"], byte_range=prov["byte_range"], **kw)
    return s, arr


# ---------------------------------------------------------------- units
def expert(L: int, e: int, precision: str = "bf16") -> list[tuple[Slice, np.ndarray]]:
    hf = HF_PREFIX.format(L=L) + "mlp.experts."
    u = f"L{L}.E{e}"
    return [
        _slice(u, "routed_expert", "gate", L, f"blk.{L}.ffn_gate_exps.weight", hf + f"gate_up_proj[{e}][:512]",
               e * I_EXP, (e + 1) * I_EXP, (I_EXP, D), precision, expert=e),
        _slice(u, "routed_expert", "up", L, f"blk.{L}.ffn_up_exps.weight", hf + f"gate_up_proj[{e}][512:]",
               e * I_EXP, (e + 1) * I_EXP, (I_EXP, D), precision, expert=e),
        _slice(u, "routed_expert", "down", L, f"blk.{L}.ffn_down_exps.weight", hf + f"down_proj[{e}]",
               e * D, (e + 1) * D, (D, I_EXP), precision, expert=e),
    ]


def shared_expert(L: int, precision: str = "bf16") -> list[tuple[Slice, np.ndarray]]:
    hf = HF_PREFIX.format(L=L) + "mlp.shared_expert."
    u = f"L{L}.shared"
    return [
        _slice(u, "shared_expert", "gate", L, f"blk.{L}.ffn_gate_shexp.weight", hf + "gate_proj.weight", 0, I_EXP, (I_EXP, D), precision),
        _slice(u, "shared_expert", "up", L, f"blk.{L}.ffn_up_shexp.weight", hf + "up_proj.weight", 0, I_EXP, (I_EXP, D), precision),
        _slice(u, "shared_expert", "down", L, f"blk.{L}.ffn_down_shexp.weight", hf + "down_proj.weight", 0, D, (D, I_EXP), precision),
    ]


def hf_value_head(j: int) -> int:
    """GGUF value head j -> HF value head (converter interleave; verified in verify())."""
    return 2 * (j % NK) + j // NK


def gdn_key_head(L: int, k: int, precision: str = "bf16"):
    name = f"blk.{L}.attn_qkv_gate.weight"
    hf = HF_PREFIX.format(L=L) + "linear_attn.in_proj_qkv.weight"
    u = f"L{L}.K{k}"
    return [
        _slice(u, "gdn_key_head", "q", L, name, hf + f"[{k * HD}:{(k + 1) * HD}]", k * HD, (k + 1) * HD, (HD, D), precision, key_head=k),
        _slice(u, "gdn_key_head", "k", L, name, hf + f"[{2048 + k * HD}:{2048 + (k + 1) * HD}]", 2048 + k * HD, 2048 + (k + 1) * HD,
               (HD, D), precision, key_head=k),
    ]


def gdn_value_head(L: int, j: int, precision: str = "bf16"):
    name = f"blk.{L}.attn_qkv_gate.weight"
    h = hf_value_head(j)
    P = HF_PREFIX.format(L=L) + "linear_attn."
    u = f"L{L}.V{j}"
    kw = dict(value_head=j, key_head=j % NK, notes={"hf_value_head": h})
    return [
        _slice(u, "gdn_value_head", "v", L, name, P + f"in_proj_qkv.weight[{4096 + h * HD}:{4096 + (h + 1) * HD}]",
               4096 + j * HD, 4096 + (j + 1) * HD, (HD, D), precision, **kw),
        _slice(u, "gdn_value_head", "z", L, name, P + f"in_proj_z.weight[{h * HD}:{(h + 1) * HD}]",
               8192 + j * HD, 8192 + (j + 1) * HD, (HD, D), precision, **kw),
    ]


def gdn_beta_alpha(L: int, precision: str = "bf16"):
    name = f"blk.{L}.ssm_beta_alpha.weight"
    P = HF_PREFIX.format(L=L) + "linear_attn."
    u = f"L{L}.BA"
    return [
        _slice(u, "gdn_layer", "beta", L, name, P + "in_proj_b.weight (rows permuted by hf_value_head)", 0, NV, (NV, D), precision),
        _slice(u, "gdn_layer", "alpha", L, name, P + "in_proj_a.weight (rows permuted by hf_value_head)", NV, 2 * NV, (NV, D), precision),
    ]


def hc_inject(L: int = 0, kind: str = "attn", precision: str = "bf16"):
    name = f"blk.{L}.hc_{kind}_down_inject.weight"
    hf = HF_PREFIX.format(L=L) + f"{'attn' if kind == 'attn' else 'mlp'}_hyper_connection.block_inject_weight.weight"
    return [_slice(f"L{L}.hc_{kind}_inject", f"hc_{kind}_inject", "inject", L, name, hf, 256, 260, (4, 4 * D), precision)]


def gate_inp_rows(L: int, experts, precision: str = "bf16") -> np.ndarray:
    """Router rows (F32 in both files); used only as a conventional routing baseline."""
    arr, _ = read_rows(f"blk.{L}.ffn_gate_inp.weight", 0, N_EXP, precision)
    return arr[np.asarray(experts)]


# ---------------------------------------------------------------- HF safetensors slice reads (verification only)
@lru_cache(maxsize=None)
def _hf_header(fname: str):
    with open(C.HF_STOCK / fname, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def hf_slice(name: str, lead: int | None = None) -> np.ndarray:
    fname = C.hf_weight_map()[name]
    n, hdr = _hf_header(fname)
    h = hdr[name]
    assert h["dtype"] == "BF16", h["dtype"]
    shape = h["shape"]
    a, b = h["data_offsets"]
    if lead is None:
        off, cnt, out_shape = a, (b - a) // 2, shape
    else:
        per = int(np.prod(shape[1:]))
        off, cnt, out_shape = a + lead * per * 2, per, shape[1:]
    with open(C.HF_STOCK / fname, "rb") as f:
        f.seek(8 + n + off)
        u16 = np.frombuffer(f.read(cnt * 2), dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(out_shape)


# ---------------------------------------------------------------- verification
def verify() -> dict:
    out = {}
    L, e = 19, 1
    # (1) against Cartography's whole-tensor routine (bf16 and q4)
    for prec in ("bf16", "q4"):
        mine = {s.role: a for s, a in expert(L, e, prec)}
        for role, nm in (("gate", "ffn_gate_exps"), ("up", "ffn_up_exps"), ("down", "ffn_down_exps")):
            ref = C.tensor_f32(f"blk.{L}.{nm}.weight", prec)[e]
            out[f"expert_vs_carto_{prec}_{role}"] = bool(np.array_equal(mine[role], ref))
    # (2) against HF (exact bf16)
    b = {s.role: a for s, a in expert(L, e, "bf16")}
    gu = hf_slice(HF_PREFIX.format(L=L) + "mlp.experts.gate_up_proj", e)
    dn = hf_slice(HF_PREFIX.format(L=L) + "mlp.experts.down_proj", e)
    out["expert_vs_hf_gate"] = bool(np.array_equal(b["gate"], gu[:I_EXP]))
    out["expert_vs_hf_up"] = bool(np.array_equal(b["up"], gu[I_EXP:]))
    out["expert_vs_hf_down"] = bool(np.array_equal(b["down"], dn))
    sh = {s.role: a for s, a in shared_expert(L, "bf16")}
    for role in ("gate", "up", "down"):
        out[f"shared_vs_hf_{role}"] = bool(np.array_equal(sh[role], hf_slice(HF_PREFIX.format(L=L) + f"mlp.shared_expert.{role}_proj.weight")))
    # (3) GDN heads: GGUF value head j <-> HF head, key head sharing
    G = 0
    P = HF_PREFIX.format(L=G) + "linear_attn."
    hq = hf_slice(P + "in_proj_qkv.weight"); hz = hf_slice(P + "in_proj_z.weight")
    ha = hf_slice(P + "in_proj_a.weight"); hb = hf_slice(P + "in_proj_b.weight")
    okv = okz = oka = okb = okq = True
    for j in range(NV):
        h = hf_value_head(j)
        v, z = [a for _, a in gdn_value_head(G, j)]
        okv &= np.array_equal(v, hq[4096 + h * HD: 4096 + (h + 1) * HD])
        okz &= np.array_equal(z, hz[h * HD:(h + 1) * HD])
    ba = {s.role: a for s, a in gdn_beta_alpha(G)}
    perm = [hf_value_head(j) for j in range(NV)]
    oka = np.array_equal(ba["alpha"], ha[perm]); okb = np.array_equal(ba["beta"], hb[perm])
    for k in range(NK):
        q, kk = [a for _, a in gdn_key_head(G, k)]
        okq &= np.array_equal(q, hq[k * HD:(k + 1) * HD]) and np.array_equal(kk, hq[2048 + k * HD:2048 + (k + 1) * HD])
    a_log = hf_slice(P + "A_log").astype(np.float64)
    ssm_a = C.tensor_f32(f"blk.{G}.ssm_a", "bf16").astype(np.float64)
    out.update({"gdn_v_rows_hf_interleave": bool(okv), "gdn_z_rows_hf_interleave": bool(okz),
                "gdn_alpha_rows_hf_interleave": bool(oka), "gdn_beta_rows_hf_interleave": bool(okb),
                "gdn_qk_rows_identity": bool(okq),
                "gdn_ssm_a_vs_minus_exp_A_log_interleaved_max_rel": float(np.max(np.abs(ssm_a + np.exp(a_log[perm])) / np.abs(ssm_a))),
                "gdn_native_key_head_rule": "value head j uses key head j % 16 (ggml-cpu ops.cpp gated_delta_net: iq1 = iv1 % neq1)",
                "gdn_hf_semantics": "HF value head h uses key head h // 2 (repeat_interleave); hf_value_head(j) // 2 == j % 16 for all j: "
                                    + str(all(hf_value_head(j) // 2 == j % NK for j in range(NV)))})
    # (4) Cartography recurrent_timescales convention (beta = first 32 rows, alpha = last 32)
    full = C.tensor_f32(f"blk.{G}.ssm_beta_alpha.weight", "bf16")
    out["gdn_beta_alpha_vs_carto"] = bool(np.array_equal(full[:NV], ba["beta"]) and np.array_equal(full[NV:], ba["alpha"]))
    # (5) HC inject
    inj = hc_inject(0, "attn", "bf16")[0][1]
    out["hc_inject_vs_hf"] = bool(np.array_equal(inj, hf_slice(HF_PREFIX.format(L=0) + "attn_hyper_connection.block_inject_weight.weight")))
    out["hc_inject_vs_carto_hc_weights"] = bool(np.array_equal(inj, C.tensor_f32("blk.0.hc_attn_down_inject.weight", "bf16")[-4:]))
    rq = hc_inject(0, "attn", "rq_Q8_0")[0][1]; q4 = hc_inject(0, "attn", "q4")[0][1]
    out["hc_inject_rq_Q8_0_equals_stock_q4"] = bool(np.array_equal(rq, q4))
    # (6) native expert computation on random inputs (float64): down(silu(gate x) * up x) vs HF fused split
    rng = np.random.default_rng(0)
    x = rng.standard_normal((D, 4))
    g, u, d = (b[r].astype(np.float64) for r in ("gate", "up", "down"))
    y_adapter = d @ ((g @ x) / (1 + np.exp(-(g @ x))) * (u @ x))
    gu64 = gu.astype(np.float64)
    h1 = gu64[:I_EXP] @ x
    y_hf = dn.astype(np.float64) @ (h1 / (1 + np.exp(-h1)) * (gu64[I_EXP:] @ x))
    out["expert_native_compute_equal_hf_chunk_order"] = bool(np.array_equal(y_adapter, y_hf))
    out["byte_provenance_example"] = [s.record() for s, _ in expert(L, e, "q4")]
    return out


if __name__ == "__main__":
    res = verify()
    bad = [k for k, v in res.items() if v is False]
    W.write_json("adapter_verification.json", {"checks": res, "all_boolean_checks_pass": not bad, "failed": bad},
                 __file__, {"protocol_sha256": W.sha256_file(W.WSA / "PROTOCOL.md")})
    print("failed:", bad)
    sys.exit(1 if bad else 0)
