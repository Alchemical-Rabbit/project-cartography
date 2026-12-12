"""Exact port of the qwen4exp Engram (PLE n-gram hash) addressing and its static projections.

Native reference: llm_graph_input_qwen4exp_ple::set_input,
src/models/qwen4exp.cpp:1315-1386 (pinned llama.cpp f7c9e791).

  ctx[0] = token at p;  ctx[s] = token at p-s for s = 1..n-1
  a predecessor that is missing (before the sequence start) or equal to EOS
  (<|endoftext|>, id 248044) cuts the window: it and everything older read as EOS.
  The token's own EOS does not cut.
  for n in 2..ngram_size:
      mixed_n = XOR_{j<n} (uint64(ctx[j]) * multiplier[j])        (wrapping uint64)
      row[h]  = mixed_n % vocab_size[h] + offset[h]   for the 8 heads h of order n
  heads 0..7 = bigrams, heads 8..15 = trigrams (head index = (n-2)*8 + g)

Static projections (build_ple, qwen4exp.cpp:1446-1518), for one position:
  e      = concat_h table[row[h]]                      2048 = 16 x 128 (head-major)
  key    = W_key e   -> 4 streams x 2048, then per-stream RMSNorm * gamma_key
  value  = W_value e -> 2048, shared by all streams
  gate_s = sigmoid(sgn(s) sqrt|s|),  s = <key_s, RMSNorm(h_s)*gamma_query> / sqrt(2048)   (context-dependent)
  gated_s = gate_s * value
  conv input_s = RMSNorm(gated_s) * gamma_conv_s  ==  RMSNorm(value) * gamma_conv_s  when gate_s^2 ms(value) >> eps
  conv_out = SiLU(depthwise causal conv over input at t, t-3, t-6, t-9)
  residual_s += gated_s + conv_out_s
"""
from __future__ import annotations

import subprocess
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402

N_EMBD = 2048
HC = 4
EPS = 1e-6


@lru_cache(maxsize=None)
def params() -> dict:
    md = C.fields("q4")
    p = {
        "layer": int(md["qwen4exp.ple.layers"][0]),
        "n_gram": int(md["qwen4exp.ple.ngram_size"]),
        "per_gram": int(md["qwen4exp.ple.heads_per_ngram"]),
        "conv_kernel": int(md["qwen4exp.ple.conv_kernel"]),
        "eos": int(md["qwen4exp.ple.eos_token_id"]),
        "image": int(md["qwen4exp.ple.image_token_id"]),
        "head_dim": int(md["qwen4exp.embedding_length_per_layer_input"]),
        "mult": [int(x) for x in md["qwen4exp.ple.layer_multipliers"]],
        "offsets": [int(x) for x in md["qwen4exp.ple.head_offsets"]],
        "sizes": [int(x) for x in md["qwen4exp.ple.head_vocab_sizes"]],
    }
    p["n_heads"] = (p["n_gram"] - 1) * p["per_gram"]
    p["dilation"] = p["n_gram"]
    p["hist"] = (p["conv_kernel"] - 1) * p["dilation"]
    return p


MASK64 = (1 << 64) - 1


def contexts(tokens, prefix=()) -> list[list[int]]:
    """Per-position n-gram context [tok, prev1, prev2] after EOS cuts (native semantics).

    ``prefix`` are earlier tokens of the same sequence (already in the KV cells)."""
    p = params()
    seq = list(prefix) + list(tokens)
    off = len(prefix)
    out = []
    for i in range(off, len(seq)):
        ctx = [seq[i]]
        cut = False
        for s in range(1, p["n_gram"]):
            j = i - s
            t = None if (cut or j < 0) else seq[j]
            cut = cut or t is None or t < 0 or t == p["eos"]
            ctx.append(p["eos"] if cut else t)
        out.append(ctx)
    return out


def mixed_values(ctx) -> list[int]:
    """mixed_n for n = 2..n_gram (uint64 wrapping)."""
    p = params()
    res = []
    for n in range(2, p["n_gram"] + 1):
        m = (ctx[0] * p["mult"][0]) & MASK64
        for j in range(1, n):
            m ^= (ctx[j] * p["mult"][j]) & MASK64
        res.append(m & MASK64)
    return res


def rows_for_ctx(ctx) -> np.ndarray:
    p = params()
    rows = np.empty(p["n_heads"], np.int64)
    for k, m in enumerate(mixed_values(ctx)):
        for g in range(p["per_gram"]):
            h = k * p["per_gram"] + g
            rows[h] = m % p["sizes"][h] + p["offsets"][h]
    return rows


def rows_for_tokens(tokens, prefix=()) -> np.ndarray:
    return np.stack([rows_for_ctx(c) for c in contexts(tokens, prefix)])


# ------------------------------------------------------------------ tokenizer
def tokenize(text: str) -> list[int]:
    """Native llama.cpp tokenizer, vocab-only load (no weights, no inference, no GPU)."""
    out = subprocess.run(
        [str(C.TOKENIZE_BIN), "-m", str(C.Q4_SHARDS[0]), "-p", text, "--ids", "--log-disable"],
        capture_output=True, text=True, env=C.no_gpu_env(), check=True)
    line = [l for l in out.stdout.strip().splitlines() if l.startswith("[")][-1]
    return [int(x) for x in line.strip("[]").split(",") if x.strip()]


@lru_cache(maxsize=None)
def vocab_pieces() -> list[str]:
    r = C._reader(str(C.Q4_SHARDS[0]))
    f = r.fields["tokenizer.ggml.tokens"]
    return [bytes(f.parts[f.data[i]]).decode("utf-8", "replace") for i in range(len(f.data))]


@lru_cache(maxsize=None)
def _byte_decoder() -> dict:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def text_of(tokens) -> str:
    """Decode token ids (GPT-2 byte-level pieces) to text."""
    dec = _byte_decoder()
    out = bytearray()
    for t in tokens:
        s = vocab_pieces()[int(t)]
        if all(ch in dec for ch in s):
            out += bytes(dec[ch] for ch in s)
        else:
            out += s.encode()
    return out.decode("utf-8", "replace")


def piece(t: int) -> str:
    """Readable token piece: spaces as ␣, newlines as ⏎."""
    return text_of([t]).replace(" ", "␣").replace("\n", "⏎")


# ------------------------------------------------------------------ weights
@lru_cache(maxsize=None)
def weights(source: str = "q4") -> dict:
    L = params()["layer"]
    w = {
        "key": C.tensor_f32(f"blk.{L}.ple_key.weight", source),        # (8192, 2048)
        "value": C.tensor_f32(f"blk.{L}.ple_value.weight", source),    # (2048, 2048)
        "norm_key": C.tensor_f32(f"blk.{L}.ple_norm_key.weight", source).reshape(HC, N_EMBD),
        "norm_query": C.tensor_f32(f"blk.{L}.ple_norm_query.weight", source).reshape(HC, N_EMBD),
        "norm_conv": C.tensor_f32(f"blk.{L}.ple_norm_conv.weight", source).reshape(HC, N_EMBD),
        "conv": C.tensor_f32(f"blk.{L}.ple_conv1d.weight", source),    # (8192, 4): [channel, k]
    }
    return w


def table_rows(rows, source: str = "q4") -> np.ndarray:
    flat = np.asarray(rows).reshape(-1)
    return C.tensor_rows_f32("per_layer_token_embd.weight", flat, source).reshape(*np.shape(rows), -1)


def embed(rows, source: str = "q4") -> np.ndarray:
    """e vectors [..., 2048] (head-major concatenation)."""
    r = table_rows(rows, source)
    return r.reshape(*r.shape[:-2], -1)


def rms_norm(x, axis=-1):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=axis, keepdims=True) + EPS)


def static_projections(e: np.ndarray, source: str = "q4") -> dict:
    """Context-independent parts of the Engram for embeddings e [..., 2048]."""
    w = weights(source)
    e64 = e.astype(np.float64)
    value = e64 @ w["value"].T.astype(np.float64)                       # [..., 2048]
    key = (e64 @ w["key"].T.astype(np.float64)).reshape(*e.shape[:-1], HC, N_EMBD)
    key_n = rms_norm(key) * w["norm_key"]
    conv_in = rms_norm(value)[..., None, :] * w["norm_conv"]            # [..., 4, 2048] (gate cancels)
    return {"value": value, "key_normed": key_n, "conv_input": conv_in}


def conv_output(conv_in_seq: np.ndarray, source: str = "q4") -> np.ndarray:
    """SiLU(dilated depthwise conv) for the LAST position of a [T>=10, 4, 2048] conv-input sequence.

    out[c,t] = sum_k w[c,k] * x[c, t - (K-1-k)*d],  d = 3, K = 4  (qwen4exp.cpp:1486-1513)."""
    p = params()
    w = weights(source)["conv"].reshape(HC, N_EMBD, p["conv_kernel"])
    K, d = p["conv_kernel"], p["dilation"]
    T = conv_in_seq.shape[0]
    acc = np.zeros((HC, N_EMBD))
    for k in range(K):
        j = T - 1 - (K - 1 - k) * d
        if j >= 0:
            acc += w[..., k] * conv_in_seq[j]
    return acc / (1 + np.exp(-acc))
