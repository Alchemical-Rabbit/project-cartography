"""Frozen rosters (PROTOCOL.md §4) and cached unit encodings with matched baselines."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import features as F  # noqa: E402
import gguf_adapter as A  # noqa: E402
import lape_rules as LR  # noqa: E402

ROSTER_LAYERS = LR.ROSTER_LAYERS
ROSTER_EXPERTS = sorted(np.random.default_rng(20261211).choice(256, 16, replace=False).tolist())
assert ROSTER_EXPERTS == [13, 23, 28, 31, 67, 68, 73, 127, 210, 216, 228, 232, 233, 238, 252, 255]
ROLES = ("gate", "up", "down")
PROTOCOL_SHA = W.sha256_file(W.WSA / "PROTOCOL.md")


def lape(th, strings: dict) -> dict:
    return {r: (th.zero_lape() if s is None else th.lape_vector(s)) for r, s in strings.items()}


def expert_lape_strings(condition: str, L: int) -> dict:
    return LR.expert_strings_for(condition, L)


def encode_tensors(th, tensors: list[tuple[str, np.ndarray]], strings: dict, tag: str | None,
                   keep_tokens: bool = False, baselines: bool = True) -> dict:
    """Encode an ordered state dict; return per-tensor pooled Theta embeddings plus matched baselines.
    Cached by tag under external/cache/<size>/ (derived data, regenerable)."""
    path = W.CACHE / th.tag / f"{tag}.npz" if tag else None
    if path is not None and path.exists():
        z = np.load(path, allow_pickle=False)
        out = {k: z[k] for k in z.files}
        if not keep_tokens or bool(out.get("tok", False)):
            return out
    lp = {name: (th.zero_lape() if strings[name] is None else th.lape_vector(strings[name])) for name, _ in tensors}
    enc = th.encode(tensors, lp)
    out = {"names": np.array([n for n, _ in tensors]), "seconds": np.array(enc.seconds),
           "n_windows": np.array(enc.latents.shape[0])}
    for i, (name, arr) in enumerate(tensors):
        out[f"theta:{name}"] = enc.pooled(i).astype(np.float64)
        out[f"thetastd:{name}"] = enc.token_latents(i).std(0).astype(np.float64)
        if baselines:
            out[f"conv:{name}"] = F.conventional(arr)
            out[f"rp:{name}"] = F.random_projection(arr)
            out[f"raw:{name}"] = F.raw_token_mean(arr)
        if keep_tokens:
            out[f"tok:{name}"] = enc.token_latents(i).astype(np.float16)
            out[f"pos:{name}"] = enc.token_pos(i).astype(np.int32)
    out["tok"] = np.array(keep_tokens)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **out)
    return out


def expert_unit(th, L: int, e: int | str, precision: str = "bf16", condition: str = "generic",
                keep_tokens: bool = False) -> dict:
    sl = A.shared_expert(L, precision) if e == "shared" else A.expert(L, e, precision)
    tensors = [(s.role, arr) for s, arr in sl]
    tag = f"expert/L{L}_E{e}_{precision}_{condition}"
    out = encode_tensors(th, tensors, expert_lape_strings(condition, L), tag, keep_tokens)
    out["slices"] = [s.record() for s, _ in sl]
    return out


def joint(u: dict, kind: str = "theta") -> np.ndarray:
    return np.concatenate([u[f"{kind}:{r}"] for r in ROLES])


def pairwise_median(vecs: list[np.ndarray]) -> float:
    V = np.asarray(vecs, np.float64)
    d = np.linalg.norm(V[:, None] - V[None], axis=-1)
    return float(np.median(d[np.triu_indices(len(V), 1)]))
