"""Subject access, Theta encoding conditions, cached per-layer features and per-head assembly (Cartography IV).

Subjects
  qwen4      Qwen4-35B-A3B, Cartography III read-only GGUF adapter (BF16 GGUF / stock q4 / plain requants).
             GGUF value head j reads key head j % 16; HF value head h = 2 (j % 16) + j // 16.
  qwen3next  Qwen3-Next-80B-A3B-Instruct @ 9c7f2fbe, pinned range reads (q3n_source.py).
             value head h reads key head h // 2.
Both are reported in a common head convention: key head g and position-in-group i (0/1), with
HF value head h = 2 g + i. The two value heads sharing q/k are {(g, 0), (g, 1)}.

Theta encoding conditions (Theta-200M, CPU fp32, posterior mean, batch 1, frozen GDN LAPE string for all roles):
  P  paired (Cartography III geometry): windows [q_g, k_g] and [v_h, z_h]
  I  independent: each role tensor alone in its own window (1024 real tokens + 1024 native padding tokens)
  Z  zero neighbour: [t, 0] where 0 is an all-zero 128x2048 tensor with the same LAPE string, i.e. identical
     positions/metadata to the native neighbour but no content (controls padding geometry)
  S  swapped neighbour: [v_h, z_{s(h)}], s(h) = (h + 1) mod 32 within the layer; [q_g, k_{t(g)}], t(g) = (g + 1) mod 16
  R  channel-permuted paired: P geometry after an independent random function-preserving permutation of each
     head's value channels (rows of v_h and z_h jointly) and each key head's key channels (rows of q_g, k_g jointly)
"""
from __future__ import annotations

import numpy as np

import tc_common as T
from tc_common import W

SUBJECTS = ("qwen4", "qwen3next")
NK, NV = 16, 32
ROLES = ("q", "k", "v", "z")
RP_SEEDS = (101, 102, 103, 104, 105)
_RPS = {s: np.random.default_rng(s).standard_normal((128, 256)) / np.sqrt(256) for s in RP_SEEDS}


# ---------------------------------------------------------------- subject structure
def gdn_layers(subject: str) -> list[int]:
    if subject == "qwen4":
        import stage_d_gdn as D
        return list(D.GDN_LAYERS)
    import q3n_source as Q
    return list(Q.GDN_LAYERS)


def n_blocks(subject: str) -> int:
    return 40 if subject == "qwen4" else 48


def native_heads(subject: str) -> list[tuple[int, int, int]]:
    """(native value-head index, key head g, position-in-group i) for the 32 value heads of a layer."""
    if subject == "qwen4":
        return [(j, j % NK, j // NK) for j in range(NV)]
    return [(h, h // 2, h % 2) for h in range(NV)]


def tensors(subject: str, L: int, precision: str = "bf16", perm_k=None, perm_v=None) -> list:
    """Strict GDN tensors [(q0,k0)..(q15,k15),(v0,z0)..(v31,z31)] in native value-head index order."""
    if subject == "qwen4":
        import stage_d_gdn as D
        out = [(n, a) for n, a in D.layer_tensors(L, precision) if n not in ("beta", "alpha")]
    else:
        import q3n_source as Q
        out = Q.layer_tensors(L, precision)
    if perm_k is None and perm_v is None:
        return out
    res = []
    for n, a in out:
        r, idx = n[0], int(n[1:])
        if r in "qk" and perm_k is not None:
            a = a[perm_k[idx]]
        elif r in "vz" and perm_v is not None:
            a = a[perm_v[idx]]
        res.append((n, a))
    return res


def channel_perms(subject: str, L: int):
    """Condition R: per-head independent permutations (seeded by subject, layer and head)."""
    base = 7_000_000 + (0 if subject == "qwen4" else 1_000_000) + 1000 * L
    pk = {g: np.random.default_rng(base + g).permutation(128) for g in range(NK)}
    pv = {h: np.random.default_rng(base + 100 + h).permutation(128) for h in range(NV)}
    return pk, pv


# ---------------------------------------------------------------- Theta encoding
_TH = None


def theta():
    global _TH
    if _TH is None:
        import theta_runtime as TR
        _TH = TR.Theta("200M")
    return _TH


def _lape():
    import lape_rules as LR
    return theta().lape_vector(LR.gdn_strings()["v"])


def _encode_pairs(pairs: list, lp) -> tuple[dict, float, int]:
    """pairs: list of ((name_a, arr_a), (name_b, arr_b)); one window per pair. Returns pooled latents keyed name."""
    th = theta()
    flat = [t for p in pairs for t in p]
    keys = [n for n, _ in flat]
    assert len(set(keys)) == len(keys)
    enc = th.encode(flat, {n: lp for n in keys})
    for w in range(enc.latents.shape[0]):
        ti = sorted(set(enc.pos[w][enc.valid[w], 0].tolist()))
        assert ti == [2 * w, 2 * w + 1], (w, ti)
    return {n: enc.pooled(i).astype(np.float64) for i, n in enumerate(keys)}, enc.seconds, int(enc.latents.shape[0])


def encode(subject: str, L: int, cond: str, precision: str = "bf16") -> dict:
    """Pooled 128-d latents for every strict role tensor of layer L under one condition (cached)."""
    if subject == "qwen4" and cond == "P":
        z = np.load(T.WSA_CACHE / "200M" / "gdn" / f"L{L}_{precision}.npz", allow_pickle=False)
        out = {k.split(":", 1)[1]: z[k] for k in z.files if k.startswith("theta:") and k[6] in "qkvz"}
        return {**out, "_seconds": z["seconds"], "_windows": np.array(48)}
    path = T.CACHE / "theta200M" / subject / cond / f"L{L}_{precision}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    lp = _lape()
    perm_k = perm_v = None
    if cond == "R":
        perm_k, perm_v = channel_perms(subject, L)
    ts = dict(tensors(subject, L, precision, perm_k, perm_v))
    out, sec, nw = {}, 0.0, 0
    if cond in ("P", "R"):
        pairs = [((f"q{g}", ts[f"q{g}"]), (f"k{g}", ts[f"k{g}"])) for g in range(NK)]
        pairs += [((f"v{h}", ts[f"v{h}"]), (f"z{h}", ts[f"z{h}"])) for h in range(NV)]
        out, sec, nw = _encode_pairs(pairs, lp)
    elif cond == "Z":
        zero = np.zeros((128, 2048), np.float32)
        pairs = [((n, a), (f"_zero_{n}", zero)) for n, a in ts.items()]
        res, sec, nw = _encode_pairs(pairs, lp)
        out = {n: res[n] for n in ts}
    elif cond == "S":
        pairs = [((f"q{g}", ts[f"q{g}"]), (f"k{(g + 1) % NK}", ts[f"k{(g + 1) % NK}"])) for g in range(NK)]
        pairs += [((f"v{h}", ts[f"v{h}"]), (f"z{(h + 1) % NV}", ts[f"z{(h + 1) % NV}"])) for h in range(NV)]
        out, sec, nw = _encode_pairs(pairs, lp)       # out[f"v{h}"] = v_h | z_{h+1};  out[f"z{m}"] = z_m | v_{m-1}
    elif cond == "I":
        th = theta()
        for n, a in ts.items():
            enc = th.encode([(n, a)], {n: lp})
            assert enc.latents.shape[0] == 1 and int(enc.valid[0].sum()) == 1024
            out[n] = enc.pooled(0).astype(np.float64)
            sec += enc.seconds
            nw += 1
    else:
        raise ValueError(cond)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out, _seconds=np.array(sec), _windows=np.array(nw))
    return {**out, "_seconds": np.array(sec), "_windows": np.array(nw)}


# ---------------------------------------------------------------- static (non-Theta) features
def static(subject: str, L: int, precision: str = "bf16") -> dict:
    """conv (Cartography III), rp (seed 7, Cartography III), rp seeds 101-105, Stage C geometry, exact-zero diagnostic."""
    path = T.CACHE / "static" / subject / f"L{L}_{precision}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    import features as F
    import geometry as G
    ts = tensors(subject, L, precision)
    out = {}
    for n, a in ts:
        out[f"conv:{n}"] = F.conventional(a)
        out[f"rp:{n}"] = F.random_projection(a)
        tok = F.tokens_of(a)
        for s in RP_SEEDS:
            out[f"rp{s}:{n}"] = (tok @ _RPS[s].T).mean(0)
    geo = G.layer_geometry(ts)
    for n in geo["mat"]:
        out[f"geo:{n}"] = geo["mat"][n]
        out[f"exact_zero:{n}"] = np.array(geo["exact_zero"][n])
    for j, g, _ in native_heads(subject):
        out[f"cross:v{j}"] = G.head_cross(geo, j, g)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


# ---------------------------------------------------------------- targets and per-head assembly
def targets(subject: str):
    """log10 static half-life h0 at alpha = 0 per (layer, native value head), from the subject's own parameters."""
    rows = []
    if subject == "qwen4":
        import stage_d_gdn as D
        y, layer, head, _ = D.targets()
        return np.asarray(y), np.asarray(layer), np.asarray(head)
    import q3n_source as Q
    for L in Q.GDN_LAYERS:
        h0 = Q.static_layer(L)["h0"]
        rows += [(np.log10(h0[h]), L, h) for h in range(NV)]
    a = np.array(rows)
    return a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int)


def heads_meta(subject: str):
    y, layer, head = targets(subject)
    nat = {j: (g, i) for j, g, i in native_heads(subject)}
    g = np.array([nat[j][0] for j in head])
    i = np.array([nat[j][1] for j in head])
    return {"y": y, "layer": layer, "head": head, "g": g, "i": i, "hf": 2 * g + i,
            "depth": layer.astype(np.float64), "rel_depth": layer / n_blocks(subject), "outer": layer % 5}


def assemble(subject: str, precision: str = "bf16", theta_conds=("P",), roles=ROLES, layers=None) -> dict:
    """Per-head feature matrices in targets() row order (restricted to `layers` if given)."""
    meta = heads_meta(subject)
    keep = np.ones(meta["y"].size, bool) if layers is None else np.isin(meta["layer"], layers)
    meta = {k: v[keep] for k, v in meta.items()}
    import geometry as G
    cross_idx = [G.CROSS_NAMES.index(c) for c in G.CROSS_NAMES]
    vside = [G.CROSS_NAMES.index(c) for c in G.VALUE_SIDE_CROSS]
    cache_s, cache_t = {}, {}
    X = {k: [] for k in ["conv", "conv_nonzf", "geo", "rp", *[f"rp{s}" for s in RP_SEEDS], "exact_zero",
                         "conv_vside", "geo_vside", *[f"theta_{c}" for c in theta_conds],
                         *[f"theta_{c}_vside" for c in theta_conds]]}
    for L, j, g in zip(meta["layer"], meta["head"], meta["g"]):
        if L not in cache_s:
            cache_s[L] = static(subject, int(L), precision)
            for c in theta_conds:
                cache_t[(L, c)] = encode(subject, int(L), c, precision)
        s = cache_s[L]
        names = {"q": f"q{g}", "k": f"k{g}", "v": f"v{j}", "z": f"z{j}"}
        sel = [names[r] for r in roles]
        X["conv"].append(np.concatenate([s[f"conv:{n}"] for n in sel]))
        X["conv_nonzf"].append(np.concatenate([s[f"conv:{n}"][:-1] for n in sel]))
        X["geo"].append(np.concatenate([s[f"geo:{n}"] for n in sel] + [s[f"cross:v{j}"][cross_idx]]))
        X["rp"].append(np.concatenate([s[f"rp:{n}"] for n in sel]))
        for sd in RP_SEEDS:
            X[f"rp{sd}"].append(np.concatenate([s[f"rp{sd}:{n}"] for n in sel]))
        X["exact_zero"].append(np.array([float(s[f"exact_zero:{n}"]) for n in sel]))
        vz = [names["v"], names["z"]]
        X["conv_vside"].append(np.concatenate([s[f"conv:{n}"][:-1] for n in vz]))
        X["geo_vside"].append(np.concatenate([s[f"geo:{n}"] for n in vz] + [s[f"cross:v{j}"][vside]]))
        for c in theta_conds:
            t = cache_t[(L, c)]
            X[f"theta_{c}"].append(np.concatenate([t[n] for n in sel]))
            X[f"theta_{c}_vside"].append(np.concatenate([t[n] for n in vz]))
    return {"meta": meta, **{k: np.asarray(v) for k, v in X.items()}}


def role_theta(subject: str, cond: str, role: str, precision: str = "bf16") -> np.ndarray:
    """128-d latent of one role per head (targets() order). For S, v/z/q/k are the target-slot latents."""
    meta = heads_meta(subject)
    out = []
    cache = {}
    for L, j, g in zip(meta["layer"], meta["head"], meta["g"]):
        if L not in cache:
            cache[L] = encode(subject, int(L), cond, precision)
        n = {"q": f"q{g}", "k": f"k{g}", "v": f"v{j}", "z": f"z{j}"}[role]
        out.append(cache[L][n])
    return np.asarray(out)
