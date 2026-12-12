"""Exact delta metrics (PROTOCOL.md §E) on BF16 bit patterns; float64 arithmetic; SVD cache for §F/§LR."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402

np = P.np
SVD_CACHE = P.CACHE / "svd"
RANKS = (4, 8, 16, 32, 64, 128)
KEEP = 128


def f64(u16: np.ndarray) -> np.ndarray:
    return P.bf16_f32(u16).astype(np.float64)


def ordered(u16: np.ndarray) -> np.ndarray:
    """Monotone integer encoding of BF16 bit patterns (+0 and -0 both map to 0)."""
    u = u16.astype(np.int32)
    mag = u & 0x7FFF
    return np.where(u & 0x8000, -mag, mag)


def ulp(u16: np.ndarray) -> np.ndarray:
    """BF16 unit in the last place at each value (subnormal floor 2^-133)."""
    e = ((u16.astype(np.int32) >> 7) & 0xFF)
    return np.ldexp(1.0, np.maximum(e, 1) - 127 - 7)


def gini(x: np.ndarray) -> float:
    x = np.sort(np.abs(np.asarray(x, np.float64)))
    n = x.size
    if n == 0 or x.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum()))


def q(x, ps=(0.5, 0.9, 0.99)) -> dict:
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return {f"p{int(p * 100)}": None for p in ps}
    v = np.quantile(x, ps)
    return {f"p{int(round(p * 100))}": float(a) for p, a in zip(ps, v)}


def spectrum_stats(s: np.ndarray) -> dict:
    s = np.asarray(s, np.float64)
    e = s ** 2
    tot = e.sum()
    if tot == 0:
        return {"zero": True}
    cum = np.cumsum(e) / tot
    p = s / s.sum()
    p = p[p > 0]
    rk = lambda f: int(np.searchsorted(cum, f) + 1)  # noqa: E731
    return {"sigma_top16": s[:16].tolist(), "stable_rank": float(tot / e[0]), "entropy_effective_rank": float(np.exp(-(p * np.log(p)).sum())),
            "participation_ratio": float(tot ** 2 / (e ** 2).sum()), "r50": rk(0.5), "r90": rk(0.9), "r95": rk(0.95),
            "energy_at_rank": {int(r): float(cum[min(r, s.size) - 1]) for r in RANKS}, "n_singular": int(s.size)}


def svd_cached(tag: str, name: str, M: np.ndarray, keep: int = KEEP):
    """Thin SVD of a 2-D float64 matrix; caches all singular values and the leading `keep` singular vectors."""
    path = SVD_CACHE / tag / (name.replace("/", "_") + ".npz")
    if path.exists():
        z = np.load(path)
        return z["U"], z["s"], z["Vt"]
    m, n = M.shape
    if min(m, n) > 4096 or (m > 65536 or n > 65536):
        # Gram route (embed/readout: 248320 x 2048): eigendecomposition of the small side
        G = M.T @ M if m >= n else M @ M.T
        w, V = np.linalg.eigh(G)
        order = np.argsort(w)[::-1]
        w, V = np.clip(w[order], 0, None), V[:, order]
        s = np.sqrt(w)
        k = min(keep, int((s > 0).sum()))
        if m >= n:
            Vt = V[:, :k].T
            U = (M @ V[:, :k]) / s[:k]
        else:
            U = V[:, :k]
            Vt = ((M.T @ U) / s[:k]).T
    else:
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        U, Vt = U[:, :keep], Vt[:keep]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, U=U.astype(np.float64), s=s, Vt=Vt.astype(np.float64))
    return U, s, Vt


def as_matrix(name: str, arr: np.ndarray) -> np.ndarray | None:
    """2-D view used for spectral metrics (None for vectors)."""
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[1] == 1:          # conv1d [C, 1, K]
        return arr.reshape(arr.shape[0], arr.shape[2])
    return None


def delta_metrics(name: str, w0u: np.ndarray, w1u: np.ndarray, tag: str | None = None, spectral: bool = True,
                  w0_svd_tag: str | None = None) -> dict:
    """All §E metrics for one logical tensor (bit patterns in stored shape)."""
    w0, w1 = f64(w0u), f64(w1u)
    d = w1 - w0
    ch = w0u != w1u
    n = w0u.size
    nch = int(ch.sum())
    out = {"shape": list(w0u.shape), "elements": int(n), "changed": nch, "changed_fraction": nch / n}
    if nch == 0:
        return out
    zs = (w0 == 0) & (w1 == 0) & ch
    out["signed_zero_only_changes"] = int(zs.sum())
    out["sign_changes"] = int(((np.sign(w0) * np.sign(w1)) < 0).sum())
    ad = np.abs(d[ch])
    out["abs_delta"] = {**q(ad), "max": float(ad.max()), "mean": float(ad.mean())}
    nz = ch & (w0 != 0)
    out["rel_abs_delta"] = q(np.abs(d[nz]) / np.abs(w0[nz]))
    ud = (ordered(w1u) - ordered(w0u))[ch]
    aud = np.abs(ud)
    out["ulp_displacement"] = {"frac_1": float((aud == 1).mean()), "frac_le2": float((aud <= 2).mean()), "frac_le4": float((aud <= 4).mean()),
                               "frac_le16": float((aud <= 16).mean()), "median": float(np.median(aud)), "max": int(aud.max()),
                               "frac_positive": float((ud > 0).mean())}
    nd, n0, n1 = float(np.sqrt((d * d).sum())), float(np.sqrt((w0 * w0).sum())), float(np.sqrt((w1 * w1).sum()))
    dot0 = float((d * w0).sum())
    out.update({"fro_delta": nd, "fro_w0": n0, "fro_w1": n1, "rel_fro": nd / n0 if n0 else None, "rms_delta": nd / np.sqrt(n),
                "max_abs_delta": float(np.abs(d).max()),
                "angle_w0_w1_deg": float(np.degrees(np.arccos(np.clip((w0 * w1).sum() / (n0 * n1), -1, 1)))) if n0 and n1 else None,
                "cos_delta_w0": dot0 / (nd * n0) if n0 else None})
    if n0:
        a = dot0 / n0 ** 2
        out["parallel_coef"] = a
        out["parallel_energy_frac"] = (a * n0) ** 2 / nd ** 2
        out["orthogonal_energy_frac"] = 1 - out["parallel_energy_frac"]
    out["rounding_floor_rel_energy"] = float((ulp(w1u) ** 2 / 12).sum() / nd ** 2)
    M = as_matrix(name, d)
    if M is not None:
        W = as_matrix(name, w0)
        rn, cn = np.sqrt((M * M).sum(1)), np.sqrt((M * M).sum(0))
        r0, c0 = np.sqrt((W * W).sum(1)), np.sqrt((W * W).sum(0))
        out["row_norms"] = {**q(rn), "max": float(rn.max()), "gini": gini(rn), "frac_rows_changed": float((rn > 0).mean()),
                            "rel_row": q(rn[r0 > 0] / r0[r0 > 0])}
        out["col_norms"] = {**q(cn), "max": float(cn.max()), "gini": gini(cn), "frac_cols_changed": float((cn > 0).mean()),
                            "rel_col": q(cn[c0 > 0] / c0[c0 > 0])}
        out["row_energy_top1pct_share"] = float(np.sort(rn ** 2)[::-1][:max(1, rn.size // 100)].sum() / (rn ** 2).sum())
        out["col_energy_top1pct_share"] = float(np.sort(cn ** 2)[::-1][:max(1, cn.size // 100)].sum() / (cn ** 2).sum())
        if spectral and min(M.shape) > 1:
            _, s, _ = svd_cached(tag, name, M) if tag else (None, np.linalg.svd(M, compute_uv=False), None)
            out["spectrum"] = spectrum_stats(s)
            if w0_svd_tag:
                _, s0, _ = svd_cached(w0_svd_tag, name, W)
                out["w0_spectrum"] = {k: v for k, v in spectrum_stats(s0).items() if k in ("stable_rank", "r90", "sigma_top16")}
    return out
