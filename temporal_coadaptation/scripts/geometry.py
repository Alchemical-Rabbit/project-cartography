"""Stage C: prespecified augmented conventional geometry (PROTOCOL.md §C). Frozen with the protocol.

Per projection matrix W (128 output channels x 2048 input coordinates; float64), 22 features in 6 families:
  S  Gram-spectrum tail and anisotropy  (6)  log(l_k/l_1) k=16,32,64,128; log(l_1/median l); log(l_1/l_2)
  E  effective dimensionality           (3)  #components for 50/90/99 % of energy, / 128
  RR row (output-channel) structure     (3)  rms off-diagonal row correlation; top eigen-share of the row
                                             correlation matrix; rms off-diagonal row cosine (uncentred)
  RC column (input-coordinate) structure(2)  rms off-diagonal column correlation; top eigen-share of it
  CA coordinate-aligned summaries       (6)  Gini of column energies; energy share of top 1 % / 10 % columns;
                                             Gini of top-16 right-singular leverage; log max leverage x 2048/16;
                                             Gini of row energies
  N  precision-robust central mass      (2)  log mean exp(-w^2 / 2 (b sd)^2), b = 0.5, 1.0 (Gaussian-kernel
                                             density at zero; bandwidth >> Q8_0 step, robust to rounding)
Per head, 15 cross-projection features (v, z own; q, k of the shared key head):
  X1 principal-subspace overlap (top-16 right singular vectors; mean cos^2 of principal angles) for
     (v,z) (q,k) (v,k) (z,k) (v,q) (z,q);  X2 top-4 overlap (v,z)
  X3 Frobenius cross-alignment ||A B^T||_F / (||A||_F ||B||_F) for (v,z) (q,k) (k,v) (k,z)
  X4 per-channel cosine cos(v_i, z_i) and cos(q_i, k_i): mean and sd over the 128 channels
All features are invariant to function-preserving joint permutations of the value channels (v, z rows)
and of the key channels (q, k rows). Exact-zero statistics are NOT features: `exact_zero_frac` is computed
separately as a labelled numerical diagnostic only.
"""
from __future__ import annotations

import numpy as np

MAT_NAMES = (["spec_log_l16", "spec_log_l32", "spec_log_l64", "spec_log_l128", "spec_aniso_log_l1_over_median",
              "spec_gap_log_l1_over_l2", "effdim_k50", "effdim_k90", "effdim_k99",
              "rowcorr_rms_offdiag", "rowcorr_top_share", "rowcos_rms_offdiag",
              "colcorr_rms_offdiag", "colcorr_top_share",
              "colenergy_gini", "colenergy_top1pct_share", "colenergy_top10pct_share", "leverage16_gini",
              "leverage16_max_log", "rowenergy_gini", "central_mass_bw0.5_log", "central_mass_bw1.0_log"])
CROSS_NAMES = (["ovl16_vz", "ovl16_qk", "ovl16_vk", "ovl16_zk", "ovl16_vq", "ovl16_zq", "ovl4_vz",
                "align_vz", "align_qk", "align_kv", "align_kz",
                "chancos_vz_mean", "chancos_vz_sd", "chancos_qk_mean", "chancos_qk_sd"])
VALUE_SIDE_CROSS = ("ovl16_vz", "ovl4_vz", "align_vz", "chancos_vz_mean", "chancos_vz_sd")


def _gini(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, np.float64))
    n = x.size
    return float((2 * np.arange(1, n + 1) - n - 1) @ x / (n * x.sum() + 1e-300))


def _rms_offdiag(C: np.ndarray, n: int) -> float:
    """rms off-diagonal of an n x n correlation/cosine matrix given ||C||_F^2 via C (k x k Gram of the same)."""
    f2 = float((C ** 2).sum())
    return float(np.sqrt(max(f2 - n, 0.0) / (n * (n - 1))))


def matrix_features(Wt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """22 features of one (128 x 2048) matrix, and its top-16 right singular vectors (16 x 2048)."""
    A = np.asarray(Wt, np.float64)
    m, n = A.shape
    _, s, vt = np.linalg.svd(A, full_matrices=False)
    lam = s ** 2
    p = lam / lam.sum()
    cum = np.cumsum(p)
    f = [np.log(lam[k - 1] / lam[0] + 1e-300) for k in (16, 32, 64, 128)]
    f += [np.log(lam[0] / np.median(lam)), np.log(lam[0] / lam[1])]
    f += [float(np.searchsorted(cum, t) + 1) / m for t in (0.5, 0.9, 0.99)]
    # rows (output channels): correlation across input coordinates
    Rc = A - A.mean(1, keepdims=True)
    Rn = Rc / (np.linalg.norm(Rc, axis=1, keepdims=True) + 1e-300)
    Cr = Rn @ Rn.T
    f += [_rms_offdiag(Cr, m), float(np.linalg.eigvalsh(Cr)[-1] / m)]
    Un = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-300)
    f += [_rms_offdiag(Un @ Un.T, m)]
    # columns (input coordinates): correlation across output channels, via the m x m Gram (||C_c||_F = ||B B^T||_F)
    Cc_ = A - A.mean(0, keepdims=True)
    Bn = Cc_ / (np.linalg.norm(Cc_, axis=0, keepdims=True) + 1e-300)
    G = Bn @ Bn.T
    f += [_rms_offdiag(G, n), float(np.linalg.eigvalsh(G)[-1] / n)]
    ce = (A ** 2).sum(0)
    srt = np.sort(ce)[::-1]
    lev = (vt[:16] ** 2).sum(0)
    f += [_gini(ce), float(srt[: max(1, n // 100)].sum() / ce.sum()), float(srt[: n // 10].sum() / ce.sum()),
          _gini(lev), float(np.log(lev.max() * n / 16)), _gini((A ** 2).sum(1))]
    sd = A.std() + 1e-300
    f += [float(np.log(np.mean(np.exp(-0.5 * (A / (b * sd)) ** 2)))) for b in (0.5, 1.0)]
    return np.asarray(f, np.float64), vt[:16]


def overlap(Va: np.ndarray, Vb: np.ndarray, k: int = 16) -> float:
    s = np.linalg.svd(Va[:k] @ Vb[:k].T, compute_uv=False)
    return float(np.mean(np.clip(s, 0, 1) ** 2))


def align(A: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(A @ B.T) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-300))


def chancos(A: np.ndarray, B: np.ndarray) -> tuple[float, float]:
    c = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-300)
    return float(c.mean()), float(c.std())


def cross_features(q, k, v, z, Vq, Vk, Vv, Vz) -> np.ndarray:
    q, k, v, z = (np.asarray(a, np.float64) for a in (q, k, v, z))
    f = [overlap(Vv, Vz), overlap(Vq, Vk), overlap(Vv, Vk), overlap(Vz, Vk), overlap(Vv, Vq), overlap(Vz, Vq),
         overlap(Vv, Vz, 4), align(v, z), align(q, k), align(k, v), align(k, z)]
    f += list(chancos(v, z)) + list(chancos(q, k))
    return np.asarray(f, np.float64)


def exact_zero_frac(Wt: np.ndarray) -> float:
    """Numerical diagnostic only (never a predictor)."""
    return float(np.mean(np.asarray(Wt) == 0))


def layer_geometry(tensors: list) -> dict:
    """tensors: Cartography III strict order [(q0,k0)...(q15,k15),(v0,z0)...(v31,z31)] as (name, array).
    Returns per-matrix features, cross features per value head (key head = native map supplied by caller) and
    exact-zero diagnostics."""
    mats = {n: a for n, a in tensors}
    feats, vts, ez = {}, {}, {}
    for n, a in mats.items():
        feats[n], vts[n] = matrix_features(a)
        ez[n] = exact_zero_frac(a)
    return {"mat": feats, "vt": vts, "exact_zero": ez, "arrays": mats}


def head_cross(geo: dict, j: int, g: int) -> np.ndarray:
    a, vt = geo["arrays"], geo["vt"]
    return cross_features(a[f"q{g}"], a[f"k{g}"], a[f"v{j}"], a[f"z{j}"], vt[f"q{g}"], vt[f"k{g}"], vt[f"v{j}"], vt[f"z{j}"])
