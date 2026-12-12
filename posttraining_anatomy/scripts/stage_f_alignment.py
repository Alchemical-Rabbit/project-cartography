"""Stage F (PROTOCOL.md §F): Swift vs ThinkingCap released-delta alignment on identical coordinates, with registered nulls.

Writes results/alignment.json. Only tensors fully known and changed in both derivatives above the support threshold.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import anatomy as A  # noqa: E402
import acquire as Q  # noqa: E402
import metrics as M  # noqa: E402

np = P.np
SPEAR = None
SUPPORT_FRAC, SUPPORT_MIN = 0.01, 1000
N_ROWPERM, N_COLPERM, N_SHUF, N_GAUSS, N_SPEC = 1000, 1000, 50, 20, 10
SPEC_CAP = 256


def seed_of(name: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "little") % 100000


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float((a.ravel() @ b.ravel()) / (na * nb)) if na and nb else None


def overlap(U1, U2, k):
    s = np.linalg.svd(U1[:, :k].T @ U2[:, :k], compute_uv=False)
    return float((s ** 2).sum() / k), np.degrees(np.arccos(np.clip(s[:8], -1, 1))).tolist()


def null_family(obs, draws):
    d = np.asarray(draws, np.float64)
    return {"n": int(d.size), "mean": float(d.mean()), "sd": float(d.std(ddof=1)), "max_abs": float(np.abs(d).max()),
            "z_obs": float((obs - d.mean()) / d.std(ddof=1)) if d.std(ddof=1) > 0 else None,
            "exceeds": bool(abs(obs) > np.abs(d).max() and abs(obs - d.mean()) > 4 * d.std(ddof=1))}


def nulls(dS, dT, sT, seed):
    """cos(dS, null(dT)) draws for each registered family."""
    rng = np.random.default_rng(seed)
    nS, nT = np.linalg.norm(dS), np.linalg.norm(dT)
    m, n = dS.shape
    out = {}
    if m <= 16384:
        G = dS @ dT.T
        out["row_permutation"] = [float(G[np.arange(m), rng.permutation(m)].sum() / (nS * nT)) for _ in range(N_ROWPERM)]
    else:
        out["row_permutation"] = [cos(dS, dT[rng.permutation(m)]) for _ in range(20)]
    if n <= 16384:
        H = dS.T @ dT
        out["col_permutation"] = [float(H[np.arange(n), rng.permutation(n)].sum() / (nS * nT)) for _ in range(N_COLPERM)]
    else:
        out["col_permutation"] = [cos(dS, dT[:, rng.permutation(n)]) for _ in range(20)]
    a, b = dS.ravel().astype(np.float32), dT.ravel().astype(np.float32)
    a64 = a.astype(np.float64)
    out["coordinate_shuffle"] = [float(np.dot(a, b[rng.permutation(b.size)]) / (nS * nT)) for _ in range(N_SHUF)]
    out["matched_norm_gaussian"] = [float(a64 @ rng.standard_normal(b.size) / (nS * np.sqrt(b.size))) for _ in range(N_GAUSS)]
    # spectrum-matched: U diag(sigma_T) V^T with Haar U, V, truncated to the top min(r99, SPEC_CAP) singular values
    e = np.cumsum(sT ** 2) / (sT ** 2).sum()
    r = int(min(SPEC_CAP, np.searchsorted(e, 0.99) + 1, m, n))
    sp = []
    for i in range(N_SPEC):
        g = np.random.default_rng(7000 + i + seed)
        U, _ = np.linalg.qr(g.standard_normal((m, r)))
        V, _ = np.linalg.qr(g.standard_normal((n, r)))
        sp.append(float(np.einsum("ir,ir->r", U, dS @ V) @ sT[:r] / (nS * np.sqrt((sT[:r] ** 2).sum()))))
    out["spectrum_matched"] = sp
    out["_spectrum_rank_used"] = r
    out["_spectrum_energy_captured"] = float(e[r - 1])
    out["_analytic_shuffle_sd"] = float(1 / np.sqrt(a.size - 1))
    return out


def analyse(name, w0u, sU, tU):
    W0, dS, dT = M.f64(w0u), M.f64(sU) - M.f64(w0u), M.f64(tU) - M.f64(w0u)
    if W0.ndim == 3:
        W0, dS, dT = (x.reshape(x.shape[0], -1) for x in (W0, dS, dT))
    W0, dS, dT = (x.reshape(x.shape[0], -1) if x.ndim > 1 else x[None, :] for x in (W0, dS, dT))
    r = {"cos": cos(dS, dT)}
    chS, chT = dS != 0, dT != 0
    both = chS & chT
    r["n_changed_both"] = int(both.sum())
    r["jaccard_changed"] = float(both.sum() / (chS | chT).sum())
    r["sign_agreement_both_changed"] = float((np.sign(dS[both]) == np.sign(dT[both])).mean()) if both.any() else None
    rs, rt = np.linalg.norm(dS, axis=1), np.linalg.norm(dT, axis=1)
    ok = (rs > 0) & (rt > 0)
    rc = (dS[ok] * dT[ok]).sum(1) / (rs[ok] * rt[ok])
    cs, ct = np.linalg.norm(dS, axis=0), np.linalg.norm(dT, axis=0)
    okc = (cs > 0) & (ct > 0)
    cc = (dS[:, okc] * dT[:, okc]).sum(0) / (cs[okc] * ct[okc])
    r["row_cos"] = {**M.q(rc, (0.1, 0.5, 0.9)), "mean": float(rc.mean()) if rc.size else None}
    r["col_cos"] = {**M.q(cc, (0.1, 0.5, 0.9)), "mean": float(cc.mean()) if cc.size else None}
    from scipy.stats import spearmanr
    r["row_norm_spearman"] = float(spearmanr(rs, rt)[0]) if rs.size > 2 else None
    r["col_norm_spearman"] = float(spearmanr(cs, ct)[0]) if cs.size > 2 else None
    # W0-relative decomposition
    n0 = (W0 * W0).sum()
    aS, aT = (dS * W0).sum() / n0, (dT * W0).sum() / n0
    RS, RT = dS - aS * W0, dT - aT * W0
    inner = (dS * dT).sum()
    r["w0_parallel"] = {"a_swift": float(aS), "a_tc": float(aT), "parallel_part_of_inner_product": float(aS * aT * n0 / inner) if inner else None,
                        "residual_cos": cos(RS, RT), "cos_dS_w0": cos(dS, W0), "cos_dT_w0": cos(dT, W0)}
    spectral = dS.shape[0] > 1 and min(dS.shape) > 16
    if spectral:
        US, sS, VtS = M.svd_cached("swift", name, dS)
        UT, sT, VtT = M.svd_cached("tc", name, dT)
        U0, s0, Vt0 = M.svd_cached("stock", name, W0)
        for k in (8, 16, 32):
            if k <= min(US.shape[1], UT.shape[1]):
                r[f"left_overlap_k{k}"], ang = overlap(US, UT, k)
                r[f"right_overlap_k{k}"], angr = overlap(VtS.T, VtT.T, k)
                if k == 16:
                    r["left_principal_angles_deg_k16"], r["right_principal_angles_deg_k16"] = ang, angr
        k = 16
        r["chance_overlap_k16"] = {"left": k / dS.shape[0], "right": k / dS.shape[1]}
        r["overlap_with_w0_top16"] = {"swift_left": overlap(US, U0, k)[0], "swift_right": overlap(VtS.T, Vt0.T, k)[0],
                                      "tc_left": overlap(UT, U0, k)[0], "tc_right": overlap(VtT.T, Vt0.T, k)[0]}
        PL, PR = U0[:, :k], Vt0[:k].T

        def proj_out(D):
            D = D - PL @ (PL.T @ D)
            return D - (D @ PR) @ PR.T
        r["residual_cos_outside_w0_top16"] = cos(proj_out(dS), proj_out(dT))
        cS, cT = np.cumsum(sS ** 2) / (sS ** 2).sum(), np.cumsum(sT ** 2) / (sT ** 2).sum()
        L = min(cS.size, cT.size)
        r["spectral_similarity"] = {"max_gap_cumulative_energy": float(np.abs(cS[:L] - cT[:L]).max()),
                                    "stable_rank_swift": float((sS ** 2).sum() / sS[0] ** 2), "stable_rank_tc": float((sT ** 2).sum() / sT[0] ** 2),
                                    "r90_swift": int(np.searchsorted(cS, 0.9) + 1), "r90_tc": int(np.searchsorted(cT, 0.9) + 1)}
        nl = nulls(dS, dT, sT, seed=seed_of(name))
        nlr = nulls(RS, RT, np.linalg.svd(RT, compute_uv=False) if min(RT.shape) <= 4096 else sT, seed=seed_of(name) + 1)
        fam = [k for k in nl if not k.startswith("_")]
        r["nulls"] = {k: null_family(r["cos"], nl[k]) for k in fam}
        r["nulls"].update({k: nl[k] for k in nl if k.startswith("_")})
        r["nulls_residual"] = {k: null_family(r["w0_parallel"]["residual_cos"], nlr[k]) for k in fam}
        r["aligned_beyond_nulls"] = bool(all(v["exceeds"] for v in r["nulls"].values() if isinstance(v, dict)) and
                                         np.sign(r["w0_parallel"]["residual_cos"]) == np.sign(r["cos"]) and
                                         all(v["exceeds"] for v in r["nulls_residual"].values()))
    return r


def _worker(args):
    """One qualified tensor per process (seeds depend only on the tensor name, so results are order-independent)."""
    name, comp, layer = args
    from threadpoolctl import threadpool_limits
    with threadpool_limits(4):
        return name, comp, layer, analyse(name, P.stock_raw(name), Q.deriv_u16("swift", name), Q.deriv_u16("tc", name))


def main():
    t0 = time.time()
    scope = {d: {r["name"]: r for r in P.read_json(f"scope_{d}.json")["tensors"]} for d in P.DERIVS}
    out, excluded, todo = {}, {}, []
    for name in sorted(scope["swift"]):
        rs, rt = scope["swift"][name], scope["tc"][name]
        if P.tensor_loc("stock_local", name)["dtype"] != "BF16":
            continue
        ok = []
        for d, r in (("swift", rs), ("tc", rt)):
            if r.get("equals_stock_849378c8"):
                ok.append(f"{d}:stock_revision_difference")
                continue
            if r["class"] != "full_different":
                ok.append(f"{d}:{r['class']}")
                continue
            if r["differ"] < SUPPORT_MIN or r["differ"] / (r["bytes"] // 2) < SUPPORT_FRAC:
                ok.append(f"{d}:below_support({r['differ']})")
        if ok:
            if any(r["class"] in ("full_different", "sampled_different") for r in (rs, rt)):
                excluded[name] = ok
            continue
        todo.append((name, rs["component"], rs["layer"]))
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(4) as ex:
        for name, comp, layer, r in ex.map(_worker, todo):
            out[name] = {"component": comp, "layer": layer, **r}
            print(name, round(out[name]["cos"], 4), f"{time.time() - t0:.0f}s", flush=True)
    # layer-wise co-variation of relative displacement per component
    from scipy.stats import spearmanr
    at = {d: P.read_json(f"delta_atlas_{d}.json")["tensors"] for d in P.DERIVS}
    layerwise = {}
    for comp in sorted({v["component"] for v in out.values()}):
        names = [n for n, v in out.items() if v["component"] == comp and v["layer"] is not None]
        if len(names) >= 4:
            a = [at["swift"][n]["rel_fro"] for n in names]
            b = [at["tc"][n]["rel_fro"] for n in names]
            layerwise[comp] = {"n_layers": len(names), "spearman_rel_fro": float(spearmanr(a, b)[0])}
    # GDN per-head co-variation (within layer) and per-head cosine
    heads = P.read_json("gdn_head_deltas.json")
    headwise = {}
    if "swift" in heads and "tc" in heads:
        hs, ht = heads["swift"], heads["tc"]
        for role in ("q", "k", "v", "z", "out"):
            xs = np.array([h[f"rel_{role}"] for h in hs], np.float64)
            xt = np.array([h[f"rel_{role}"] for h in ht], np.float64)
            Ls = np.array([h["layer"] for h in hs])
            within = [spearmanr(xs[Ls == L], xt[Ls == L])[0] for L in np.unique(Ls) if xs[Ls == L].std() > 0 and xt[Ls == L].std() > 0]
            headwise[role] = {"pooled_spearman": float(spearmanr(xs, xt)[0]), "mean_within_layer_spearman": float(np.nanmean(within)) if within else None}
    cosv = np.array([v["cos"] for v in out.values()])
    res = {"support_threshold": {"min_changed_fraction": SUPPORT_FRAC, "min_changed_elements": SUPPORT_MIN},
           "n_qualified": len(out), "excluded_one_sided_or_below_support": excluded, "tensors": out,
           "summary": {"cos_quantiles": M.q(cosv, (0.0, 0.1, 0.5, 0.9, 1.0)) if cosv.size else None,
                       "n_aligned_beyond_nulls": sum(1 for v in out.values() if v.get("aligned_beyond_nulls")),
                       "n_positive_cos": int((cosv > 0).sum()), "n_negative_cos": int((cosv < 0).sum()),
                       "by_component": {c: {"n": int(sum(1 for v in out.values() if v["component"] == c)),
                                            "median_cos": float(np.median([v["cos"] for v in out.values() if v["component"] == c])),
                                            "median_residual_cos": float(np.median([v["w0_parallel"]["residual_cos"] for v in out.values() if v["component"] == c])),
                                            "n_aligned_beyond_nulls": int(sum(1 for v in out.values() if v["component"] == c and v.get("aligned_beyond_nulls")))}
                                        for c in sorted({v["component"] for v in out.values()})}},
           "layerwise_rel_fro_covariation": layerwise, "gdn_headwise_rel_displacement_covariation": headwise,
           "note": "Released-checkpoint deltas relative to the same pinned reference; shared-reference descriptive alignment, not evidence of a shared recipe or independent convergence. Tensors are not independent replicates."}
    P.write_json("alignment.json", res, __file__)


if __name__ == "__main__":
    main()
