"""Stage C: routed-expert atlas (frozen roster, PROTOCOL.md §4) and primary comparison P1; §9 baselines.

Writes results/stage_c_expert_atlas.json and results/expert_atlas_units.json (per-unit coordinates for export).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import atlas_lib as AL  # noqa: E402
import features as F  # noqa: E402
import gguf_adapter as A  # noqa: E402

EXTRA = {"protocol_sha256": AL.PROTOCOL_SHA}
N_PERM = 500


def blocks_for(units, kind):
    return np.array([AL.joint(u, kind) for u in units])


def pca2(X):
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    u, s, _ = np.linalg.svd(Z, full_matrices=False)
    return u[:, :2] * s[:2], (s[:2] ** 2 / (s ** 2).sum()).tolist()


def silhouette(X, labels):
    from sklearn.metrics import silhouette_score
    Z = (X - X.mean(0)) / (X.std(0) + 1e-12)
    k = min(16, Z.shape[1])
    _, _, vt = np.linalg.svd(Z, full_matrices=False)
    return float(silhouette_score(Z @ vt[:k].T, labels))


def pairing_accuracy(units_by_layer, role_a, role_b, kind):
    """Within a layer: is expert e's role_b embedding nearest to its own role_a embedding (16-way)?"""
    hits, n = 0, 0
    for L, us in units_by_layer.items():
        Xa = np.array([u[f"{kind}:{role_a}"] for u in us]); Xb = np.array([u[f"{kind}:{role_b}"] for u in us])
        if kind == "conv":   # put both roles on a common standardized scale (layer-wise)
            allx = np.vstack([Xa, Xb]); mu, sd = allx.mean(0), allx.std(0) + 1e-12
            Xa, Xb = (Xa - mu) / sd, (Xb - mu) / sd
        # remove the role offset so matching uses expert identity, not role
        Xa = Xa - Xa.mean(0); Xb = Xb - Xb.mean(0)
        D = np.linalg.norm(Xa[:, None] - Xb[None], axis=-1)
        hits += int((D.argmin(1) == np.arange(len(us))).sum()); n += len(us)
    return hits / n


def aligned_pairing_accuracy(layers):
    """Alignment-aware baseline: gate/up rows share the intermediate index; |cos| of matched rows."""
    hits, n = 0, 0
    for L in layers:
        G, U = {}, {}
        for e in AL.ROSTER_EXPERTS:
            sl = {s.role: a.astype(np.float64) for s, a in A.expert(L, e)}
            G[e] = sl["gate"] / np.linalg.norm(sl["gate"], axis=1, keepdims=True)
            U[e] = sl["up"] / np.linalg.norm(sl["up"], axis=1, keepdims=True)
        S = np.array([[np.abs((G[a] * U[b]).sum(1)).mean() for b in AL.ROSTER_EXPERTS] for a in AL.ROSTER_EXPERTS])
        hits += int((S.argmax(1) == np.arange(16)).sum()); n += 16
    return hits / n


def main():
    th = TR.Theta("200M")
    units, meta = [], []
    for L in AL.ROSTER_LAYERS:
        for e in AL.ROSTER_EXPERTS:
            units.append(AL.expert_unit(th, L, e)); meta.append({"layer": L, "expert": e})
    shared = {L: AL.expert_unit(th, L, "shared") for L in AL.ROSTER_LAYERS}
    rank = np.array([AL.ROSTER_LAYERS.index(m["layer"]) for m in meta], np.float64)
    eidx = np.array([m["expert"] for m in meta])
    fold_of = {e: i // 2 for i, e in enumerate(AL.ROSTER_EXPERTS)}
    outer = np.array([fold_of[e] for e in eidx])

    B = {k: blocks_for(units, k) for k in ("theta", "conv", "rp", "raw", "thetastd")}
    res = {"n_units": len(units), "roster_layers": AL.ROSTER_LAYERS, "roster_experts": AL.ROSTER_EXPERTS,
           "encode_seconds_total": float(sum(float(u["seconds"]) for u in units + list(shared.values())))}

    # ---------------- P1
    p1 = {}
    sets = {"metadata_only(generic: constant)": [np.ones((len(units), 1))], "conventional": [B["conv"]], "theta": [B["theta"]],
            "conv+theta": [B["conv"], B["theta"]], "random_projection": [B["rp"]], "raw_token_mean": [B["raw"]],
            "conv+random_projection": [B["conv"], B["rp"]]}
    for name, blocks in sets.items():
        if name.startswith("metadata"):
            pred = np.full_like(rank, np.nan)
            for g in np.unique(outer):
                pred[outer == g] = rank[outer != g].mean()
        else:
            pred = F.cv_predict(blocks, rank, outer, eidx)
        p1[name] = {"r2": F.r2(rank, pred), "spearman": F.spearman(rank, pred),
                    "r2_ci95_bootstrap_expert_index": F.group_bootstrap_ci(rank, pred, eidx)}
    inc = F.increment_test([B["conv"]], B["theta"], rank, outer, eidx, n_perm=N_PERM)
    inc_rp = F.increment_test([B["conv"]], B["rp"], rank, outer, eidx, n_perm=200, seed=1)
    p1["increment_theta_over_conventional"] = inc
    p1["increment_rp_over_conventional(matched control, 200 perms)"] = inc_rp
    res["P1_layer_rank"] = p1

    # ---------------- exploratory geometry (labelled)
    ex = {}
    ex["silhouette_by_layer"] = {k: silhouette(B[k], rank) for k in ("theta", "conv", "rp", "raw")}
    ex["silhouette_by_expert_index(negative control)"] = {k: silhouette(B[k], eidx) for k in ("theta", "conv", "rp")}
    # cross-layer distance matrices (median inter-unit distance, standardized feature space)
    for k in ("theta", "conv", "rp"):
        Z = (B[k] - B[k].mean(0)) / (B[k].std(0) + 1e-12)
        M = np.zeros((8, 8))
        for i in range(8):
            for j in range(8):
                a, b = Z[rank == i], Z[rank == j]
                D = np.linalg.norm(a[:, None] - b[None], axis=-1)
                M[i, j] = np.median(D[np.triu_indices(16, 1)]) if i == j else np.median(D)
        ex[f"layer_distance_matrix_{k}"] = M.round(3).tolist()
        ex[f"within_over_between_layer_{k}"] = float(np.mean(np.diag(M)) / np.mean(M[~np.eye(8, dtype=bool)]))
    # role pairing (gate<->up<->down identity of the same expert within a layer)
    by_layer = {L: [u for u, m in zip(units, meta) if m["layer"] == L] for L in AL.ROSTER_LAYERS}
    ex["role_pairing_accuracy_16way(chance 0.0625)"] = {
        f"{a}->{b}": {k: pairing_accuracy(by_layer, a, b, k) for k in ("theta", "conv", "rp")}
        for a, b in (("gate", "up"), ("gate", "down"), ("up", "down"))}
    ex["role_pairing_accuracy_16way(chance 0.0625)"]["gate->up"]["row_aligned_cosine_baseline"] = aligned_pairing_accuracy(AL.ROSTER_LAYERS[:2])
    # shared vs routed
    sh = {}
    for L in AL.ROSTER_LAYERS:
        R = np.array([AL.joint(u) for u in by_layer[L]]); s = AL.joint(shared[L])
        dr = np.linalg.norm(R - R.mean(0), axis=1)
        sh[L] = {"shared_to_routed_centroid_over_median_routed": float(np.linalg.norm(s - R.mean(0)) / np.median(dr))}
        Rc = np.array([AL.joint(u, "conv") for u in by_layer[L]]); sc = AL.joint(shared[L], "conv")
        mu, sd = Rc.mean(0), Rc.std(0) + 1e-12
        sh[L]["conv_shared_to_routed_centroid_over_median_routed"] = float(np.linalg.norm((sc - mu) / sd) / np.median(np.linalg.norm((Rc - mu) / sd, axis=1)))
    ex["shared_vs_routed"] = sh
    # outliers: within-layer distance-to-centroid z; agreement theta vs conv
    zt, zc = [], []
    for L in AL.ROSTER_LAYERS:
        for k, store in (("theta", zt), ("conv", zc)):
            X = np.array([AL.joint(u, k) for u in by_layer[L]])
            X = (X - X.mean(0)) / (X.std(0) + 1e-12) if k == "conv" else X
            d = np.linalg.norm(X - X.mean(0), axis=1)
            store += list((d - d.mean()) / d.std())
    ex["outlier_score_spearman_theta_vs_conv"] = W.spearman(zt, zc)
    top = np.argsort(zt)[::-1][:5]
    ex["top_theta_outliers"] = [{**meta[i], "z_theta": float(zt[i]), "z_conv": float(zc[i])} for i in top]
    # what drives theta: correlation of theta PCs with conventional stats
    Zt = (B["theta"] - B["theta"].mean(0)); u_, s_, _ = np.linalg.svd(Zt, full_matrices=False)
    pcs = u_[:, :3] * s_[:3]
    conv_names = [f"{r}.{n}" for r in AL.ROLES for n in F.CONV_NAMES]
    ex["theta_pc_top_conventional_correlates"] = []
    for i in range(3):
        c = np.array([abs(np.corrcoef(pcs[:, i], B["conv"][:, j])[0, 1]) if B["conv"][:, j].std() > 0 else 0 for j in range(B["conv"].shape[1])])
        o = np.argsort(c)[::-1][:5]
        ex["theta_pc_top_conventional_correlates"].append({"pc": i + 1, "var_share": float(s_[i] ** 2 / (s_ ** 2).sum()),
                                                            "top": [[conv_names[j], round(float(c[j]), 3)] for j in o],
                                                            "abs_spearman_with_layer_rank": abs(W.spearman(pcs[:, i], rank))})
    # linear predictability of theta from conventional (cross-validated R2 of each theta PC from conv)
    Ztheta16 = u_[:, :8] * s_[:8]
    ex["theta_top8pc_r2_from_conventional_cv"] = [F.r2(Ztheta16[:, i], F.cv_predict([B["conv"]], Ztheta16[:, i], outer, eidx)) for i in range(8)]
    res["exploratory"] = ex

    # ---------------- per-unit coordinates for the export
    xy_t, var_t = pca2(B["theta"]); xy_c, var_c = pca2(B["conv"])
    rows = []
    for i, m in enumerate(meta):
        rows.append({**m, "unit_id": f"blk.{m['layer']}.exp.{m['expert']}", "theta_pc1": float(xy_t[i, 0]), "theta_pc2": float(xy_t[i, 1]),
                     "conv_pc1": float(xy_c[i, 0]), "conv_pc2": float(xy_c[i, 1]), "outlier_z_theta": float(zt[i]),
                     "outlier_z_conv": float(zc[i])})
    res["pc_variance_share"] = {"theta": var_t, "conv": var_c}
    W.write_json("expert_atlas_units.json", {"units": rows, "slices": {r["unit_id"]: u["slices"] for r, u in zip(rows, units)},
                                             "shared_slices": {f"blk.{L}.shexp": shared[L]["slices"] for L in AL.ROSTER_LAYERS}},
                 __file__, EXTRA)
    order = [r["unit_id"] for r in rows] + [f"blk.{L}.shexp" for L in AL.ROSTER_LAYERS]
    allu = units + [shared[L] for L in AL.ROSTER_LAYERS]
    W.write_json("expert_embeddings.json", {
        "unit_ids": order,
        "theta_joint_384": np.round([AL.joint(u) for u in allu], 6).tolist(),
        "conventional_joint": np.round([AL.joint(u, "conv") for u in allu], 6).tolist(),
        "conventional_names": [f"{r}.{n}" for r in AL.ROLES for n in F.CONV_NAMES],
        "theta_pca16_routed": F.pca_export(B["theta"]), "conventional_pca16_routed": F.pca_export(B["conv"])}, __file__, EXTRA)
    W.write_json("stage_c_expert_atlas.json", res, __file__, EXTRA)


if __name__ == "__main__":
    main()
