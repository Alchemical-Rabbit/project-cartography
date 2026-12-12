"""Stage D: Gated DeltaNet head atlas and primary comparison P3 (PROTOCOL.md §3, §4, §6).

Predict each value head's static half-life h0 = ln2 / -(softplus(dt)·a) from projection weights only:
ssm_a and dt are never encoded or used as features. Strict variant also excludes beta/alpha (update-gate
and decay projections). Held-layer CV (folds = layer mod 5).
Writes results/stage_d_gdn[_<size>].json and results/gdn_heads[_<size>].json (no suffix for 200M).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import atlas_lib as AL  # noqa: E402
import features as F  # noqa: E402
import gguf_adapter as A  # noqa: E402
import lape_rules as LR  # noqa: E402
import recurrent_timescales as RT  # noqa: E402  (Cartography II, read-only import)

EXTRA = {"protocol_sha256": AL.PROTOCOL_SHA}
GDN_LAYERS = RT.REC
NK, NV = 16, 32
STRICT = ("q", "k", "v", "z")
PRIMARY = STRICT + ("beta", "alpha")


def layer_tensors(L: int, precision: str = "bf16", perm_k=None, perm_v=None) -> list:
    """Frozen GDN state dict of one layer. perm_k / perm_v: optional function-preserving permutations of the
    128 key dimensions (rows of every q_k and k_k) / value dimensions (rows of every v_j and z_j) (Addendum A1 Q2)."""
    tensors = []
    for k in range(NK):
        qk = {s.role: a for s, a in A.gdn_key_head(L, k, precision)}
        q, kk = qk["q"], qk["k"]
        if perm_k is not None:
            q, kk = q[perm_k], kk[perm_k]
        tensors += [(f"q{k}", q), (f"k{k}", kk)]
    for j in range(NV):
        vz = {s.role: a for s, a in A.gdn_value_head(L, j, precision)}
        v, z = vz["v"], vz["z"]
        if perm_v is not None:
            v, z = v[perm_v], z[perm_v]
        tensors += [(f"v{j}", v), (f"z{j}", z)]
    ba = {s.role: a for s, a in A.gdn_beta_alpha(L, precision)}
    tensors += [("beta", ba["beta"]), ("alpha", ba["alpha"])]
    return tensors


def encode_layer(th, L: int, precision: str = "bf16", tag: str = "", tensors=None, zero_lape: bool = False) -> dict:
    path = W.CACHE / th.tag / "gdn" / f"L{L}_{precision}{tag}.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    tensors = layer_tensors(L, precision) if tensors is None else tensors
    strs = LR.gdn_strings()
    lp = {n: (th.zero_lape() if zero_lape else th.lape_vector(strs[n.rstrip("0123456789")])) for n, _ in tensors}
    enc = th.encode(tensors, lp)
    # window alignment check: window w holds exactly tensors {2w, 2w+1}
    for w in range(enc.latents.shape[0]):
        ti = sorted(set(enc.pos[w][enc.valid[w], 0].tolist()))
        assert ti == [2 * w, 2 * w + 1], (L, w, ti)
    out = {"seconds": np.array(enc.seconds), "n_windows": np.array(enc.latents.shape[0])}
    for i, (n, a) in enumerate(tensors):
        if n in ("beta", "alpha"):
            tl, tp = enc.token_latents(i), enc.token_pos(i)
            out[f"theta:{n}"] = np.stack([tl[tp[:, 1] == r].mean(0) for r in range(NV)]).astype(np.float64)
            out[f"conv:{n}"] = np.stack([F.conventional(a[r:r + 1]) for r in range(NV)])
            out[f"rp:{n}"] = np.stack([F.random_projection(a[r:r + 1]) for r in range(NV)])
            out[f"rownorm:{n}"] = np.linalg.norm(a.astype(np.float64), axis=1)
        else:
            out[f"theta:{n}"] = enc.pooled(i).astype(np.float64)
            out[f"conv:{n}"] = F.conventional(a)
            out[f"rp:{n}"] = F.random_projection(a)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def head_features(lay: dict, j: int, kind: str, roles) -> np.ndarray:
    k = j % NK
    parts = []
    for r in roles:
        if r == "q":
            parts.append(lay[f"{kind}:q{k}"])
        elif r == "k":
            parts.append(lay[f"{kind}:k{k}"])
        elif r in ("v", "z"):
            parts.append(lay[f"{kind}:{r}{j}"])
        else:
            parts.append(lay[f"{kind}:{r}"][j])
    return np.concatenate(parts)


def targets():
    """log10 static h0 per (layer, GGUF value head), live from the GGUF, cross-checked against Cartography II."""
    c2 = json.loads((W.CARTO / "results" / "recurrent_timescales.json").read_text())
    y, layer, head = [], [], []
    for L in GDN_LAYERS:
        st = RT.static_layer(L, "q4")
        assert np.allclose(st["h0"], c2["static"][str(L)]["halflife_at_alpha0"], rtol=1e-6, atol=5.01e-5)   # record is .round(4)
        y += list(np.log10(st["h0"])); layer += [L] * NV; head += list(range(NV))
    return np.array(y), np.array(layer), np.array(head), c2


def main(size: str = "200M", n_perm: int = 500):
    th = TR.Theta(size)
    sfx = "" if size == "200M" else f"_{size}"
    LAY = {}
    for L in GDN_LAYERS:
        LAY[L] = encode_layer(th, L)
    y, layer, head, c2 = targets()
    alpha_norm = np.concatenate([LAY[L]["rownorm:alpha"] for L in GDN_LAYERS])
    dead_set = {tuple(x) for x in c2["static_summary"]["dead_alpha_heads"]}
    dead = np.array([(L, j) in dead_set for L, j in zip(layer, head)])
    outer = layer % 5
    res = {"theta_size": size, "n_heads": int(y.size), "layers": GDN_LAYERS, "target": "log10 static half-life h0 (tokens) at alpha=0",
           "target_quantiles": W.q(y, (1, 5, 25, 50, 75, 95, 99)),
           "encode_seconds_total": float(sum(float(LAY[L]["seconds"]) for L in GDN_LAYERS)),
           "features_never_include": ["ssm_a", "ssm_dt.bias", "ssm_conv1d", "ssm_norm", "ssm_out"]}
    depth = layer[:, None].astype(np.float64)
    for variant, roles in (("primary", PRIMARY), ("strict", STRICT)):
        X = {k: np.array([head_features(LAY[L], j, k, roles) for L, j in zip(layer, head)]) for k in ("theta", "conv", "rp")}
        sets = {"layer_depth_only": [depth], "conventional": [X["conv"]], "theta": [X["theta"]],
                "conv+theta": [X["conv"], X["theta"]], "random_projection": [X["rp"]], "conv+random_projection": [X["conv"], X["rp"]],
                "depth+conventional": [depth, X["conv"]], "depth+conv+theta": [depth, X["conv"], X["theta"]]}
        out = {}
        preds = {}
        for name, blocks in sets.items():
            p = F.cv_predict(blocks, y, outer, layer)
            preds[name] = p
            out[name] = {"r2": F.r2(y, p), "spearman": F.spearman(y, p), "r2_ci95_bootstrap_layers": F.group_bootstrap_ci(y, p, layer)}
        out["increment_theta_over_conventional"] = F.increment_test([X["conv"]], X["theta"], y, outer, layer, n_perm=n_perm)
        out["increment_rp_over_conventional(matched control, 200 perms)"] = F.increment_test([X["conv"]], X["rp"], y, outer, layer, n_perm=200, seed=1)
        out["increment_theta_over_depth+conventional(secondary, 200 perms)"] = F.increment_test([depth, X["conv"]], X["theta"], y, outer, layer, n_perm=200, seed=2)
        # within-layer component: target and predictions centred per layer
        yc = y - np.array([y[layer == L].mean() for L in layer])
        out["within_layer_spearman"] = {n: F.spearman(yc, preds[n] - np.array([preds[n][layer == L].mean() for L in layer]))
                                        for n in ("conventional", "theta", "conv+theta", "random_projection")}
        # dead-alpha heads: descriptive rank of distance to layer centroid (Theta), no test
        Z = X["theta"]
        dz = np.zeros(len(y))
        for L in GDN_LAYERS:
            m = layer == L
            d = np.linalg.norm(Z[m] - Z[m].mean(0), axis=1); dz[m] = (d - d.mean()) / d.std()
        out["dead_alpha_heads_theta_outlier_rank_within_layer"] = [
            {"layer": int(L), "head": int(j), "z": float(dz[i]), "rank_in_layer_of_32": int((dz[layer == L] > dz[i]).sum() + 1)}
            for i, (L, j) in enumerate(zip(layer, head)) if dead[i]]
        res[f"P3_{variant}"] = out
        if variant == "strict":
            strict_X = X
    # secondary descriptive target: realised/static half-life ratio at blocks 8/20/24/32 (Cartography II)
    rr = {}
    for key in ("blk8_phase3", "blk20_phase3", "blk32_phase3", "blk24_phase7o_validation"):
        L = int(key.split("_")[0][3:])
        h_real = np.array(c2["realised"][key]["halflife_median_by_head"])
        h_stat = np.array(c2["static"][str(L)]["halflife_at_alpha0"])
        rr[L] = np.log10(np.maximum(h_real, 1e-6) / h_stat)
    m = np.isin(layer, list(rr))
    yr = np.concatenate([rr[L] for L in layer[m][::NV]])
    sec = {"layers": sorted(rr), "note": "descriptive only (4 layers); held-layer CV with one layer per fold"}
    for name, blk in (("conventional", [strict_X["conv"][m]]), ("theta", [strict_X["theta"][m]]), ("random_projection", [strict_X["rp"][m]])):
        p = F.cv_predict(blk, yr, layer[m], layer[m])
        sec[name] = {"r2": F.r2(yr, p), "spearman": F.spearman(yr, p)}
    res["secondary_realised_over_static_ratio(strict features)"] = sec
    # exploratory taxonomy: k-means (k=4) on strict PCA-16; agreement with h0 quartiles and with layer
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_mutual_info_score as ami
    tax = {}
    yq = np.digitize(y, np.quantile(y, [0.25, 0.5, 0.75]))
    for k in ("theta", "conv", "rp"):
        Zs = (strict_X[k] - strict_X[k].mean(0)) / (strict_X[k].std(0) + 1e-12)
        _, _, vt = np.linalg.svd(Zs, full_matrices=False)
        lab = KMeans(4, n_init=10, random_state=0).fit_predict(Zs @ vt[:16].T)
        tax[k] = {"ami_with_h0_quartile": float(ami(yq, lab)), "ami_with_layer": float(ami(layer, lab)),
                  "ami_with_key_head_parity(j<16)": float(ami(head < 16, lab))}
    res["exploratory_taxonomy_kmeans4_strict"] = tax
    # per-head rows for export
    pS = F.cv_predict([strict_X["theta"]], y, outer, layer)
    pC = F.cv_predict([strict_X["conv"]], y, outer, layer)
    rows = [{"unit_id": f"blk.{int(L)}.gdn.vhead.{int(j)}", "layer": int(L), "value_head_gguf": int(j), "key_head_gguf": int(j % NK),
             "value_head_hf": A.hf_value_head(int(j)), "log10_h0": float(y[i]), "heldout_pred_theta_strict": float(pS[i]),
             "heldout_pred_conv_strict": float(pC[i]), "dead_alpha": bool(dead[i]), "alpha_row_norm": float(alpha_norm[i])}
            for i, (L, j) in enumerate(zip(layer, head))]
    W.write_json(f"gdn_heads{sfx}.json", {"heads": rows, "theta_strict_pca16": F.pca_export(strict_X["theta"]),
                                    "conventional_strict_pca16": F.pca_export(strict_X["conv"]),
                                    "row_order": "rows follow 'heads' (layer-major, GGUF value-head order)"}, __file__, EXTRA)
    extra = dict(EXTRA)
    if size != "200M":
        extra["addendum_sha256"] = W.sha256_file(W.WSA / "PROTOCOL_ADDENDUM_1B_GDN.md")
    W.write_json(f"stage_d_gdn{sfx}.json", res, __file__, extra)


if __name__ == "__main__":
    main(size=sys.argv[1] if len(sys.argv) > 1 else "200M")
