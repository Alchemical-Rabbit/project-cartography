"""Priority 3 — functional organisation of the four hyper-connection streams (observational, CPU).

Source facts (src/models/qwen4exp.cpp:359-456, 500-590, 1446-1518):
  * res_hc starts as four identical copies of the token embedding (hc_init).
  * every block (40 attention/GDN + 40 FFN) writes the SAME vector b to all streams, scaled per stream
    and per token by w_s = 2 sigmoid(inject_s), inject = W_inject RMSNorm(x)·gamma / 4;
  * the only stream-specific write directions come from the Engram at block 1 (stream-specific gate
    and stream-specific conv channels).
  Hence  x_s = e + Engram_s + sum_k w_{s,k} b_k  and the stream differences live in
  span{b_k} weighted by (w_{s,k} - mean_s w_{s,k}) plus the Engram terms.

Data (exact native F32 residuals, read-only):
  Phase III/IV NPZ captures: l_last-{7,19,31,39} at offsets -16/-4/0 (+ top_id/runner_up_id).
  Phase VII-O: l_last-{23,34} at every event and generated position (discovery + validation).

Analyses: per-stream magnitude / variance, common-mode vs differential energy, cross-stream cosine
(raw and population-centred), effective rank (participation ratio, 90% PCs), cross-stream linear
predictability with group-held-out splits, stage-wise changes at Phase VII-O boundaries.
No count / cardinality readout is fitted (Kimi PHASE7O_REVIEW §5.3 already did per-stream readouts).

Output: results/streams_structure.json
"""
from __future__ import annotations

import collections
import glob
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402

RNG = np.random.default_rng(7)
PH3_LAYERS = [7, 19, 31, 39]
PH7_LAYERS = [23, 34]


# ------------------------------------------------------------------ loaders
def load_phase3():
    files = sorted(glob.glob(str(C.VIV / "phase3" / "**" / "*.npz"), recursive=True)) + \
        sorted(glob.glob(str(C.VIV / "phase4" / "**" / "*.npz"), recursive=True))
    X = {L: [] for L in PH3_LAYERS}
    meta = []
    seen = set()
    for f in files:
        z = np.load(f)
        if "l_last-39" not in z.files:
            continue
        for t in range(z["l_last-39"].shape[0]):
            h = hashlib.sha1(z["l_last-39"][t].tobytes()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            for L in PH3_LAYERS:
                X[L].append(z[f"l_last-{L}"][t])
            meta.append({"file": str(Path(f).relative_to(C.VIV)), "t": t,
                         "group": str(Path(f).relative_to(C.VIV)).split("/")[0] + "/" + Path(f).stem.split("-s")[0],
                         "offset": int(z["offsets"][t]) if "offsets" in z.files else None,
                         "top_id": int(z["top_id"][t]), "runner_up_id": int(z["runner_up_id"][t]),
                         "token_id": int(z["token_ids"][t]) if "token_ids" in z.files else None,
                         "top_margin": float(z["top_margin"][t])})
    return {L: np.stack(v).astype(np.float32) for L, v in X.items()}, meta


def load_phase7o(split):
    base = C.VIV / "phase7o"
    rows = [json.loads(l) for l in open(base / "native" / split / "rows.jsonl")]
    stage = {}
    for fn in (f"{split}.jsonl", f"{split}-queries.jsonl"):
        for l in open(base / "subjects" / fn):
            r = json.loads(l)
            for e in r["events"]:
                stage[(r["source_id"], e["position"])] = e["stage"]
    files = {}
    X = np.empty((len(rows), 2, 4, 2048), np.float32)
    for i, r in enumerate(rows):
        if r["blob"] not in files:
            files[r["blob"]] = np.memmap(r["blob"], mode="r", dtype="<f4")
        p = r["offset_bytes"] // 4
        X[i] = files[r["blob"]][p:p + 16384].reshape(2, 4, 2048)
    meta = [{"source_id": r["source_id"], "base_id": r["base_id"], "position": r["position"],
             "stage": stage.get((r["source_id"], r["position"]),
                                "generated" if r.get("consumed_generated_index") is not None else "unlabelled")}
            for r in rows]
    return {23: X[:, 0], 34: X[:, 1]}, meta


# ------------------------------------------------------------------ analyses
def q(a, ps=(5, 25, 50, 75, 95)):
    a = np.asarray(a)
    return {str(p): float(np.quantile(a, p / 100)) for p in ps}


def eig_stats(Z):
    """Participation ratio and #PCs for 90% variance of centred data Z [n, d] (float64)."""
    n, d = Z.shape
    if d <= n:
        ev = np.linalg.eigvalsh(Z.T @ Z / n)
    else:
        ev = np.linalg.eigvalsh(Z @ Z.T / n)
    ev = np.clip(ev[::-1], 0, None)
    c = np.cumsum(ev) / ev.sum()
    return {"participation_ratio": float(ev.sum() ** 2 / np.sum(ev ** 2)),
            "pcs_for_90pct": int(np.searchsorted(c, 0.90) + 1), "pcs_for_50pct": int(np.searchsorted(c, 0.50) + 1),
            "top1_fraction": float(ev[0] / ev.sum())}


def group_split(groups, frac=0.7):
    ug = sorted(set(groups))
    RNG.shuffle(ug)
    tr = set(ug[: int(len(ug) * frac)])
    m = np.array([g in tr for g in groups])
    return m, ~m


def cross_predictability(X, groups, k=64, lam=1e-3):
    """Held-out R^2 of stream t from stream s (PCA-k of each, ridge), group-split."""
    tr, te = group_split(groups)
    Z = X.astype(np.float64)
    out = np.zeros((4, 4))
    P = []
    for s in range(4):
        mu = Z[tr, s].mean(0)
        U, S, Vt = np.linalg.svd(Z[tr, s] - mu, full_matrices=False)
        P.append((mu, Vt[:k]))
    for s in range(4):
        mu, V = P[s]
        A_tr = (Z[tr, s] - mu) @ V.T; A_te = (Z[te, s] - mu) @ V.T
        for t in range(4):
            Y_tr = Z[tr, t] - Z[tr, t].mean(0); Y_te = Z[te, t] - Z[tr, t].mean(0)
            Wt = np.linalg.solve(A_tr.T @ A_tr + lam * len(A_tr) * np.eye(k), A_tr.T @ Y_tr)
            res = Y_te - A_te @ Wt
            out[s, t] = 1 - np.sum(res ** 2) / np.sum(Y_te ** 2)
    return out


def analyse_layer(X, groups, label):
    """X [n, 4, 2048] float32."""
    Z = X.astype(np.float64)
    n = len(Z)
    rms = np.sqrt(np.mean(Z ** 2, axis=2))                          # [n, 4]
    common = Z.mean(axis=1, keepdims=True)                         # [n, 1, 2048]
    diff = Z - common
    e_tot = np.sum(Z ** 2, axis=(1, 2))
    e_common = 4 * np.sum(common[:, 0] ** 2, axis=1)
    nz = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
    cos_raw = np.einsum("nsd,ntd->nst", nz(Z), nz(Z))
    mu = Z.mean(axis=0, keepdims=True)
    Zc = Z - mu
    cos_c = np.einsum("nsd,ntd->nst", nz(Zc), nz(Zc))
    var_s = np.sum(Zc ** 2, axis=(0, 2)) / n                       # total variance per stream
    var_common = 4 * np.sum(Zc.mean(axis=1) ** 2) / n
    sub = RNG.choice(n, size=min(n, 6000), replace=False)
    er = {f"stream_{s}": eig_stats(Zc[sub, s]) for s in range(4)}
    er["stream_mean"] = eig_stats(Zc[sub].mean(axis=1))
    er["stream_differential_concat"] = eig_stats((Zc[sub] - Zc[sub].mean(axis=1, keepdims=True)).reshape(len(sub), -1))
    er["concat_8192"] = eig_stats(Zc[sub].reshape(len(sub), -1))
    # per-frame singular spectrum of the 4 raw stream vectors
    sv = np.linalg.svd(Z[sub], compute_uv=False)                   # [m, 4]
    frac = sv ** 2 / np.sum(sv ** 2, axis=1, keepdims=True)
    # per-frame singular spectrum of the differential part
    svd_d = np.linalg.svd(diff[sub], compute_uv=False)
    frac_d = svd_d ** 2 / np.maximum(np.sum(svd_d ** 2, axis=1, keepdims=True), 1e-30)
    out = {
        "label": label, "n_frames": n, "n_groups": len(set(groups)),
        "rms_by_stream": {s: q(rms[:, s]) for s in range(4)},
        "rms_ratio_to_stream_mean_median": (np.median(rms / rms.mean(1, keepdims=True), axis=0)).tolist(),
        "common_mode_energy_fraction": q(e_common / e_tot),
        "cos_raw_median": np.median(cos_raw, axis=0).round(4).tolist(),
        "cos_centred_median": np.median(cos_c, axis=0).round(4).tolist(),
        "variance_by_stream": var_s.tolist(),
        "variance_fraction_by_stream": (var_s / var_s.sum()).tolist(),
        "common_mode_variance_fraction": float(var_common / var_s.sum()),
        "effective_rank": er,
        "per_frame_4vector_sv_energy_fraction_median": np.median(frac, axis=0).tolist(),
        "per_frame_differential_sv_energy_fraction_median": np.median(frac_d, axis=0).tolist(),
        "cross_stream_heldout_R2_pca64": cross_predictability(X, groups).round(4).tolist(),
    }
    return out


def boundary_changes(X23, X34, meta):
    """Per-stream relative change between consecutive frames of one source, by stage of the later frame."""
    by_src = collections.defaultdict(list)
    for i, m in enumerate(meta):
        by_src[m["source_id"]].append(i)
    rec = collections.defaultdict(lambda: {23: [], 34: []})
    stage_rms = collections.defaultdict(lambda: {23: [], 34: []})
    for src, idx in by_src.items():
        idx = sorted(idx, key=lambda i: meta[i]["position"])
        for a, b in zip(idx, idx[1:]):
            st = meta[b]["stage"]
            for L, X in ((23, X23), (34, X34)):
                xa, xb = X[a].astype(np.float64), X[b].astype(np.float64)
                rel = np.linalg.norm(xb - xa, axis=1) / np.linalg.norm(xa, axis=1)
                da = xa - xa.mean(0); db = xb - xb.mean(0)
                rel_d = np.linalg.norm(db - da) / np.linalg.norm(da)
                rec[st][L].append(np.concatenate([rel, [rel_d]]))
        for i in idx:
            for L, X in ((23, X23), (34, X34)):
                stage_rms[meta[i]["stage"]][L].append(np.sqrt(np.mean(X[i].astype(np.float64) ** 2, axis=1)))
    out = {}
    for st, d in sorted(rec.items()):
        out[st] = {}
        for L in (23, 34):
            A = np.array(d[L])
            out[st][L] = {"n": len(A), "median_rel_change_by_stream": np.median(A[:, :4], axis=0).round(4).tolist(),
                          "median_rel_change_differential": float(np.median(A[:, 4])),
                          "median_rel_change_ratio_to_stream_mean": np.median(A[:, :4] / A[:, :4].mean(1, keepdims=True), axis=0).round(4).tolist()}
    rms_out = {st: {L: np.median(np.array(d[L]), axis=0).round(4).tolist() for L in (23, 34)} for st, d in stage_rms.items()}
    return {"consecutive_frame_changes_by_later_stage": out, "median_rms_by_stage": rms_out}


def main():
    res = {"phase3": {}, "phase7o": {}}
    X3, meta3 = load_phase3()
    groups3 = [m["group"] for m in meta3]
    print("phase3 frames", len(meta3), "groups", len(set(groups3)))
    for L in PH3_LAYERS:
        res["phase3"][L] = analyse_layer(X3[L], groups3, f"phase3 l_last-{L}")
        print("phase3", L, "rms", {s: round(v["50"], 3) for s, v in res["phase3"][L]["rms_by_stream"].items()},
              "common energy", round(res["phase3"][L]["common_mode_energy_fraction"]["50"], 4),
              "var frac", np.round(res["phase3"][L]["variance_fraction_by_stream"], 3))
    res["phase3_meta"] = {"n_frames": len(meta3), "groups": collections.Counter(groups3).most_common()}
    for split in ("discovery", "validation"):
        X7, meta7 = load_phase7o(split)
        groups7 = [m["base_id"] for m in meta7]
        res["phase7o"][split] = {}
        for L in PH7_LAYERS:
            res["phase7o"][split][L] = analyse_layer(X7[L], groups7, f"phase7o {split} l_last-{L}")
            r = res["phase7o"][split][L]
            print("phase7o", split, L, "rms", {s: round(v["50"], 3) for s, v in r["rms_by_stream"].items()},
                  "common energy", round(r["common_mode_energy_fraction"]["50"], 4),
                  "var frac", np.round(r["variance_fraction_by_stream"], 3))
        res["phase7o"][split]["boundaries"] = boundary_changes(X7[23], X7[34], meta7)
        res["phase7o"][split]["stage_counts"] = collections.Counter(m["stage"] for m in meta7)
        del X7
    C.write_json(C.RESULTS / "streams_structure.json", res, __file__)


if __name__ == "__main__":
    main()
