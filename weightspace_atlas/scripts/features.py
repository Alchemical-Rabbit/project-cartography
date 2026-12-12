"""Conventional weight features, matched baselines and the shared prediction/statistics toolkit.

All features are computed in float64 from exactly the arrays handed to Theta (PROTOCOL.md §5).
"""
from __future__ import annotations

import numpy as np
from scipy import stats as sst
from threadpoolctl import threadpool_limits

TOKEN = 256
_RP = np.random.default_rng(7).standard_normal((128, TOKEN)) / np.sqrt(TOKEN)    # fixed random projection

CONV_NAMES = (["mean", "std_log", "absmean_log", "skew", "exkurt"]
              + [f"q{p:02d}_over_std" for p in (1, 5, 25, 50, 75, 95, 99)]
              + ["frac_gt3sd", "frac_gt6sd", "maxabs_over_std_log", "fro_log", "spec_log", "stable_rank_log",
                 "participation_ratio_log", "effective_rank_log"]
              + [f"sv{i}_rel" for i in range(1, 9)]
              + ["rownorm_mean_log", "rownorm_cv", "rownorm_q05_rel", "rownorm_q95_rel",
                 "colnorm_mean_log", "colnorm_cv", "colnorm_q05_rel", "colnorm_q95_rel", "near_zero_frac"])


def conventional(Wt: np.ndarray) -> np.ndarray:
    A = np.asarray(Wt, dtype=np.float64)
    A2 = A.reshape(A.shape[0], -1) if A.ndim != 2 else A
    x = A2.ravel()
    sd = x.std() + 1e-30
    qs = np.quantile(x, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    s = np.linalg.svd(A2, compute_uv=False) if min(A2.shape) > 1 else np.array([np.linalg.norm(A2)])
    s2 = s ** 2
    p = s2 / s2.sum()
    sv = np.zeros(8)
    sv[: min(8, s.size)] = s[:8] / s[0]
    rn = np.linalg.norm(A2, axis=1)
    cn = np.linalg.norm(A2, axis=0)
    f = [x.mean() / sd, np.log(sd), np.log(np.abs(x).mean() + 1e-30), sst.skew(x), sst.kurtosis(x)]
    f += list(qs / sd)
    f += [np.mean(np.abs(x) > 3 * sd), np.mean(np.abs(x) > 6 * sd), np.log(np.abs(x).max() / sd),
          np.log(np.linalg.norm(x)), np.log(s[0]), np.log(s2.sum() / s2[0]), np.log(s2.sum() ** 2 / (s2 ** 2).sum()),
          float(-(p * np.log(p + 1e-300)).sum())]
    f += list(sv)
    f += [np.log(rn.mean()), rn.std() / rn.mean(), np.quantile(rn, 0.05) / rn.mean(), np.quantile(rn, 0.95) / rn.mean(),
          np.log(cn.mean()), cn.std() / cn.mean(), np.quantile(cn, 0.05) / cn.mean(), np.quantile(cn, 0.95) / cn.mean(),
          np.mean(np.abs(x) < 1e-3 * sd)]
    return np.asarray(f, dtype=np.float64)


def tokens_of(Wt: np.ndarray) -> np.ndarray:
    """Theta's own wide/packed tokenization (pads included) -> [n_tokens, 256] and validity counts."""
    A = np.asarray(Wt, dtype=np.float64)
    A2 = A.reshape(1, -1) if A.ndim <= 1 else A.reshape(A.shape[0], -1)
    if A2.shape[1] <= 2:
        flat = A2.ravel()
        n = -(-flat.size // TOKEN)
        return np.pad(flat, (0, n * TOKEN - flat.size)).reshape(n, TOKEN)
    tpr = -(-A2.shape[1] // TOKEN)
    return np.pad(A2, ((0, 0), (0, tpr * TOKEN - A2.shape[1]))).reshape(-1, TOKEN)


def random_projection(Wt: np.ndarray) -> np.ndarray:
    """Matched-dimension (128) random projection with Theta's pooling rule (mean over tokens)."""
    return (tokens_of(Wt) @ _RP.T).mean(0)


def raw_token_mean(Wt: np.ndarray) -> np.ndarray:
    return tokens_of(Wt).mean(0)


def subspace_similarity(A: np.ndarray, B: np.ndarray, k: int = 32) -> float:
    """Alignment-aware similarity: mean cosine of principal angles between top-k right singular subspaces."""
    _, _, va = np.linalg.svd(np.asarray(A, np.float64), full_matrices=False)
    _, _, vb = np.linalg.svd(np.asarray(B, np.float64), full_matrices=False)
    s = np.linalg.svd(va[:k] @ vb[:k].T, compute_uv=False)
    return float(np.mean(np.clip(s, 0, 1)))


# ---------------------------------------------------------------- prediction toolkit
ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)


class Block:
    """Train-only standardize + PCA(<=k) of one feature block."""

    def __init__(self, k: int = 16):
        self.k = k

    def fit(self, X):
        X = np.asarray(X, np.float64)
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-12
        Z = (X - self.mu) / self.sd
        k = int(min(self.k, Z.shape[0] - 1, Z.shape[1]))
        if Z.shape[1] <= Z.shape[0]:
            w, V = np.linalg.eigh(Z.T @ Z)
            self.V = V[:, ::-1][:, :k]
        else:
            _, _, vt = np.linalg.svd(Z, full_matrices=False)
            self.V = vt[:k].T
        z = Z @ self.V
        self.zsd = z.std(0) + 1e-12
        return self

    def transform(self, X):
        return ((np.asarray(X, np.float64) - self.mu) / self.sd) @ self.V / self.zsd


def _ridge_fit(Z, y, a):
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + a * np.eye(Z.shape[1]), Z.T @ (y - ym))
    return beta, ym


def _design(blocks_tr, blocks_te, k):
    Ztr, Zte = [], []
    for Xtr, Xte in zip(blocks_tr, blocks_te):
        b = Block(k).fit(Xtr)
        Ztr.append(b.transform(Xtr)); Zte.append(b.transform(Xte))
    return np.hstack(Ztr), np.hstack(Zte)


def fit_predict(blocks: list[np.ndarray], y: np.ndarray, train: np.ndarray, test: np.ndarray,
                inner_groups: np.ndarray, k: int = 16) -> np.ndarray:
    """Ridge on train-only standardized/PCA'd blocks, alpha chosen by inner grouped CV on train."""
    tr_blocks = [B[train] for B in blocks]
    ytr = y[train]
    g = inner_groups[train]
    ug = np.unique(g)
    besta = ALPHAS[0]
    if ug.size >= 3:
        folds = np.array_split(np.random.default_rng(0).permutation(ug), min(5, ug.size))
        sse = np.zeros(len(ALPHAS))
        for fg in folds:                       # design (standardize + PCA) once per inner fold, then every alpha
            te = np.isin(g, fg)
            Ztr, Zte = _design([B[~te] for B in tr_blocks], [B[te] for B in tr_blocks], k)
            for ia, a in enumerate(ALPHAS):
                beta, ym = _ridge_fit(Ztr, ytr[~te], a)
                sse[ia] += float(((Zte @ beta + ym - ytr[te]) ** 2).sum())
        besta = ALPHAS[int(np.argmin(sse))]
    Ztr, Zte = _design(tr_blocks, [B[test] for B in blocks], k)
    beta, ym = _ridge_fit(Ztr, ytr, besta)
    return Zte @ beta + ym


def cv_predict(blocks, y, outer_groups, inner_groups=None, k=16) -> np.ndarray:
    with threadpool_limits(1):          # small dense algebra: one BLAS thread is ~60x faster than 64 here
        return _cv_predict(blocks, y, outer_groups, inner_groups, k)


def _cv_predict(blocks, y, outer_groups, inner_groups=None, k=16) -> np.ndarray:
    y = np.asarray(y, np.float64)
    inner_groups = outer_groups if inner_groups is None else inner_groups
    pred = np.full(y.shape, np.nan)
    for g in np.unique(outer_groups):
        te = outer_groups == g
        pred[te] = fit_predict(blocks, y, np.where(~te)[0], np.where(te)[0], inner_groups, k)
    return pred


def r2(y, p) -> float:
    y = np.asarray(y, np.float64); p = np.asarray(p, np.float64)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def spearman(y, p) -> float:
    return float(sst.spearmanr(y, p).statistic)


POOL_CPU_SECONDS = 0.0      # CPU (user+sys) consumed by permutation-pool workers in this process's lifetime;
                            # wsa_common.resources() reports it (pool workers are not waited-for children)


def _perm_chunk(args):
    import time
    t0 = time.process_time()
    base_blocks, extra_block, y, outer_groups, inner_groups, k, r2b, perms = args
    out = []
    for perm in perms:
        pp = cv_predict(base_blocks + [extra_block[perm]], y, outer_groups, inner_groups, k)
        out.append(r2(y, pp) - r2b)
    return out, time.process_time() - t0


def increment_test(base_blocks, extra_block, y, outer_groups, inner_groups=None, n_perm=500, seed=0, k=16,
                   n_jobs: int | None = None) -> dict:
    """R2(base+extra) - R2(base); null: extra-block rows permuted across units, full refit (incl. inner CV) each time.
    Permutations run in a forkserver pool of single-threaded workers (n_jobs <= WSA_THREADS)."""
    import multiprocessing as mp
    import os
    pb = cv_predict(base_blocks, y, outer_groups, inner_groups, k)
    pf = cv_predict(base_blocks + [extra_block], y, outer_groups, inner_groups, k)
    r2b = r2(y, pb)
    obs = r2(y, pf) - r2b
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(len(y)) for _ in range(n_perm)]
    n_jobs = n_jobs or int(os.environ.get("WSA_THREADS", "16"))
    chunks = [perms[i::n_jobs] for i in range(n_jobs)]
    saved = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({v: "1" for v in saved})
    try:
        with mp.get_context("forkserver").Pool(n_jobs) as pool:
            res = pool.map(_perm_chunk, [(base_blocks, extra_block, y, outer_groups, inner_groups, k, r2b, c) for c in chunks])
    finally:
        for v, val in saved.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
    global POOL_CPU_SECONDS
    worker_cpu = float(sum(c for _, c in res))
    POOL_CPU_SECONDS += worker_cpu
    null = np.asarray([x for r, _ in res for x in r])
    return {"r2_base": r2b, "r2_full": r2(y, pf), "delta_r2": obs,
            "null_q95": float(np.quantile(null, 0.95)), "null_median": float(np.median(null)),
            "p_value": float((1 + (null >= obs).sum()) / (1 + n_perm)), "n_perm": n_perm,
            "pool_worker_cpu_seconds": round(worker_cpu, 1), "pool_workers": n_jobs}


def group_bootstrap_ci(y, p, groups, fn=r2, n=2000, seed=0) -> list[float]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        s = np.concatenate([idx[g] for g in rng.choice(ug, ug.size, replace=True)])
        vals.append(fn(y[s], p[s]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def pca_export(X: np.ndarray, k: int = 16, standardize: bool = True) -> dict:
    """Everything needed to reproduce low-dimensional projections: centring/scaling vectors, loadings, scores."""
    X = np.asarray(X, np.float64)
    mu = X.mean(0); sd = X.std(0) + 1e-12 if standardize else np.ones(X.shape[1])
    Z = (X - mu) / sd
    _, s, vt = np.linalg.svd(Z, full_matrices=False)
    k = min(k, vt.shape[0])
    r = lambda a: np.round(a, 6).tolist()  # noqa: E731
    return {"recipe": "scores = ((X - mean) / scale) @ loadings.T" + ("" if standardize else " (scale = 1)"),
            "mean": r(mu), "scale": r(sd), "loadings": r(vt[:k]), "explained_variance_share": r(s[:k] ** 2 / (s ** 2).sum()),
            "scores": r(Z @ vt[:k].T)}
