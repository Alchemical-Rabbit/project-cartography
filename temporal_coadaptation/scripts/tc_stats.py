"""Statistics for Cartography IV (PROTOCOL.md §1, §H): conditional nulls, layer bootstrap, pair CV, frozen ridge.

Reuses Cartography III's fitting toolkit unchanged (features.cv_predict / fit_predict / Block / _ridge_fit).
Nulls:
  N1  added-block rows permuted across all units (Cartography III)              -> null="N1"
  N2  added-block rows permuted within layer, full refit (registered here)      -> null="N2"
  N3  targets permuted within layer, full refit; statistic = pooled within-layer Spearman
  N4  frozen predictions, targets permuted within layer (no refit)
Permutation refits run in a forkserver pool of single-threaded workers (WSA_THREADS); their CPU is added to
features.POOL_CPU_SECONDS so that every result's resource record includes it.
"""
from __future__ import annotations

import os
import time

import numpy as np
from scipy import stats as sst

import tc_common as T  # noqa: F401  (policy + paths before numpy-heavy imports)
import features as F

R2, SPEAR = F.r2, F.spearman


# ---------------------------------------------------------------- basic statistics
def center_by(x, groups):
    x = np.asarray(x, np.float64)
    out = x.copy()
    for g in np.unique(groups):
        m = groups == g
        out[m] = x[m] - x[m].mean()
    return out


def within_spearman(y, p, layer) -> float:
    """Pooled Spearman of per-layer-centred target and prediction."""
    return SPEAR(center_by(y, layer), center_by(p, layer))


def within_spearman_median(y, p, layer) -> float:
    return float(np.median([SPEAR(y[layer == L], p[layer == L]) for L in np.unique(layer)]))


def summary(y, p, layer) -> dict:
    return {"r2": R2(y, p), "spearman": SPEAR(y, p), "within_layer_spearman_pooled": within_spearman(y, p, layer),
            "within_layer_spearman_median": within_spearman_median(y, p, layer),
            "r2_ci95_layer_bootstrap": boot(y, [p], layer, lambda yy, pp: R2(yy, pp[0])),
            "within_spearman_ci95_layer_bootstrap": boot(y, [p], layer, lambda yy, pp, ll: within_spearman(yy, pp[0], ll),
                                                         pass_layer=True)}


def boot(y, preds: list, layer, fn, n: int = 2000, seed: int = 0, pass_layer: bool = False) -> list[float]:
    """Layer bootstrap (whole layers resampled; duplicated layers get distinct labels)."""
    rng = np.random.default_rng(seed)
    ug = np.unique(layer)
    idx = {g: np.where(layer == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, ug.size, replace=True)
        s = np.concatenate([idx[g] for g in pick])
        if pass_layer:
            lab = np.concatenate([np.full(idx[g].size, k) for k, g in enumerate(pick)])
            vals.append(fn(y[s], [p[s] for p in preds], lab))
        else:
            vals.append(fn(y[s], [p[s] for p in preds]))
    return [float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))]


def paired_delta(y, p_base, p_full, layer, stat: str = "r2") -> dict:
    if stat == "r2":
        f = lambda yy, pp: R2(yy, pp[1]) - R2(yy, pp[0])  # noqa: E731
        point = R2(y, p_full) - R2(y, p_base)
        ci = boot(y, [p_base, p_full], layer, f)
    else:
        f = lambda yy, pp, ll: within_spearman(yy, pp[1], ll) - within_spearman(yy, pp[0], ll)  # noqa: E731
        point = within_spearman(y, p_full, layer) - within_spearman(y, p_base, layer)
        ci = boot(y, [p_base, p_full], layer, f, pass_layer=True)
    return {"point": float(point), "ci95_layer_bootstrap": ci}


def holm(p: dict) -> dict:
    keys = sorted(p, key=p.get)
    m, run, out = len(keys), 0.0, {}
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * p[k]))
        out[k] = run
    return out


def pfmt(obs_ge: int, n: int) -> dict:
    p = (1 + obs_ge) / (1 + n)
    return {"p_value": float(p), "n_perm": n, "at_permutation_floor": bool(obs_ge == 0)}


def within_perms(layer, n, seed):
    rng = np.random.default_rng(seed)
    idx = {g: np.where(layer == g)[0] for g in np.unique(layer)}
    out = []
    for _ in range(n):
        p = np.arange(layer.size)
        for g, ii in idx.items():
            p[ii] = ii[rng.permutation(ii.size)]
        out.append(p)
    return out


# ---------------------------------------------------------------- pooled permutation runner
def _worker(args):
    t0 = time.process_time()
    kind, payload, perms = args
    out = []
    for perm in perms:
        if kind == "inc":
            base, extra, y, outer, inner, r2b = payload
            pp = F.cv_predict(base + [extra[perm]], y, outer, inner)
            out.append(R2(y, pp) - r2b)
        elif kind == "assoc":
            blocks, y, outer, inner = payload
            yp = y[perm]
            out.append(within_spearman(yp, F.cv_predict(blocks, yp, outer, inner), inner))
        elif kind == "pair":
            blocks, dy, layer = payload
            pb = [B[perm] for B in blocks]
            out.append(SPEAR(dy, pair_cv(pb, dy, layer)))
    return out, time.process_time() - t0


def _pool_run(kind, payload, perms) -> np.ndarray:
    import multiprocessing as mp
    n_jobs = int(os.environ.get("WSA_THREADS", "16"))
    chunks = [perms[i::n_jobs] for i in range(n_jobs)]
    saved = {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
    os.environ.update({v: "1" for v in saved})
    try:
        with mp.get_context("forkserver").Pool(n_jobs) as pool:
            res = pool.map(_worker, [(kind, payload, c) for c in chunks if c])
    finally:
        for v, val in saved.items():
            if val is None:
                os.environ.pop(v, None)
            else:
                os.environ[v] = val
    F.POOL_CPU_SECONDS += float(sum(c for _, c in res))
    return np.asarray([x for r, _ in res for x in r])


def inc_test(base, extra, y, outer, layer, null: str = "N2", n_perm: int = 500, seed: int = 0) -> dict:
    """Increment R2(base + extra) - R2(base) with N1 (all units) or N2 (within layer) permutation of extra rows."""
    pb = F.cv_predict(base, y, outer, layer)
    pf = F.cv_predict(base + [extra], y, outer, layer)
    r2b = R2(y, pb)
    obs = R2(y, pf) - r2b
    if null == "N2":
        perms = within_perms(layer, n_perm, seed)
    else:
        rng = np.random.default_rng(seed)
        perms = [rng.permutation(y.size) for _ in range(n_perm)]
    nul = _pool_run("inc", (base, extra, y, outer, layer, r2b), perms)
    return {"null": null, "r2_base": r2b, "r2_full": R2(y, pf), "delta_r2": float(obs),
            "delta_r2_ci95_layer_bootstrap": paired_delta(y, pb, pf, layer)["ci95_layer_bootstrap"],
            "null_median": float(np.median(nul)), "null_q95": float(np.quantile(nul, 0.95)),
            **pfmt(int((nul >= obs).sum()), n_perm)}


def assoc_test(blocks, y, outer, layer, n_perm: int = 500, seed: int = 0) -> dict:
    """N3: within-layer association of held-layer CV predictions (targets permuted within layer, full refit)."""
    p = F.cv_predict(blocks, y, outer, layer)
    obs = within_spearman(y, p, layer)
    nul = _pool_run("assoc", (blocks, y, outer, layer), within_perms(layer, n_perm, seed))
    return {"statistic": "pooled within-layer Spearman (N3)", "observed": float(obs),
            "null_median": float(np.median(nul)), "null_q95": float(np.quantile(nul, 0.95)),
            **pfmt(int((nul >= obs).sum()), n_perm), **summary(y, p, layer)}, p


def frozen_assoc(y, p, layer, n_perm: int = 10000, seed: int = 0) -> dict:
    """N4: frozen predictions; targets permuted within layer."""
    obs = within_spearman(y, p, layer)
    pc = center_by(p, layer)
    rng = np.random.default_rng(seed)
    idx = {g: np.where(layer == g)[0] for g in np.unique(layer)}
    yc = center_by(y, layer)
    nul = np.empty(n_perm)
    for b in range(n_perm):
        yp = yc.copy()
        for ii in idx.values():
            yp[ii] = yc[ii][rng.permutation(ii.size)]
        nul[b] = SPEAR(yp, pc)
    return {"statistic": "pooled within-layer Spearman (N4, frozen)", "observed": float(obs),
            "null_median": float(np.median(nul)), "null_q95": float(np.quantile(nul, 0.95)),
            **pfmt(int((nul >= obs).sum()), n_perm)}


# ---------------------------------------------------------------- Stage B pair model
def pair_cv(blocks, dy, layer) -> np.ndarray:
    """Antisymmetric held-layer CV on within-pair differences: training rows enter as (D, dy) and (-D, -dy)."""
    outer = layer % 5
    pred = np.full(dy.shape, np.nan)
    with F.threadpool_limits(1):
        for g in np.unique(outer):
            tr, te = np.where(outer != g)[0], np.where(outer == g)[0]
            Btr = [np.vstack([B[tr], -B[tr]]) for B in blocks]
            ytr = np.concatenate([dy[tr], -dy[tr]])
            gtr = np.concatenate([layer[tr], layer[tr]])
            allB = [np.vstack([b, B[te]]) for b, B in zip(Btr, blocks)]
            ally = np.concatenate([ytr, np.zeros(te.size)])
            allg = np.concatenate([gtr, np.full(te.size, -1)])
            p = F.fit_predict(allB, ally, np.arange(ytr.size), np.arange(ytr.size, ytr.size + te.size), allg)
            pred[te] = p
    return pred


def pair_test(blocks, dy, layer, n_perm: int = 500, seed: int = 0) -> dict:
    p = pair_cv(blocks, dy, layer)
    obs = SPEAR(dy, p)
    nul = _pool_run("pair", (blocks, dy, layer), within_perms(layer, n_perm, seed))
    return {"statistic": "out-of-fold Spearman(pred dy, dy) over pairs", "observed": float(obs),
            "pearson": float(np.corrcoef(dy, p)[0, 1]), "r2_vs_zero": float(1 - ((dy - p) ** 2).sum() / (dy ** 2).sum()),
            "sign_agreement": float(np.mean(np.sign(p) == np.sign(dy))),
            "spearman_ci95_layer_bootstrap": boot(dy, [p], layer, lambda yy, pp: SPEAR(yy, pp[0])),
            "null_median": float(np.median(nul)), "null_q95": float(np.quantile(nul, 0.95)),
            **pfmt(int((nul >= obs).sum()), n_perm)}, p


# ---------------------------------------------------------------- frozen ridge (Stage F)
class FrozenRidge:
    """Cartography III fit_predict, split into fit (train-only standardize/PCA, alpha by inner grouped CV) and apply."""

    def fit(self, blocks, y, groups, k: int = 16):
        n = y.size
        idx = np.arange(n)
        # alpha selection: identical to features.fit_predict's inner loop (train = all rows)
        g = groups
        ug = np.unique(g)
        sse = np.zeros(len(F.ALPHAS))
        folds = np.array_split(np.random.default_rng(0).permutation(ug), min(5, ug.size))
        with F.threadpool_limits(1):
            for fg in folds:
                te = np.isin(g, fg)
                Ztr, Zte = F._design([B[~te] for B in blocks], [B[te] for B in blocks], k)
                for ia, a in enumerate(F.ALPHAS):
                    beta, ym = F._ridge_fit(Ztr, y[~te], a)
                    sse[ia] += float(((Zte @ beta + ym - y[te]) ** 2).sum())
            self.alpha = F.ALPHAS[int(np.argmin(sse))]
            self.blocks = [F.Block(k).fit(B) for B in blocks]
            Z = np.hstack([b.transform(B) for b, B in zip(self.blocks, blocks)])
            self.beta, self.ym = F._ridge_fit(Z, y, self.alpha)
        self.n_train = int(idx.size)
        return self

    def predict(self, blocks):
        Z = np.hstack([b.transform(B) for b, B in zip(self.blocks, blocks)])
        return Z @ self.beta + self.ym

    def arrays(self, prefix: str) -> dict:
        out = {f"{prefix}/alpha": np.array(self.alpha), f"{prefix}/beta": self.beta, f"{prefix}/intercept": np.array(self.ym)}
        for i, b in enumerate(self.blocks):
            out.update({f"{prefix}/block{i}/mean": b.mu, f"{prefix}/block{i}/scale": b.sd,
                        f"{prefix}/block{i}/components": b.V, f"{prefix}/block{i}/score_scale": b.zsd})
        return out


def wilcoxon_over_layers(vals) -> dict:
    vals = np.asarray(vals, np.float64)
    w = sst.wilcoxon(vals)
    pos = int((vals > 0).sum())
    return {"n_layers": int(vals.size), "mean": float(vals.mean()), "median": float(np.median(vals)),
            "wilcoxon_p": float(w.pvalue), "n_positive": pos,
            "sign_test_p": float(sst.binomtest(pos, vals.size, 0.5).pvalue)}
