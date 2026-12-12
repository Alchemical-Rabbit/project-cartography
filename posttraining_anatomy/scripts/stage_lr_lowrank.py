"""§LR (PROTOCOL.md): low-rank feasibility of the released deltas of LoRA-target projections. Geometry only; no adapter is
generated, loaded or executed (truncations are evaluated in memory as matrices and discarded).

Writes results/lowrank.json.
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
RANKS = M.RANKS
N_RAND = 20


def bf16_round(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float64 -> BF16 (via float32; double rounding noted in PROTOCOL §K) returned as float64."""
    f = np.ascontiguousarray(x, np.float32)
    u = f.view(np.uint32)
    r = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return (r.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def lora_param_count(shape, r):
    return r * (shape[0] + shape[1])


def analyse(d, name):
    w0u, w1u = P.stock_raw(name), Q.deriv_u16(d, name)
    W0 = M.f64(w0u)
    D = M.f64(w1u) - W0
    m, n = D.shape
    U, s, Vt = M.svd_cached(d, name, D)
    U0, s0, Vt0 = M.svd_cached("stock", name, W0)
    E = (s ** 2).sum()
    cum = np.cumsum(s ** 2) / E
    rng = np.random.default_rng(int(np.frombuffer(name.encode()[-8:].rjust(8, b"_"), np.uint64)[0] % 2**32))
    rn = np.sqrt((D * D).sum(1)) ** 2
    cn = np.sqrt((D * D).sum(0)) ** 2
    rs, cs = np.sort(rn)[::-1].cumsum() / E, np.sort(cn)[::-1].cumsum() / E
    out = {"shape": [m, n], "energy": float(E)}
    for r in RANKS:
        k = min(r, s.size)
        Qr = [np.linalg.qr(rng.standard_normal((n, r)))[0] for _ in range(N_RAND)]
        Ql = [np.linalg.qr(rng.standard_normal((m, r)))[0] for _ in range(N_RAND)]
        rand_right = np.array([((D @ q_) ** 2).sum() / E for q_ in Qr])
        rand_left = np.array([((q_.T @ D) ** 2).sum() / E for q_ in Ql])
        Ur, Vr = U0[:, :r], Vt0[:r].T
        DV = D @ Vr
        Dr = (U[:, :k] * s[:k]) @ Vt[:k]
        merged = bf16_round(W0 + Dr) - W0
        pm = lora_param_count((m, n), r)
        out[f"r{r}"] = {"optimal_energy": float(cum[k - 1]), "truncation_error": float(1 - cum[k - 1]),
                        "random_right_subspace_mean": float(rand_right.mean()), "random_right_subspace_max": float(rand_right.max()),
                        "random_left_subspace_mean": float(rand_left.mean()), "random_left_subspace_max": float(rand_left.max()),
                        "random_expectation_right": r / n, "random_expectation_left": r / m,
                        "w0_right_subspace": float((DV ** 2).sum() / E), "w0_left_subspace": float(((Ur.T @ D) ** 2).sum() / E),
                        "w0_two_sided": float(((Ur.T @ DV) ** 2).sum() / E),
                        "top_r_rows": float(rs[r - 1]), "top_r_cols": float(cs[r - 1]),
                        "param_matched_rows": {"rows": int(min(m, pm // n)), "energy": float(rs[min(m, pm // n) - 1])},
                        "param_matched_cols": {"cols": int(min(n, pm // m)), "energy": float(cs[min(n, pm // m) - 1])},
                        "merge_floor_rel_error": float(((merged - D) ** 2).sum() / E),
                        "merged_changed_fraction": float((merged != 0).mean()), "lora_params": int(pm)}
    out["spectrum"] = M.spectrum_stats(s)
    return out


def main():
    t0 = time.time()
    res = {}
    for d in P.DERIVS:
        scope = {r["name"]: r for r in P.read_json(f"scope_{d}.json")["tensors"]}
        rows = {}
        for name, r in sorted(scope.items()):
            c = A.classify(name)
            if c["component"] in A.LORA_TARGETS and not c["mtp"] and r["class"] == "full_different":
                rows[name] = {"component": c["component"], "layer": c["layer"], **analyse(d, name)}
                print(d, name, f"{time.time() - t0:.0f}s", flush=True)
        agg = {}
        for r in RANKS:
            E = sum(v["energy"] for v in rows.values())
            agg[f"r{r}"] = {"param_weighted_energy_captured": sum(v["energy"] * v[f"r{r}"]["optimal_energy"] for v in rows.values()) / E if E else None,
                            "median_tensor_energy_captured": float(np.median([v[f"r{r}"]["optimal_energy"] for v in rows.values()])) if rows else None,
                            "median_merge_floor": float(np.median([v[f"r{r}"]["merge_floor_rel_error"] for v in rows.values()])) if rows else None,
                            "lora_params_all_targets_changed": int(sum(v[f"r{r}"]["lora_params"] for v in rows.values()))}
        by = {}
        for comp in sorted({v["component"] for v in rows.values()}):
            vs = [v for v in rows.values() if v["component"] == comp]
            by[comp] = {f"r{r}": float(np.median([v[f"r{r}"]["optimal_energy"] for v in vs])) for r in RANKS}
            by[comp]["median_stable_rank"] = float(np.median([v["spectrum"]["stable_rank"] for v in vs]))
            by[comp]["median_r90"] = float(np.median([v["spectrum"]["r90"] for v in vs]))
        res[d] = {"tensors": rows, "aggregate": agg, "by_component_median": by}
    full16 = sum(lora_param_count(P.tensor_loc("stock_local", n)["shape"], 16) for n in P.weight_map("stock_local")
                 if A.classify(n)["component"] in A.LORA_TARGETS and not A.classify(n)["mtp"])
    res["rank16_param_count_all_seven_target_types"] = int(full16)
    res["kimi_rank16_param_count"] = 14254080
    res["note"] = "Geometric compatibility only. Low rank is not evidence of LoRA training; high rank is not evidence against it after merging/rounding."
    P.write_json("lowrank.json", res, __file__)


if __name__ == "__main__":
    main()
