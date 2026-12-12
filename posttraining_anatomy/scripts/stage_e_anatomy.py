"""Stage E (PROTOCOL.md §E): delta anatomy of every fully known, changed tensor; GDN per-head deltas; §M concentration atlas.

Writes results/delta_atlas_{swift,tc}.json, results/gdn_head_deltas.json, results/concentration_atlas.json.
"""
from __future__ import annotations

import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import anatomy as A  # noqa: E402
import acquire as Q  # noqa: E402
import metrics as M  # noqa: E402

np = P.np
GDN_SLICES = {"q": (0, 2048), "k": (2048, 4096), "v": (4096, 8192)}


def tensor_pair(d: str, name: str):
    return P.stock_raw(name), Q.deriv_u16(d, name)


def gdn_heads(d: str, L: int) -> list:
    """Per value head (GGUF j) and key head: delta norms of q_g, k_g, v_h, z_h, out_proj column block, plus relative."""
    pre = A.gdn_prefix(L)
    s_qkv, d_qkv = tensor_pair(d, pre + "in_proj_qkv.weight")
    s_z, d_z = tensor_pair(d, pre + "in_proj_z.weight")
    s_o, d_o = tensor_pair(d, pre + "out_proj.weight")

    def blk(u0, u1, rows=None, cols=None):
        a, b = M.f64(u0[rows] if rows is not None else u0[:, cols]), M.f64(u1[rows] if rows is not None else u1[:, cols])
        dd = b - a
        return float(np.sqrt((dd * dd).sum())), float(np.sqrt((a * a).sum())), int((u0[rows] != u1[rows]).sum() if rows is not None else (u0[:, cols] != u1[:, cols]).sum())
    out = []
    for j in range(A.NV):
        h = A.hf_value_head(j)
        g = h // 2
        rq, rk = slice(g * A.HD, (g + 1) * A.HD), slice(2048 + g * A.HD, 2048 + (g + 1) * A.HD)
        rv, rz = slice(4096 + h * A.HD, 4096 + (h + 1) * A.HD), slice(h * A.HD, (h + 1) * A.HD)
        co = slice(h * A.HD, (h + 1) * A.HD)
        row = {"layer": L, "value_head_gguf": j, "value_head_hf": h, "key_head": g, "unit_id": f"qwen4.blk.{L}.gdn.vhead.{j}"}
        for role, (u0, u1, r, c) in {"q": (s_qkv, d_qkv, rq, None), "k": (s_qkv, d_qkv, rk, None), "v": (s_qkv, d_qkv, rv, None),
                                     "z": (s_z, d_z, rz, None), "out": (s_o, d_o, None, co)}.items():
            nd, n0, nc = blk(u0, u1, rows=r, cols=c)
            row[f"fro_delta_{role}"] = nd
            row[f"fro_w0_{role}"] = n0
            row[f"rel_{role}"] = nd / n0 if n0 else None
            row[f"changed_{role}"] = nc
        out.append(row)
    return out


def main():
    t0 = time.time()
    scope = {d: {r["name"]: r for r in P.read_json(f"scope_{d}.json")["tensors"]} for d in P.DERIVS}
    atlas, lineage = {}, {d: [] for d in P.DERIVS}
    for d in P.DERIVS:
        rows = {}
        for name, r in sorted(scope[d].items()):
            if r["class"] != "full_different" or P.tensor_loc("stock_local", name)["dtype"] != "BF16":
                continue
            if r.get("equals_stock_849378c8"):           # PROTOCOL §K: stock-revision difference, not a learned delta
                lineage[d].append(name)
                continue
            c = A.classify(name)
            w0u, w1u = tensor_pair(d, name)
            if w0u.ndim == 3 and w0u.shape[1] != 1:                    # packed routed experts: per expert x projection
                per = []
                for e in range(w0u.shape[0]):
                    parts = [("gate", slice(0, w0u.shape[1] // 2)), ("up", slice(w0u.shape[1] // 2, None))] if "gate_up" in name else [("down", slice(None))]
                    for pj, sl in parts:
                        a, b = w0u[e, sl], w1u[e, sl]
                        if (a != b).any():
                            per.append({"expert": e, "proj": pj, **M.delta_metrics(name, a, b, tag=None, spectral=True)})
                rows[name] = {"component": r["component"], "layer": c["layer"], "packed_experts": True, "n_units_changed": len(per),
                              "tensor": M.delta_metrics(name, w0u, w1u, spectral=False), "units": per}
                continue
            lora = c["component"] in A.LORA_TARGETS and not c["mtp"]
            m = M.delta_metrics(name, w0u, w1u, tag=d, spectral=True, w0_svd_tag="stock" if lora else None)
            rows[name] = {"component": r["component"], "layer": c["layer"], **m}
            if c["component"] == "gdn_qkv" and not c["mtp"]:
                rows[name]["slices"] = {k: M.delta_metrics(name + f"#{k}", w0u[a:b], w1u[a:b], tag=d, spectral=True)
                                        for k, (a, b) in GDN_SLICES.items()}
            print(d, name, f"{time.time() - t0:.0f}s", flush=True)
        atlas[d] = rows
        P.write_json(f"delta_atlas_{d}.json", {"tensors": rows, "excluded_stock_revision_differences": lineage[d]}, __file__)
    heads = {}
    for d in P.DERIVS:
        if all(scope[d][A.gdn_prefix(L) + s + ".weight"]["class"] in ("full_different", "full_identical", "crypto_identical")
               for L in A.GDN_LAYERS for s in ("in_proj_qkv", "in_proj_z", "out_proj")):
            heads[d] = [h for L in A.GDN_LAYERS for h in gdn_heads(d, L)]
    P.write_json("gdn_head_deltas.json", heads, __file__)
    concentration(scope, atlas, heads)


def hhi(shares):
    s = np.asarray([x for x in shares if x > 0], np.float64)
    s = s / s.sum() if s.sum() else s
    return float((s ** 2).sum()) if s.size else None


def concentration(scope, atlas, heads):
    """§M: four separate views; never a combined importance score."""
    out = {}
    for d in P.DERIVS:
        comp = defaultdict(lambda: {"n_tensors": 0, "params": 0, "params_changed_known": 0, "energy": 0.0, "w0_energy": 0.0,
                                    "rel_fro": [], "max_abs_delta": 0.0, "n_full_different": 0, "n_sampled_different": 0, "n_unknown_class": 0})
        layer_energy = defaultdict(float)
        for name, r in scope[d].items():
            c = comp[r["component"]]
            c["n_tensors"] += 1
            c["params"] += r["bytes"] // 2
            if r.get("equals_stock_849378c8"):
                c["n_stock_revision_difference"] = c.get("n_stock_revision_difference", 0) + 1
                continue
            if r["class"] == "full_different":
                c["n_full_different"] += 1
                a = atlas[d].get(name)
                if a is None:
                    continue
                t = a.get("tensor", a)
                c["params_changed_known"] += t.get("changed", 0)
                c["energy"] += t.get("fro_delta", 0) ** 2
                c["w0_energy"] += t.get("fro_w0", 0) ** 2
                if t.get("rel_fro") is not None:
                    c["rel_fro"].append(t["rel_fro"])
                c["max_abs_delta"] = max(c["max_abs_delta"], t.get("max_abs_delta", 0))
                if r["layer"] is not None:
                    layer_energy[("mtp" if r["mtp"] else int(r["layer"]))] += t.get("fro_delta", 0) ** 2
            elif r["class"] == "sampled_different":
                c["n_sampled_different"] += 1
            elif r["class"] in ("sampled_identical", "not_inspected"):
                c["n_unknown_class"] += 1
        tot_e = sum(c["energy"] for c in comp.values())
        tot_p = sum(c["params"] for c in comp.values())
        view = {}
        for k, c in sorted(comp.items()):
            view[k] = {"params": c["params"], "param_share": c["params"] / tot_p, "n_tensors": c["n_tensors"],
                       "n_full_different_learned": c["n_full_different"], "n_sampled_different": c["n_sampled_different"],
                       "n_stock_revision_difference": c.get("n_stock_revision_difference", 0),
                       "n_incompletely_known_no_difference_found": c["n_unknown_class"],
                       "changed_elements_measured": c["params_changed_known"],
                       "energy": c["energy"], "energy_share_of_measured": c["energy"] / tot_e if tot_e else None,
                       "energy_per_parameter": c["energy"] / c["params"] if c["params"] else None,
                       "param_weighted_rel_fro": float(np.sqrt(c["energy"] / c["w0_energy"])) if c["w0_energy"] else None,
                       "median_rel_fro": float(np.median(c["rel_fro"])) if c["rel_fro"] else None,
                       "max_rel_fro": float(np.max(c["rel_fro"])) if c["rel_fro"] else None,
                       "max_abs_delta": c["max_abs_delta"]}
        le = {str(k): v for k, v in sorted(layer_energy.items(), key=lambda kv: (isinstance(kv[0], str), kv[0]))}
        o = {"by_component": view, "measured_total_energy": tot_e,
             "hhi_components_energy": hhi([v["energy"] for v in view.values()]),
             "effective_n_components_energy": (1 / hhi([v["energy"] for v in view.values()])) if tot_e else None,
             "gini_components_energy": M.gini([v["energy"] for v in view.values()]),
             "layer_energy": le, "hhi_layers": hhi(list(le.values())) if le else None,
             "effective_n_layers": (1 / hhi(list(le.values()))) if le else None,
             "views": {"parameter_count": sorted(view, key=lambda k: -view[k]["params"])[:10],
                       "update_energy": sorted((k for k in view if view[k]["energy"]), key=lambda k: -view[k]["energy"])[:10],
                       "typical_relative_displacement": sorted((k for k in view if view[k]["median_rel_fro"]), key=lambda k: -view[k]["median_rel_fro"])[:10],
                       "max_outlier_displacement": sorted((k for k in view if view[k]["max_abs_delta"]), key=lambda k: -view[k]["max_abs_delta"])[:10]}}
        if d in heads:
            H = heads[d]
            for role in ("q", "k", "v", "z", "out"):
                x = np.array([h[f"fro_delta_{role}"] for h in H])
                o[f"gdn_head_variation_{role}"] = {"cv": float(x.std() / x.mean()) if x.mean() else None, "gini": M.gini(x),
                                                   "max_over_median": float(x.max() / np.median(x)) if np.median(x) else None}
        out[d] = o
    P.write_json("concentration_atlas.json", out, __file__)


if __name__ == "__main__":
    main()
