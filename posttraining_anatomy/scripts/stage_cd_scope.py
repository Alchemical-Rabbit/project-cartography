"""Stages C/D (+ H/I identity): per-tensor equality classification, coverage and uncertainty (PROTOCOL.md §C, §H, §I).

Writes results/scope_{swift,tc}.json (per tensor), results/scope_summary.json (by component, roster checks, expert-unit
statistics, MTP vs both stock revisions, remaining uncertainty) — the equality / coverage ledger.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import anatomy as A  # noqa: E402
import acquire as Q  # noqa: E402

np = P.np
CLASSES = ("crypto_identical", "full_identical", "full_different", "sampled_identical", "sampled_different", "not_inspected",
           "correspondence_unresolved")
# Kimi's claimed Swift scope (Temperance CHECKPOINT_LINEAGE / CARTOGRAPHY_COMPARATIVE_HANDOFF): GDN in_proj_qkv, in_proj_z,
# out_proj (30 layers) + QSA q/k/v/o_proj (10 layers) = 130 safetensors tensors (100 GGUF tensors after qkv+z fusion).
CLAIM = sorted([A.gdn_prefix(L) + s + ".weight" for L in A.GDN_LAYERS for s in ("in_proj_qkv", "in_proj_z", "out_proj")] +
               [f"model.language_model.layers.{L}.self_attn.{s}.weight" for L in A.QSA_LAYERS for s in ("q_proj", "k_proj", "v_proj", "o_proj")])


def comp_key(c: dict) -> str:
    return c["component"] if not c["mtp"] else "mtp:" + str(c["sub"])


def full_compare(d: str, name: str) -> dict:
    t = P.tensor_loc("stock_local", name)
    if t["dtype"] != "BF16":
        dt = {"F32": np.float32, "I64": np.int64}[t["dtype"]]
        a = np.frombuffer(Q.deriv_raw(d, name), dt)
        b = np.frombuffer(P.stock_bytes(name), dt)
        return {"elements": int(a.size), "differ": int((a != b).sum()), "dtype": t["dtype"]}
    dv, sv = Q.deriv_u16(d, name).reshape(-1), P.stock_raw(name).reshape(-1)
    out = {"elements": int(dv.size)}
    step = 1 << 26
    n = sz = 0
    for i in range(0, dv.size, step):
        x, y = dv[i:i + step], sv[i:i + step]
        m = x != y
        n += int(m.sum())
        sz += int((((x | 0x8000) == 0x8000) & ((y | 0x8000) == 0x8000) & m).sum())
    out.update({"differ": n, "signed_zero_only": sz})
    return out


def expert_units(d: str, name: str) -> dict:
    """Per (expert, projection) unit: inspected elements and differing elements over all directly fetched windows,
    plus metadata-proven bytes."""
    td = P.tensor_loc(d, name)
    E = td["shape"][0]
    per = td["bytes"] // E
    halves = 2 if "gate_up" in name else 1
    ub = per // halves
    units = defaultdict(lambda: {"inspected_elements": 0, "differ": 0, "proven_bytes": 0, "bytes": ub})
    for path, a, b, _ in Q._ledger_payload(d).get(name, []):
        lo, hi = max(a, td["start"]), min(b, td["end"])
        if hi <= lo:
            continue
        data = P._local_path(d, path, (a, b - 1)).read_bytes()
        x = lo
        while x < hi:
            rel = x - td["start"]
            u = rel // ub
            y = min(hi, td["start"] + (u + 1) * ub)
            c = Q.compare_block(d, name, x, y, data[x - a: y - a])
            k = (int(u // halves), int(u % halves))
            units[k]["inspected_elements"] += c["elements"]
            units[k]["differ"] += c["differ"]
            x = y
    r = Q.idmap(d)[name]
    proven = Q.subtract([(r["d_start"], r["d_start"] + r["bytes"])], r["gaps"])
    for a, b in proven:
        x = a
        while x < b:
            rel = x - td["start"]
            u = rel // ub
            y = min(b, td["start"] + (u + 1) * ub)
            units[(int(u // halves), int(u % halves))]["proven_bytes"] += y - x
            x = y
    for u in range(E * halves):
        units[(u // halves, u % halves)]
    return units


def classify_tensor(d: str, name: str) -> dict:
    c = A.classify(name)
    cv = Q.coverage(d, name)
    row = {"name": name, "component": comp_key(c), "family": c["family"], "layer": c["layer"], "mtp": c["mtp"],
           "bytes": cv["bytes"], "proven_bytes": cv["proven"], "fetched_bytes": cv["fetched"], "unknown_bytes": cv["unknown"],
           "method": Q.idmap(d)[name]["meta_method"]}
    if cv["unknown"] == 0:
        if cv["fetched"] == 0 or cv["proven"] == cv["bytes"]:
            row["class"] = "crypto_identical"
            row["differ"] = 0
        else:
            f = full_compare(d, name)
            row.update(f)
            row["class"] = "full_different" if f["differ"] else "full_identical"
    else:
        s = Q.sampled_compare(d, name)
        row.update({"inspected_elements": s["elements"], "differ": s["differ"]})
        if s["differ"]:
            row["class"] = "sampled_different"
        elif cv["proven"] or s["elements"]:
            row["class"] = "sampled_identical"
        else:
            row["class"] = "not_inspected"
    row["known_fraction"] = (cv["bytes"] - cv["unknown"]) / cv["bytes"]
    if c["mtp"] and row.get("differ"):
        vs = Q.old_stock_compare(d, name)
        row["vs_stock_849378c8"] = vs
        if vs["elements"] and vs["differ"] == 0:
            complete = vs["uncovered_bytes"] == 0 and 2 * vs["elements"] >= cv["bytes"]
            row["equals_stock_849378c8"] = "complete" if complete else "sampled"
            row["lineage"] = "stock_revision_difference (identical to pre-update stock 849378c8; export history, not a learned change)"
    return row


def summarize(rows: list) -> dict:
    by = defaultdict(lambda: {"n": 0, "bytes": 0, "unknown_bytes": 0, "proven_bytes": 0, "fetched_bytes": 0, **{k: 0 for k in CLASSES}})
    for r in rows:
        b = by[r["component"]]
        b["n"] += 1
        b[r["class"]] += 1
        for k in ("bytes", "unknown_bytes", "proven_bytes", "fetched_bytes"):
            b[k] += r[k]
    for b in by.values():
        b["known_fraction"] = 1 - b["unknown_bytes"] / b["bytes"]
    return dict(sorted(by.items()))


def main():
    Q.refresh()
    out, units_all = {}, {}
    for d in P.DERIVS:
        names = sorted(P.weight_map("stock_local"))
        rows = [classify_tensor(d, n) for n in names]
        P.write_json(f"scope_{d}.json", {"tensors": rows}, __file__)
        # routed-expert units
        u_rows = []
        for n in names:
            c = A.classify(n)
            if c["component"] == "moe_routed" or (c["mtp"] and c["sub"] == "moe_routed"):
                for (e, h), u in expert_units(d, n).items():
                    proj = ("gate" if h == 0 else "up") if "gate_up" in n else "down"
                    u_rows.append({"name": n, "layer": c["layer"], "mtp": c["mtp"], "expert": e, "proj": proj, **u})
        units_all[d] = u_rows
        cls = {r["name"]: r["class"] for r in rows}
        differing = sorted(r["name"] for r in rows if r["class"] in ("full_different", "sampled_different"))
        claim = {"claimed_n": len(CLAIM), "claimed_classes": {k: sum(1 for n in CLAIM if cls[n] == k) for k in CLASSES},
                 "claimed_not_different": [n for n in CLAIM if cls[n] != "full_different"],
                 "different_outside_claim": [n for n in differing if n not in CLAIM]}
        dec_u = [u for u in u_rows if not u["mtp"]]
        mtp_u = [u for u in u_rows if u["mtp"]]

        def ustats(us):
            insp = [u for u in us if u["inspected_elements"] > 0 or u["proven_bytes"] > 0]
            diff = [u for u in us if u["differ"] > 0]
            fully = [u for u in us if u["proven_bytes"] + 2 * u["inspected_elements"] >= u["bytes"]]
            n0 = len([u for u in insp if u["differ"] == 0])
            return {"units": len(us), "units_with_any_evidence": len(insp), "units_fully_known": len(fully),
                    "units_differing": len(diff), "inspected_or_proven_fraction_of_bytes":
                        sum(min(u["bytes"], u["proven_bytes"] + 2 * u["inspected_elements"]) for u in us) / max(1, sum(u["bytes"] for u in us)),
                    "bound95_fraction_units_with_dense_change_if_none_detected": (1 - 0.05 ** (1 / n0)) if n0 and not diff else None,
                    "differing_units": [(u["name"], u["expert"], u["proj"], u["differ"], u["inspected_elements"]) for u in diff][:200]}
        out[d] = {"by_component": summarize(rows), "class_totals": {k: sum(1 for r in rows if r["class"] == k) for k in CLASSES},
                  "param_totals_by_class": {k: sum(r["bytes"] // 2 for r in rows if r["class"] == k) for k in CLASSES},
                  "kimi_claimed_roster": claim, "n_differing_tensors": len(differing),
                  "routed_expert_units_decoder": ustats(dec_u), "routed_expert_units_mtp": ustats(mtp_u),
                  "mtp_vs_both_stock_revisions": {r["name"]: {"class_vs_pinned": r["class"], "differ_vs_pinned": r.get("differ"),
                                                              **({"vs_849378c8": r["vs_stock_849378c8"]} if "vs_stock_849378c8" in r else {})}
                                                  for r in rows if r["mtp"]},
                  "unknown_bytes_total": sum(r["unknown_bytes"] for r in rows),
                  "unknown_bytes_by_component": {k: v["unknown_bytes"] for k, v in summarize(rows).items() if v["unknown_bytes"]}}
    # shared-set comparison
    s_rows = {r["name"]: r for r in P.read_json("scope_swift.json")["tensors"]}
    t_rows = {r["name"]: r for r in P.read_json("scope_tc.json")["tensors"]}
    diff_s = {n for n, r in s_rows.items() if r["class"] in ("full_different", "sampled_different")}
    diff_t = {n for n, r in t_rows.items() if r["class"] in ("full_different", "sampled_different")}
    out["overlap"] = {"both": sorted(diff_s & diff_t), "swift_only": sorted(diff_s - diff_t), "tc_only": sorted(diff_t - diff_s),
                      "n_both": len(diff_s & diff_t), "n_swift_only": len(diff_s - diff_t), "n_tc_only": len(diff_t - diff_s)}
    P.write_json("scope_summary.json", out, __file__)
    P.write_json("scope_expert_units.json", {d: units_all[d] for d in P.DERIVS}, __file__)
    for d in P.DERIVS:
        print(d, out[d]["class_totals"], "claim:", out[d]["kimi_claimed_roster"]["claimed_classes"],
              "outside:", len(out[d]["kimi_claimed_roster"]["different_outside_claim"]))


if __name__ == "__main__":
    main()
