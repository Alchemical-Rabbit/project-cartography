"""Frozen acquisition roster (PROTOCOL.md §ACQ), built from metadata only (identity maps), before any payload read.

Phases (each lists derivative byte ranges in absolute file coordinates; Xet/SHA-proven bytes are never re-read):
  V   validation windows: 64 KiB windows inside Xet-proven tensor bytes, stratified by identity rule (A/B, C, alternative
      plan) and file; compared with local stock bytes. Any mismatch withdraws Xet identity (stop rule).
  P   pilot detection sample: 4 KiB blocks at SHA-256-seeded positions inside unproven bytes of routed experts (one block per
      expert x projection unit: gate rows, up rows, down), Engram table parts (64 per part), embed/readout (256 each) and
      vision tensors (up to 4 each; whole gap if <= 64 KiB).
  F1  full: QSA q/k/v/o_proj and GDN in_proj_qkv/in_proj_z/out_proj (the 130-tensor roster), both derivatives.
  F2  full: GDN in_proj_a/b, A_log, dt_bias, conv1d, norm (30 layers), both.
  F3  full: every other non-routed-expert, non-Engram-table, non-vision, non-embedding/readout tensor with unproven bytes.
  F4  full: embed_tokens, lm_head.
  F5  adaptive (decided after P under §ACQ rules): routed experts / Engram parts with a differing pilot block.
  F6  full: vision unproven bytes (administrative).
  F7  densified routed-expert sample (64 KiB blocks, round-robin over unproven expert units) with the residual budget.
Writes results/acquisition_plan.json (roster + projected bytes) and its SHA-256.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import identity_map as IM  # noqa: E402
import xet_identity as X  # noqa: E402

BLK = 4096
WIN = 65536
F3_COMPONENTS = {"qsa_qk_norm", "qsa_indexer", "moe_router", "moe_shared", "moe_shared_gate", "hc_read_norm", "hc_mix",
                 "hc_inject", "hc_final", "engram_meta", "engram_proj", "engram_conv", "engram_norm"}
F1_COMPONENTS = {"qsa_q", "qsa_k", "qsa_v", "qsa_o", "gdn_qkv", "gdn_z", "gdn_out"}
F2_COMPONENTS = {"gdn_ab", "gdn_decay", "gdn_conv", "gdn_norm"}


def h64(*parts) -> int:
    return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")


def pick(gaps: list, a: int, b: int, size: int, seed: tuple) -> tuple[int, int] | None:
    """A size-byte block (2-byte aligned) inside the intersection of gaps with [a, b); None if no room."""
    segs = [(max(x, a), min(y, b)) for x, y in gaps if min(y, b) - max(x, a) >= 2]
    if not segs:
        return None
    tot = sum(y - x for x, y in segs)
    if tot <= size:
        x, y = segs[0]
        return (x, min(y, x + size))
    r = h64(*seed) % (tot - size + 1)
    for x, y in segs:
        if y - x >= size and r <= y - x - size:
            s = x + (r & ~1)
            return (s, s + size)
        r -= max(0, y - x - size + 1)
    x, y = max(segs, key=lambda s: s[1] - s[0])
    s = x + ((y - x - min(size, y - x)) // 2 & ~1)
    return (s, s + min(size, y - x))


def gap_bytes(r: dict) -> int:
    return sum(b - a for a, b in r["gaps"])


def roster(d: str) -> dict:
    m = IM.load(d)
    out = {k: [] for k in ("P", "F1", "F2", "F3", "F4", "F6", "F7_units")}
    for r in m["tensors"]:
        g = r["gaps"]
        if not g:
            continue
        comp = r["component"] if not r["mtp"] else r["sub"]
        name, f = r["name"], r["d_file"]
        base = {"name": name, "file": f, "component": r["component"], "mtp": r["mtp"]}
        if r["component"] == "moe_routed" or (r["mtp"] and r["sub"] == "moe_routed"):
            E = r["shape"][0]
            per = r["bytes"] // E
            halves = 2 if "gate_up" in name else 1
            for e in range(E):
                for hv in range(halves):
                    a = r["d_start"] + e * per + hv * per // halves
                    b = a + per // halves
                    blk = pick(g, a, b, BLK, (d, name, e, hv, "P"))
                    if blk:
                        unit = {"expert": e, "proj": ("gate" if hv == 0 else "up") if halves == 2 else "down"}
                        out["P"].append({**base, **unit, "range": blk})
                        unproven = sum(min(y, b) - max(x, a) for x, y in g if min(y, b) > max(x, a))
                        out["F7_units"].append({**base, **unit, "span": [a, b], "unproven_bytes": unproven})
        elif r["component"] == "engram_table":
            for k in range(64):
                blk = pick(g, r["d_start"], r["d_start"] + r["bytes"], BLK, (d, name, k, "P"))
                out["P"].append({**base, "k": k, "range": blk})
        elif r["component"] in ("embed", "readout"):
            for k in range(256):
                blk = pick(g, r["d_start"], r["d_start"] + r["bytes"], BLK, (d, name, k, "P"))
                out["P"].append({**base, "k": k, "range": blk})
            out["F4"].append({**base, "gaps": g, "bytes": gap_bytes(r)})
        elif r["component"] == "vision":
            if gap_bytes(r) <= WIN:
                out["P"].append({**base, "k": 0, "ranges": g})
            else:
                for k in range(4):
                    blk = pick(g, r["d_start"], r["d_start"] + r["bytes"], BLK, (d, name, k, "P"))
                    out["P"].append({**base, "k": k, "range": blk})
            out["F6"].append({**base, "gaps": g, "bytes": gap_bytes(r)})
        elif comp in F1_COMPONENTS and not r["mtp"]:
            out["F1"].append({**base, "gaps": g, "bytes": gap_bytes(r)})
        elif comp in F2_COMPONENTS and not r["mtp"]:
            out["F2"].append({**base, "gaps": g, "bytes": gap_bytes(r)})
        else:
            out["F3"].append({**base, "gaps": g, "bytes": gap_bytes(r)})
    # dedupe pilot blocks and drop Nones
    seen, P_ = set(), []
    for x in out["P"]:
        rngs = x.get("ranges") or ([x["range"]] if x.get("range") else [])
        for a, b in rngs:
            if (a, b) not in seen:
                seen.add((a, b))
                P_.append({**{k: v for k, v in x.items() if k not in ("range", "ranges")}, "range": [a, b]})
    out["P"] = P_
    return out


def validation(d: str, n_per_rule: int = 16) -> list[dict]:
    """64 KiB windows inside Xet-proven tensor bytes, per rule (A/B on the stock plan, C on the stock plan, alternative plans)."""
    m = IM.load(d)
    tensors = [r for r in m["tensors"] if r["meta_method"] == "xet_chunk_identity" and r["proven_bytes"] > 0]
    pairs = sorted({(r["d_file"], r["s_file"]) for r in tensors})
    by_rule = {"AB_stock_plan": [], "C_stock_plan": [], "alt_plans": []}
    for df, sf in pairs:
        IM.intervals(d, df, sf)
        for rule, ivs in IM.TAGS[(d, df, sf)].items():
            by_rule[rule] += [(df, sf, iv) for iv in ivs]
    wins = []
    for rule, ivs in by_rule.items():
        ivs = [x for x in ivs if x[2][1] - x[2][0] >= WIN]
        ivs.sort(key=lambda x: h64(d, rule, x[0], x[2][0]))
        for df, sf, (d0, d1, s0) in ivs[:n_per_rule]:
            off = (h64(d, rule, df, d0, "w") % (d1 - d0 - WIN + 1)) & ~1
            wins.append({"rule": rule, "d_file": df, "s_file": sf, "d_range": [d0 + off, d0 + off + WIN], "s_start": s0 + off})
    return wins


def main():
    plan = {}
    for d in P.DERIVS:
        r = roster(d)
        r["V"] = validation(d)
        proj = {k: sum(x["range"][1] - x["range"][0] for x in r[k]) if k == "P" else sum(x["bytes"] for x in r[k])
                for k in ("P", "F1", "F2", "F3", "F4", "F6")}
        proj["V"] = len(r["V"]) * WIN
        proj["F7_unproven_expert_bytes"] = sum(u["unproven_bytes"] for u in r["F7_units"])
        r["projected_bytes"] = proj
        plan[d] = r
    tot = {k: sum(plan[d]["projected_bytes"][k] for d in P.DERIVS) for k in ("V", "P", "F1", "F2", "F3", "F4", "F6")}
    plan["projected_total_bytes_V_P_F1_F4_F6"] = sum(tot.values())
    plan["projected_by_phase"] = tot
    plan["budget_bytes"] = P.BUDGET_BYTES
    body = json.dumps(plan, sort_keys=True).encode()
    plan["roster_sha256"] = hashlib.sha256(body).hexdigest()
    P.write_json("acquisition_plan.json", plan, __file__)
    for d in P.DERIVS:
        print(d, {k: round(v / 2**20, 1) for k, v in plan[d]["projected_bytes"].items()}, "MiB")
    print("total V..F6 GiB", round(plan["projected_total_bytes_V_P_F1_F4_F6"] / 2**30, 3), {k: round(v / 2**30, 3) for k, v in tot.items()})


if __name__ == "__main__":
    main()
