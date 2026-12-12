"""Budget-enforced acquisition (PROTOCOL.md §ACQ), phase by phase:  acquire.py V|P|F1|F2|F3|F5|F4|F6|F7 [swift|tc]

Every range goes through pa_common.fetch (exact-206 check, budget lock, ledger). Full reads cover only the unproven
bytes of a tensor (identity-map gaps), split into deterministic <=16 MiB pieces. Also the read-side accessor
store-style functions used by the analysis: known byte intervals, assembled derivative tensors (stock bytes + fetched
gaps, only where Xet/SHA identity proves the remainder), and per-range comparisons.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import identity_map as IM  # noqa: E402

np = P.np
PIECE = 16 * 2**20
WORKERS = 8
F5_RESERVE = int(0.75 * 2**30)
F7_RESERVE = int(0.25 * 2**30)


@lru_cache(maxsize=None)
def plan() -> dict:
    return P.read_json("acquisition_plan.json")


def pieces(gaps):
    for a, b in gaps:
        x = a
        while x < b:
            y = min(b, x + PIECE)
            yield (x, y)
            x = y


def get(d: str, file: str, a: int, b: int, label: str, stage: str) -> bytes:
    return P.fetch(d, file, (a, b - 1), kind="payload", label=label, stage=stage)


def run_parallel(jobs, workers=WORKERS):
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        out = list(ex.map(lambda j: j(), jobs))
    return out, time.time() - t0


# ------------------------------------------------------------------ comparisons
def cmp_u16(dv: np.ndarray, sv: np.ndarray) -> dict:
    diff = dv != sv
    n = int(diff.sum())
    r = {"elements": int(dv.size), "differ": n}
    if n:
        a = P.bf16_f32(sv[diff]).astype(np.float64)
        b = P.bf16_f32(dv[diff]).astype(np.float64)
        r["signed_zero_only"] = int(((a == 0) & (b == 0)).sum())
        r["max_abs_delta"] = float(np.max(np.abs(b - a)))
    return r


def rel_window(d: str, name: str, a: int, b: int):
    """(derivative uint16 values, stock uint16 values) for an absolute derivative-file byte window inside tensor name,
    trimmed to whole BF16 elements."""
    td, ts = P.tensor_loc(d, name), P.tensor_loc("stock_local", name)
    ra, rb = a - td["start"], b - td["start"]
    ra2, rb2 = ra + (ra & 1), rb - (rb & 1)
    return ra2, rb2, td, ts


def compare_block(d: str, name: str, a: int, b: int, data: bytes) -> dict:
    ra, rb, td, ts = rel_window(d, name, a, b)
    if td["dtype"] != "BF16":
        dv = np.frombuffer(data, np.uint8)
        sv = np.frombuffer(P.stock_bytes(name, a - td["start"], b - td["start"]), np.uint8)
        return {"bytes": len(data), "differ_bytes": int((dv != sv).sum()), "dtype": td["dtype"]}
    dv = np.frombuffer(data[ra - (a - td["start"]): len(data) - ((b - td["start"]) - rb)], np.uint16)
    sv = np.frombuffer(P.stock_bytes(name, ra, rb), np.uint16)
    return cmp_u16(dv, sv)


# ------------------------------------------------------------------ phases
def phase_V(d: str):
    out = []
    jobs = [(lambda w=w: (w, get(d, w["d_file"], w["d_range"][0], w["d_range"][1], f"V:{w['rule']}", "V"))) for w in plan()[d]["V"]]
    res, dt = run_parallel(jobs)
    for w, data in res:
        sv = P.stock_file_bytes(w["s_file"], w["s_start"], w["s_start"] + len(data))
        out.append({**w, "identical": data == sv})
    bad = [w for w in out if not w["identical"]]
    P.write_json(f"acq_V_{d}.json", {"windows": out, "n": len(out), "n_mismatch": len(bad), "seconds": dt}, __file__)
    if bad:
        raise SystemExit(f"STOP (§S): Xet identity validation failed for {d}: {len(bad)} windows differ")
    print(d, "V ok", len(out), f"{dt:.1f}s")


def phase_P(d: str):
    rows = plan()[d]["P"]

    def job(r):
        a, b = r["range"]
        data = get(d, r["file"], a, b, r["name"], "P")
        return {**r, **compare_block(d, r["name"], a, b, data)}
    res, dt = run_parallel([(lambda r=r: job(r)) for r in rows], workers=16)
    P.write_json(f"acq_P_{d}.json", {"blocks": res, "n": len(res), "seconds": dt,
                                     "n_blocks_differ": sum(1 for r in res if r.get("differ", r.get("differ_bytes", 0)))}, __file__)
    print(d, "P", len(res), "blocks", sum(1 for r in res if r.get("differ", r.get("differ_bytes", 0))), "differ", f"{dt:.1f}s")


def full(d: str, items: list, stage: str):
    jobs = []
    for it in items:
        for a, b in pieces(it["gaps"]):
            jobs.append(lambda it=it, a=a, b=b: get(d, it["file"], a, b, it["name"], stage))
    _, dt = run_parallel(jobs)
    print(d, stage, len(items), "tensors", len(jobs), "pieces", f"{dt:.1f}s", "payload GiB to date", round(P.payload_bytes() / 2**30, 3))


def remaining() -> int:
    return P.BUDGET_BYTES - P.payload_bytes()


def phase_F5():
    """Adaptive full reads of units whose pilot block differed (rule frozen in PROTOCOL §ACQ)."""
    f4_need = sum(x["bytes"] for d in P.DERIVS for x in plan()[d]["F4"] if not tensor_complete(d, x["name"]))
    order = []
    for d in P.DERIVS:
        pil = P.read_json(f"acq_P_{d}.json")["blocks"]
        hit = {r["name"] for r in pil if r.get("differ") and (r["component"] in ("engram_table", "moe_routed") or
                                                              (r["mtp"] and ".experts." in r["name"]))}
        m = {r["name"]: r for r in IM.load(d)["tensors"]}
        eng = sorted(n for n in hit if m[n]["component"] == "engram_table")
        mtp = sorted(n for n in hit if m[n]["mtp"])
        dec = sorted((n for n in hit if m[n]["component"] == "moe_routed" and not m[n]["mtp"]), key=lambda n: (m[n]["layer"], n))
        order += [(d, n) for n in eng + mtp + dec]
    done, skipped = [], []
    for d, n in order:
        r = {x["name"]: x for x in IM.load(d)["tensors"]}[n]
        need = sum(b - a for a, b in r["gaps"])
        if remaining() - need > f4_need + F5_RESERVE:
            full(d, [{"name": n, "file": r["d_file"], "gaps": r["gaps"]}], "F5")
            done.append([d, n])
        else:
            skipped.append([d, n, need])
    P.write_json("acq_F5.json", {"order": order, "done": done, "skipped_outstanding": skipped,
                                 "outstanding_bytes": sum(x[2] for x in skipped)}, __file__)


def phase_F7():
    units = {d: sorted(plan()[d]["F7_units"], key=lambda u: (u["mtp"], u["name"], u["expert"], u["proj"])) for d in P.DERIVS}
    known = {d: known_intervals_all(d) for d in P.DERIVS}
    budget = remaining() - F7_RESERVE
    picks = []
    rnd = 0
    while budget > 0 and rnd < 64:
        added = 0
        for i in range(max(len(u) for u in units.values())):
            for d in P.DERIVS:
                if i >= len(units[d]) or budget <= 0:
                    continue
                u = units[d][i]
                m = idmap(d)[u["name"]]
                gaps = subtract([(max(x, u["span"][0]), min(y, u["span"][1])) for x, y in m["gaps"] if min(y, u["span"][1]) > max(x, u["span"][0])],
                                known[d].get(u["name"], []))
                import acquisition_plan as AP
                blk = AP.pick(gaps, u["span"][0], u["span"][1], 65536, (d, u["name"], u["expert"], u["proj"], "F7", rnd))
                if blk and blk[1] - blk[0] > 0:
                    picks.append((d, u["file"], blk[0], blk[1], u["name"]))
                    known[d].setdefault(u["name"], []).append(tuple(blk))
                    budget -= blk[1] - blk[0]
                    added += 1
        rnd += 1
        if not added:
            break
    jobs = [(lambda p=p: get(p[0], p[1], p[2], p[3], p[4], "F7")) for p in picks]
    _, dt = run_parallel(jobs, workers=16)
    P.write_json("acq_F7.json", {"n_blocks": len(picks), "bytes": sum(p[3] - p[2] for p in picks), "rounds": rnd, "seconds": dt}, __file__)
    print("F7", len(picks), "blocks", f"{dt:.1f}s")


def pilot_hits(d: str) -> set:
    return {r["name"] for r in P.read_json(f"acq_P_{d}.json")["blocks"] if r.get("differ", r.get("differ_bytes", 0))}


OLD = "stock_849378c8"


def mtp_rel_intervals(d: str, name: str) -> list:
    """Tensor-relative intervals read for a derivative MTP tensor; for routed experts only the pilot / F7 blocks
    (PROTOCOL §ACQ 7: old-stock expert bytes are sampled, never read in full)."""
    td = P.tensor_loc(d, name)
    experts = ".experts." in name
    return [(max(a, td["start"]) - td["start"], min(b, td["end"]) - td["start"])
            for _, a, b, st in _ledger_payload(d).get(name, [])
            if min(b, td["end"]) > max(a, td["start"]) and (not experts or st in ("P", "F7"))]


def phase_H():
    """Old-stock (849378c8) bytes at the coordinates read for derivative MTP tensors that differ from pinned stock."""
    refresh()
    want = {}
    for d in P.DERIVS:
        for name, r in idmap(d).items():
            if not r["mtp"] or r["shape"] is None:
                continue
            if sampled_compare(d, name)["differ"] == 0:
                continue
            want.setdefault(name, []).extend(mtp_rel_intervals(d, name))
    jobs = []
    for name, rel in want.items():
        to = P.tensor_loc(OLD, name)
        for a, b in merge(rel):
            for x, y in pieces([(to["start"] + a, to["start"] + b)]):
                jobs.append(lambda f=to["file"], x=x, y=y, n=name: P.fetch(OLD, f, (x, y - 1), kind="payload", label=n, stage="H"))
    _, dt = run_parallel(jobs)
    P.write_json("acq_H.json", {"tensors": sorted(want), "n_ranges": len(jobs), "seconds": dt}, __file__)
    print("H", len(want), "tensors", len(jobs), "ranges", f"{dt:.1f}s")


def old_stock_compare(d: str, name: str) -> dict:
    """Element comparison of the derivative's fetched windows against old-stock bytes at the same tensor coordinates."""
    td, to = P.tensor_loc(d, name), P.tensor_loc(OLD, name)
    old = {(a - to["start"], b - to["start"]): P._local_path(OLD, path, (a, b - 1)) for path, a, b, _ in _ledger_payload(OLD).get(name, [])}
    tot = {"elements": 0, "differ": 0, "uncovered_bytes": 0}
    for path, a, b, _ in _ledger_payload(d).get(name, []):
        lo, hi = max(a, td["start"]) - td["start"], min(b, td["end"]) - td["start"]
        if hi <= lo:
            continue
        dv = P._local_path(d, path, (a, b - 1)).read_bytes()[lo - (a - td["start"]): hi - (a - td["start"])]
        ov = bytearray(hi - lo)
        cov = 0
        for (oa, ob), op in old.items():
            x, y = max(oa, lo), min(ob, hi)
            if y > x:
                ov[x - lo: y - lo] = op.read_bytes()[x - oa: y - oa]
                cov += y - x
        if cov < hi - lo:
            tot["uncovered_bytes"] += hi - lo - cov
            continue
        lo2 = lo + (lo & 1)
        u_d = np.frombuffer(dv[lo2 - lo: (hi - lo) - ((hi - lo2) & 1)], np.uint16)
        u_o = np.frombuffer(bytes(ov[lo2 - lo: (hi - lo) - ((hi - lo2) & 1)]), np.uint16)
        c = cmp_u16(u_d, u_o)
        tot["elements"] += c["elements"]
        tot["differ"] += c["differ"]
    return tot


# ------------------------------------------------------------------ read side
def subtract(ivs, cut):
    out = []
    for a, b in ivs:
        segs = [(a, b)]
        for x, y in cut:
            nxt = []
            for s, e in segs:
                if y <= s or x >= e:
                    nxt.append((s, e))
                else:
                    if s < x:
                        nxt.append((s, x))
                    if y < e:
                        nxt.append((y, e))
            segs = nxt
        out += segs
    return out


def merge(ivs):
    out = []
    for a, b in sorted(ivs):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


@lru_cache(maxsize=None)
def _ledger_payload(d: str) -> dict:
    out = {}
    if not P.LEDGER.exists():
        return out
    for line in P.LEDGER.read_text().splitlines():
        r = json.loads(line)
        if r["key"] == d and r["kind"] == "payload" and r.get("label") and not r["label"].startswith("V:"):
            out.setdefault(r["label"], []).append((r["path"], r["range"][0], r["range"][1] + 1, r["stage"]))
    return out


def refresh():
    _ledger_payload.cache_clear()


def known_intervals_all(d: str) -> dict:
    return {n: [(a, b) for _, a, b, _ in v] for n, v in _ledger_payload(d).items()}


@lru_cache(maxsize=None)
def idmap(d: str) -> dict:
    return {r["name"]: r for r in IM.load(d)["tensors"]}


def coverage(d: str, name: str) -> dict:
    """Byte accounting of one derivative tensor: proven (metadata), fetched (direct), unknown."""
    r = idmap(d)[name]
    lo, hi = r["d_start"], r["d_start"] + r["bytes"]
    gaps = merge(r["gaps"])
    fetched = merge([(max(a, lo), min(b, hi)) for _, a, b, _ in _ledger_payload(d).get(name, []) if min(b, hi) > max(a, lo)])
    unknown = merge(subtract(gaps, fetched))
    return {"bytes": r["bytes"], "proven": r["bytes"] - sum(b - a for a, b in gaps), "fetched": sum(b - a for a, b in fetched),
            "fetched_in_proven": sum(b - a for a, b in fetched) - (sum(b - a for a, b in gaps) - sum(b - a for a, b in unknown)),
            "unknown": sum(b - a for a, b in unknown), "unknown_intervals": unknown, "fetched_intervals": fetched}


def tensor_complete(d: str, name: str) -> bool:
    return coverage(d, name)["unknown"] == 0


def deriv_u16(d: str, name: str) -> np.ndarray:
    """Complete derivative tensor (uint16 BF16 bits; stored shape): stock bytes where identity is proven, fetched bytes
    elsewhere. Raises if any byte is unknown."""
    cv = coverage(d, name)
    if cv["unknown"]:
        raise ValueError(f"{d}:{name} has {cv['unknown']} unknown bytes")
    td, ts = P.tensor_loc(d, name), P.tensor_loc("stock_local", name)
    assert td["shape"] == ts["shape"] and td["dtype"] == ts["dtype"] == "BF16"
    buf = bytearray(P.stock_bytes(name))
    for path, a, b, _ in _ledger_payload(d)[name] if cv["fetched"] else []:
        data = P._local_path(d, path, (a, b - 1)).read_bytes()
        lo, hi = max(a, td["start"]), min(b, td["end"])
        if hi > lo:
            buf[lo - td["start"]: hi - td["start"]] = data[lo - a: hi - a]
    return np.frombuffer(bytes(buf), np.uint16).reshape(td["shape"])


def deriv_raw(d: str, name: str) -> bytes:
    """Complete raw bytes of any-dtype derivative tensor (same assembly rule)."""
    cv = coverage(d, name)
    if cv["unknown"]:
        raise ValueError(f"{d}:{name} has {cv['unknown']} unknown bytes")
    td = P.tensor_loc(d, name)
    buf = bytearray(P.stock_bytes(name))
    for path, a, b, _ in _ledger_payload(d).get(name, []):
        data = P._local_path(d, path, (a, b - 1)).read_bytes()
        lo, hi = max(a, td["start"]), min(b, td["end"])
        if hi > lo:
            buf[lo - td["start"]: hi - td["start"]] = data[lo - a: hi - a]
    return bytes(buf)


def sampled_compare(d: str, name: str) -> dict:
    """Element comparison over every directly fetched window of a tensor (complete or not)."""
    td = P.tensor_loc(d, name)
    tot = {"elements": 0, "differ": 0}
    for path, a, b, _ in _ledger_payload(d).get(name, []):
        lo, hi = max(a, td["start"]), min(b, td["end"])
        if hi <= lo:
            continue
        data = P._local_path(d, path, (a, b - 1)).read_bytes()[lo - a: hi - a]
        c = compare_block(d, name, lo, hi, data)
        tot["elements"] += c.get("elements", c.get("bytes", 0))
        tot["differ"] += c.get("differ", c.get("differ_bytes", 0))
    return tot


def main():
    ph = sys.argv[1]
    ds = [sys.argv[2]] if len(sys.argv) > 2 else list(P.DERIVS)
    assert P.protocol_frozen_prefix_ok(), "PROTOCOL.md frozen prefix check failed: acquisition refused"
    if ph == "V":
        for d in ds:
            phase_V(d)
    elif ph == "P":
        for d in ds:
            phase_P(d)
    elif ph in ("F1", "F2", "F3", "F4", "F6"):
        for d in ds:
            items = [x for x in plan()[d][ph] if not tensor_complete(d, x["name"])]
            if ph == "F6":                       # vision: only tensors with a differing pilot block (PROTOCOL §ACQ 9)
                hits = pilot_hits(d)
                items = [x for x in items if x["name"] in hits]
            full(d, items, ph)
            refresh()
    elif ph == "H":
        phase_H()
    elif ph == "F5":
        phase_F5()
    elif ph == "F7":
        phase_F7()
    refresh()
    print("payload bytes to date", P.payload_bytes(), f"({P.payload_bytes() / 2**30:.3f} GiB)")


if __name__ == "__main__":
    main()
