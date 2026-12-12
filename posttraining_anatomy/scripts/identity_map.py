"""Per-tensor metadata identity map (no payload): whole-file LFS SHA-256 identity and Xet chunk identity.

For each derivative and each of the 1,466 tensors: derivative file/byte range, stock counterpart file/byte range,
whether the whole derivative file is SHA-256-identical to the stock file holding the same tensor at the same offset,
and otherwise the number of tensor bytes proven identical by Xet chunk identity (xet_identity.py) plus the uncovered
byte sub-ranges that need direct comparison. Cached as results/identity_map_<deriv>.json.
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402
import xet_identity as X  # noqa: E402
import anatomy as A  # noqa: E402


@lru_cache(maxsize=None)
def registry() -> dict:
    return json.loads((P.PA / "ARTIFACT_REGISTRY.json").read_text())


def tree_files(key: str) -> dict:
    return {r["path"]: r for r in registry()["subjects"][key]["tree"] if r["type"] == "file"}


@lru_cache(maxsize=None)
def segs(key: str, path: str):
    return X.segments(X.reconstruction(key, tree_files(key)[path]["xet_hash"]))


@lru_cache(maxsize=None)
def _offsets(d: str, dfile: str, sfile: str) -> list[tuple[int, int, int]]:
    """(d_start, d_end, stock_start - d_start) for tensors stored in dfile whose stock counterpart is in sfile."""
    out = []
    for n, f in P.weight_map(d).items():
        if f == dfile and P.weight_map("stock_local")[n] == sfile:
            td, ts = P.tensor_loc(d, n), P.tensor_loc("stock_local", n)
            out.append((td["start"], td["end"], ts["start"] - td["start"]))
    return sorted(out)


TAGS: dict = {}


@lru_cache(maxsize=None)
def intervals(d: str, dfile: str, sfile: str):
    """Rules A/B on whole-file plans, then verified rule C (range-query-confirmed chunk boundaries)."""
    D, S = segs(d, dfile), segs("stock", sfile)
    iv, unres = X.identity_intervals(D, S)
    offs = _offsets(d, dfile, sfile)

    def off_at(p: int) -> int:
        for a, b, o in offs:
            if a <= p < b:
                return o
        return offs[0][2] if p < offs[0][0] else offs[-1][2]

    ivc, stats = X.resolve_overlaps(d, tree_files(d)[dfile]["xet_hash"], D, tree_files("stock")[sfile]["xet_hash"], S, off_at)
    out, stats = iv + ivc, {**unres, **stats}
    TAGS[(d, dfile, sfile)] = {"AB_stock_plan": list(iv), "C_stock_plan": list(ivc), "alt_plans": []}
    # alternative reconstruction plans of the SAME stock content: the plans registered in the Swift and ThinkingCap
    # repositories for the stock file's Xet hash (the hash is the Merkle root of the content, so any plan served for
    # it reconstructs the stock bytes at stock byte positions). Repositories that hold no file with that hash refuse.
    sh = tree_files("stock")[sfile]["xet_hash"]
    for k in ("swift", "tc"):
        try:
            Rk = X.reconstruction(k, sh)
        except Exception:
            stats[f"via_{k}_registered_stock_plan"] = "not available"
            continue
        So = X.segments(Rk)
        if So == S:
            continue
        iv2, _ = X.identity_intervals(D, So)
        iv2c, st2 = X.resolve_overlaps(d, tree_files(d)[dfile]["xet_hash"], D, sh, So, off_at, s_key=k)
        out += iv2 + iv2c
        TAGS[(d, dfile, sfile)]["alt_plans"] += iv2 + iv2c
        stats[f"via_{k}_registered_stock_plan"] = {"ab_intervals": len(iv2), **st2}
    return out, stats


def old_stock_coverage(d: str, key_old: str = "stock_849378c8") -> dict:
    """Xet identity of derivative tensors against the pre-MTP-update stock revision (same file names)."""
    hist = registry()["stock_historical_weight_files"][P.HIST[key_old][1]]["weights"]
    cur = tree_files("stock")
    out = {}
    for name in sorted(P.weight_map("stock_local")):
        sfile = P.weight_map("stock_local")[name]
        h = hist.get(sfile)
        if h is None or h["lfs_sha256"] == cur[sfile].get("lfs_sha256"):
            continue                                   # file unchanged between the two stock revisions
        t_d, t_o = P.tensor_loc(d, name), P.tensor_loc(key_old, name)
        D, So = segs(d, t_d["file"]), X.segments(X.reconstruction(key_old, h["xet_hash"]))
        iv, _ = X.identity_intervals(D, So)
        cov, _ = X.coverage(iv, t_d["start"], t_d["end"], t_o["start"])
        out[name] = {"bytes": t_d["bytes"], "xet_proven_equal_to_old_stock_bytes": cov}
    return out


def positive_control() -> dict:
    """ThinkingCap shards whole-file SHA-256-identical to stock, reconstructed from ThinkingCap's own plans: the
    fraction of bytes the Xet rules can prove (sensitivity) on content known to be identical."""
    res = {}
    for f in ("model-00001-of-00033.safetensors", "model-00012-of-00033.safetensors"):
        D, S = segs("tc", f), segs("stock", f)
        iv, unres = X.identity_intervals(D, S)
        ivc, st = X.resolve_overlaps("tc", tree_files("tc")[f]["xet_hash"], D, tree_files("stock")[f]["xet_hash"], S, lambda p: 0)
        n = D[-1][1]
        cov_ab, _ = X.coverage(iv, 0, n, 0)
        cov_abc, _ = X.coverage(iv + ivc, 0, n, 0)
        res[f] = {"bytes": n, "proven_frac_rules_AB": cov_ab / n, "proven_frac_rules_ABC": cov_abc / n, **st}
    return res


def build(d: str) -> dict:
    Fd, Fs = tree_files(d), tree_files("stock")
    rows, unresolved = [], {}
    for name in sorted(P.weight_map("stock_local")):
        t_s = P.tensor_loc("stock_local", name)
        t_d = P.tensor_loc(d, name)
        assert t_s["bytes"] == t_d["bytes"] and t_s["dtype"] == t_d["dtype"] and t_s["shape"] == t_d["shape"]
        c = A.classify(name)
        r = {"name": name, **c, "dtype": t_s["dtype"], "shape": t_s["shape"], "bytes": t_s["bytes"],
             "d_file": t_d["file"], "d_start": t_d["start"], "s_file": t_s["file"], "s_start": t_s["start"]}
        same_file_bytes = Fd[t_d["file"]].get("lfs_sha256") == Fs[t_s["file"]].get("lfs_sha256")
        if same_file_bytes and t_d["start"] == t_s["start"]:
            r.update({"meta_method": "lfs_sha256_whole_file", "proven_bytes": t_s["bytes"], "gaps": []})
        else:
            iv, unres = intervals(d, t_d["file"], t_s["file"])
            unresolved[f"{t_d['file']}|{t_s['file']}"] = unres
            cov, gaps = X.coverage(iv, t_d["start"], t_d["end"], t_s["start"])
            r.update({"meta_method": "xet_chunk_identity", "proven_bytes": cov, "gaps": gaps})
        r["proven_frac"] = r["proven_bytes"] / r["bytes"]
        rows.append(r)
    oldcov = old_stock_coverage(d)
    for r in rows:
        if r["name"] in oldcov:
            r["xet_proven_equal_to_stock_849378c8_bytes"] = oldcov[r["name"]]["xet_proven_equal_to_old_stock_bytes"]
    return {"derivative": d, "tensors": rows, "unresolved_shared_xorb_overlaps": unresolved,
            "positive_control_tc_identical_shards": positive_control() if d == "tc" else None}


def load(d: str) -> dict:
    p = P.RESULTS / f"identity_map_{d}.json"
    if p.exists():
        return json.loads(p.read_text())
    out = build(d)
    P.write_json(p.name, out, __file__)
    return json.loads(p.read_text())


if __name__ == "__main__":
    for d in P.DERIVS:
        load(d)
