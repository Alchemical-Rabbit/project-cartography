"""Resource accounting and unresolved-question ledger (PROTOCOL.md §R, §S). Reads results only.

Writes results/resource_accounting.json and results/unresolved.json.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pa_common as P  # noqa: E402


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.exists() else 0


def main():
    import datetime as dt
    rows = [json.loads(x) for x in (P.RESULTS / "resources.jsonl").read_text().splitlines()]
    last = {}
    for r in rows:                                         # final run of each output
        last[r["result"]] = r
    runs = defaultdict(dict)                               # one process = (script, start time rounded to 2 s)
    for r in last.values():
        t = dt.datetime.fromisoformat(r["utc"]).timestamp() - r["wall_seconds"]
        k = (r["script"], round(t / 2))
        cur = runs[k]
        for m in ("wall_seconds", "peak_rss_gib"):
            cur[m] = max(cur.get(m, 0), r[m])
        cur["cpu_seconds"] = max(cur.get("cpu_seconds", 0), sum(r.get(x, 0) for x in ("cpu_user_seconds", "cpu_system_seconds",
                                                                                     "cpu_children_user_seconds", "cpu_pool_workers_seconds")))
        cur.setdefault("outputs", []).append(r["result"])
    per_script = defaultdict(lambda: {"runs": 0, "wall_seconds": 0.0, "cpu_seconds": 0.0, "peak_rss_gib": 0.0, "outputs": []})
    for (scr, _), v in runs.items():
        s = per_script[scr]
        s["runs"] += 1
        s["wall_seconds"] += v["wall_seconds"]
        s["cpu_seconds"] += v["cpu_seconds"]
        s["peak_rss_gib"] = max(s["peak_rss_gib"], v["peak_rss_gib"])
        s["outputs"] += v["outputs"]
    led = [json.loads(x) for x in P.LEDGER.read_text().splitlines()]
    by_kind, by_stage, by_key = defaultdict(int), defaultdict(int), defaultdict(int)
    for r in led:
        by_kind[r["kind"]] += r["bytes"]
        if r["kind"] == "payload":
            by_stage[r.get("stage")] += r["bytes"]
            by_key[r["key"]] += r["bytes"]
    xet = sum(1 for r in led if r["kind"] == "xet_meta")
    out = {"per_script": per_script,
           "totals_last_runs": {"wall_seconds_sum": sum(v["wall_seconds"] for v in per_script.values()),
                                "cpu_seconds_sum": sum(v["cpu_seconds"] for v in per_script.values()),
                                "peak_rss_gib_max": max(v["peak_rss_gib"] for v in per_script.values())},
           "remote_bytes": {"payload_total": by_kind["payload"], "payload_budget": P.BUDGET_BYTES,
                            "payload_fraction_of_budget": by_kind["payload"] / P.BUDGET_BYTES,
                            "payload_by_phase": dict(by_stage), "payload_by_repo_key": dict(by_key),
                            "metadata_and_headers": {k: v for k, v in by_kind.items() if k != "payload"},
                            "ledger_rows": len(led), "xet_reconstruction_queries_logged": xet},
           "range_policy": "every payload response verified HTTP 206 with exact Content-Range before the body was read; no whole-shard transfer",
           "cache_bytes": {"external/bytes": du(P.EXTERNAL / "bytes"), "external/xet": du(P.EXTERNAL / "xet"),
                           "external/cache": du(P.CACHE), "results": du(P.RESULTS)},
           "notes": ["peak_rss counts file-backed mmap pages of the read-only local stock / GGUF (page cache), not anonymous allocations alone.",
                     "No GPU was used; no subject-model inference; no dense F32 copy of any subject model was created."]}
    P.write_json("resource_accounting.json", out, __file__)

    summ = P.read_json("scope_summary.json")
    unresolved = {"items": []}
    for d in P.DERIVS:
        s = summ[d]
        unresolved["items"].append({"subject": d, "question": "routed-expert parameters outside Xet-proven and inspected bytes",
                                    "unknown_bytes_by_component": s["unknown_bytes_by_component"],
                                    "decoder_expert_units": {k: v for k, v in s["routed_expert_units_decoder"].items() if k != "differing_units"},
                                    "requirement_to_close": "full ranged read of the listed unknown bytes (or publisher-side chunk hashes)"})
    unresolved["items"] += [
        {"question": "dynamic expert recruitment / routing under modified QSA/GDN inputs", "status": "not measurable statically; requires native inference (not authorised here)"},
        {"question": "Engram contextual gating and utilisation", "status": "static parameters only; utilisation requires native inference"},
        {"question": "training snapshot, optimiser, data and recipe of either derivative", "status": "[U] undisclosed; released deltas only"},
        {"question": "whether Swift's advertised routed-MoE optimisation existed before export", "status": "[U] cannot be decided from released weights"},
        {"question": "vision tower parameters beyond Xet-proven bytes and pilot blocks", "status": "sampled_identical only (administrative)"}]
    P.write_json("unresolved.json", unresolved, __file__)


if __name__ == "__main__":
    main()
