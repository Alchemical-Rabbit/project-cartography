"""Named census populations (position masks over the corpus stores)."""
from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402

FAMILIES = ["list_state", "variable_tracing", "kv_lookup", "induction", "bracket_closure"]
CHANNELS = ["raw", "chat_nothink", "chat_cue_historical"]
HIST_POPS = ["viv_p3_math", "viv_p4_math", "viv_p5_reasoning", "viv_p55_closure", "viv_p6_retrieval",
             "viv_p7_cardinality", "viv_p7r_cardinality", "viv_p7o_collections", "viv_p8_membership"]
REF_POPS = ["ref_prose", "ref_python", "ref_javascript"]


def _pos(mask: np.ndarray) -> np.ndarray:
    return np.flatnonzero(mask)


@lru_cache(maxsize=None)
def binding_mask() -> np.ndarray:
    """list_state tokens inside the binding statement (alias or copy) of each realization."""
    st = ST.store("assays")
    unit = st["arr"]["unit"]
    out = np.zeros(unit.size, bool)
    for r in st["recs"]:
        if r["family"] != "list_state" or "binding" not in (r.get("roles") or {}):
            continue
        o, n = r["offset"], r["n"]
        out[o:o + n] = (unit[o:o + n] == r["roles"]["binding"]) & \
            (st["arr"]["region"][o:o + n] == CC.R["program_statement"])
    return out


@lru_cache(maxsize=None)
def v5_focus() -> np.ndarray:
    st = ST.store("historical")
    return st["arr"]["focus"] > 0


def task_categories() -> dict[str, tuple[str, np.ndarray]]:
    """Overlap categories of §9 (store, position mask)."""
    A = "assays"
    m = {}
    m["list_membership"] = (A, ST.seq_mask(A, lambda r: r["family"] == "list_state" and r["dep"]["query_kind"] == "member"))
    m["list_cardinality"] = (A, ST.seq_mask(A, lambda r: r["family"] == "list_state" and r["dep"]["query_kind"] == "len"))
    m["alias_copy_binding_stmt"] = (A, binding_mask())
    m["variable_tracing"] = (A, ST.seq_mask(A, lambda r: r["family"] == "variable_tracing" and "reassignment" not in r["panel"]))
    m["reassignment"] = (A, ST.seq_mask(A, lambda r: r["panel"].startswith("variable_tracing-reassignment")))
    m["dict_lookup"] = (A, ST.seq_mask(A, lambda r: r["family"] == "kv_lookup" and "overwrite" not in r["panel"]))
    m["overwritten_bindings"] = (A, ST.seq_mask(A, lambda r: r["panel"].startswith("kv_lookup-overwrite")))
    m["induction"] = (A, ST.seq_mask(A, lambda r: r["family"] == "induction"))
    m["bracket_closure"] = (A, ST.seq_mask(A, lambda r: r["family"] == "bracket_closure"))
    H = "historical"
    m["nl_collection_reasoning"] = (H, ST.seq_mask(H, lambda r: r["population"] in
                                                   ("viv_p7_cardinality", "viv_p7r_cardinality",
                                                    "viv_p7o_collections", "viv_p8_membership")))
    m["historical_math"] = (H, ST.seq_mask(H, lambda r: r["population"] in ("viv_p3_math", "viv_p4_math", "viv_p5_reasoning")))
    m["retrieval_phase6"] = (H, ST.seq_mask(H, lambda r: r["population"] == "viv_p6_retrieval"))
    m["thought_closure_v5"] = (H, v5_focus() & ST.seq_mask(H, lambda r: r["population"] == "viv_p55_closure"))
    R_ = "reference"
    for k in ("prose", "python", "javascript"):
        m[f"reference_{k}"] = (R_, ST.seq_mask(R_, lambda r, k=k: r["population"] == f"ref_{k}"))
    return m


def distribution_groups() -> dict[str, tuple[str, np.ndarray, dict]]:
    """§6 populations: assays by family and family x channel; historical sub-populations; reference."""
    A, H, R_ = "assays", "historical", "reference"
    g = {}
    g["assays:all"] = (A, np.ones(ST.store(A)["rows"].shape[0], bool), {"store": A})
    for f in FAMILIES:
        g[f"assays:{f}"] = (A, ST.seq_mask(A, lambda r, f=f: r["family"] == f), {"family": f})
        for ch in CHANNELS:
            mk = ST.seq_mask(A, lambda r, f=f, ch=ch: r["family"] == f and r["channel"] == ch)
            if mk.any():
                g[f"assays:{f}|{ch}"] = (A, mk, {"family": f, "channel": ch})
    for ch in CHANNELS:
        g[f"assays:*|{ch}"] = (A, ST.seq_mask(A, lambda r, ch=ch: r["channel"] == ch), {"channel": ch})
    g["historical:all"] = (H, np.ones(ST.store(H)["rows"].shape[0], bool), {"store": H})
    for p in HIST_POPS:
        mk = ST.seq_mask(H, lambda r, p=p: r["population"] == p)
        if p == "viv_p55_closure":
            mk &= v5_focus()
        g[f"historical:{p}"] = (H, mk, {"population": p})
    hseg = ST.store(H)["arr"]["segment"]
    for s in ("prompt_constructed", "teacher_forced_archived", "generated_stock", "constructed_suffix"):
        g[f"historical:segment={s}"] = (H, hseg == CC.S[s], {"segment": s})
    g["reference:all"] = (R_, np.ones(ST.store(R_)["rows"].shape[0], bool), {"store": R_})
    for p in REF_POPS:
        g[f"reference:{p}"] = (R_, ST.seq_mask(R_, lambda r, p=p: r["population"] == p), {"population": p})
    return g
