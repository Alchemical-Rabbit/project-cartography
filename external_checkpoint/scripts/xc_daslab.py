"""Step 5: ISTA-DASLab's published per-tensor allocation and reproducibility artifacts.

  1. Parse the four ``tensor-allocation/*.rco-allocation.txt`` files (data only).
  2. Verify each allocation against the tensor types actually stored in the corresponding
     GGUF: the IQ2_S header is already parsed; for the other three builds only the tensor-info
     block is range-read (located by the first tensor record, ~70 KB per file).
  3. Classify tensors as searched (type varies across builds) or fixed (same in all four), and
     summarise bits per weight by Cartography component and, for searched tensors, by layer.
  4. Relate the allocation to Cartography observations (descriptive only): HC lane routing,
     GDN timescales (results/recurrent_timescales.json), QSA indexer, routed experts.
  5. Record what the artifacts do and do not make reproducible (types vs quantized values).
Output: results/daslab_allocation.json
"""
from __future__ import annotations

import collections
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xc_common as X  # noqa: E402
import xc_headers as H  # noqa: E402
from inventory import component_of  # noqa: E402

BUILDS = ["IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"]
ALLOC = "tensor-allocation/Qwen4-35B-A3B-GSQ-RCO-{b}.rco-allocation.txt"
MAIN = "Qwen4-35B-A3B-GSQ-RCO-{b}-00001-of-00002.gguf"
TYPE_IDS = {v: k for k, v in X.G.GGML_TYPES.items()}


def parse_alloc(text: str) -> dict:
    meta, types = {}, {}
    for ln in text.splitlines():
        if ln.startswith("#"):
            m = re.match(r"#\s*([^:]+):\s*(.*)", ln)
            if m:
                meta[m.group(1).strip()] = m.group(2).strip()
        elif ":" in ln:
            n, t = ln.rsplit(":", 1)
            types[n.strip()] = t.strip()
    return {"meta": meta, "types": types}


def tensor_infos_window(key: str, path: str, first_name: str, guess: int, n: int) -> list[dict]:
    """Range-read around the expected tensor-info block and parse n tensor records."""
    a = max(0, guess - 65536)
    b = guess + 160 * 1024
    buf = X.fetch(key, path, (a, b - 1))
    needle = struct.pack("<Q", len(first_name)) + first_name.encode()
    i = buf.find(needle)
    if i < 0:
        raise RuntimeError("tensor-info block not found in window")
    G = X.G._Buf(buf)
    G.o = i
    out = []
    for _ in range(n):
        name = G.string()
        nd = G.scalar("u32")
        ne = [G.scalar("u64") for _ in range(nd)]
        tt = X.G.GGML_TYPES.get(G.scalar("u32"), "?")
        G.scalar("u64")
        out.append({"name": name, "ne": ne, "type": tt})
    return out


def bpw(types: dict, shapes: dict, names) -> float:
    bits = n = 0
    for nm in names:
        el = int(np.prod(shapes[nm]))
        be, bb = X.G.BLOCK[types[nm]]
        bits += el // be * bb * 8
        n += el
    return bits / n if n else float("nan")


def layer_bits_types(types: dict, names, shapes) -> dict:
    return {il: bpw(types, shapes, [n for n in names if n.startswith(f"blk.{il}.") and "_exps" in n]) for il in range(40)}


def spearman(a, b) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    allocs = {b: parse_alloc(X.fetch("daslab", ALLOC.format(b=b)).decode()) for b in BUILDS}
    iq2, _ = X.remote_header(*H.MAIN_FULL["daslab_gsq_iq2s"])
    shapes = {t["name"]: t["ne"] for t in iq2["tensors"]}
    first = iq2["tensors"][0]["name"]
    # where the tensor-info block starts in the IQ2_S header: header_bytes minus the records' size
    rec = sum(8 + len(t["name"].encode()) + 4 + 8 * len(t["ne"]) + 4 + 8 for t in iq2["tensors"])
    ti_start = iq2["header_bytes"] - rec

    actual = {"IQ2_S": {t["name"]: t["type"] for t in iq2["tensors"]}}
    for b in BUILDS[1:]:
        infos = tensor_infos_window("daslab", MAIN.format(b=b), first, ti_start, len(iq2["tensors"]))
        actual[b] = {t["name"]: t["type"] for t in infos}
        assert all(shapes[t["name"]] == t["ne"] for t in infos)

    verify = {}
    for b in BUILDS:
        al, ac = allocs[b]["types"], actual[b]
        mism = [n for n in ac if al.get(n) != ac[n]]
        verify[b] = {"allocation_entries": len(al), "gguf_tensors": len(ac), "mismatches": mism,
                     "declared_target_bpw": allocs[b]["meta"].get(
                         "Target bpw (all tensors except token_embd, the n-gram table and the MTP layer)"),
                     "recomputed_bpw_excl_embd_mtp": round(bpw(ac, shapes, [n for n in ac if n != "token_embd.weight"
                                                                             and not n.startswith("blk.40.")]), 4)}

    # searched vs fixed
    names = list(actual["IQ2_S"])
    fixed = [n for n in names if len({actual[b][n] for b in BUILDS}) == 1]
    searched = [n for n in names if n not in fixed]
    comp_fixed = collections.defaultdict(collections.Counter)
    for n in fixed:
        comp_fixed[component_of(n)[0]][actual["IQ2_S"][n]] += 1
    comp_searched = collections.Counter(component_of(n)[0] for n in searched)
    by_comp = {b: {} for b in BUILDS}
    for b in BUILDS:
        groups = collections.defaultdict(list)
        for n in names:
            groups[component_of(n)[0]].append(n)
        by_comp[b] = {c: round(bpw(actual[b], shapes, ns), 3) for c, ns in sorted(groups.items())}

    # per-layer bits of the searched routed-expert and dense tensors
    def layer_bits(b, pred):
        out = {}
        for il in range(40):
            ns = [n for n in names if n.startswith(f"blk.{il}.") and pred(n)]
            if ns:
                out[il] = bpw(actual[b], shapes, ns)
        return out

    experts = {b: layer_bits(b, lambda n: "_exps" in n) for b in BUILDS}
    exp_gate_up = {b: layer_bits(b, lambda n: ("ffn_gate_exps" in n or "ffn_up_exps" in n)) for b in BUILDS}
    exp_down = {b: layer_bits(b, lambda n: "ffn_down_exps" in n) for b in BUILDS}
    gdn = {b: layer_bits(b, lambda n: component_of(n)[0] == "gated_deltanet" and n in searched) for b in BUILDS}
    attn = {b: layer_bits(b, lambda n: component_of(n)[0] == "gated_full_attention" and n in searched) for b in BUILDS}

    # Cartography per-layer observations (descriptive correlation only)
    rt = json.loads((X.CARTO / "results/recurrent_timescales.json").read_text())
    hl = {int(k): v for k, v in rt["static_summary"]["per_layer_median_halflife"].items()}
    rel = {}
    for b in BUILDS:
        L = sorted(set(hl) & set(gdn[b]))
        rel[b] = {
            "gdn_bits_vs_median_static_halflife_spearman": spearman([gdn[b][l] for l in L], [hl[l] for l in L]),
            "expert_bits_vs_depth_spearman": spearman(list(experts[b]), list(experts[b].values())),
            "down_minus_gate_up_bits_mean": float(np.mean([exp_down[b][l] - exp_gate_up[b][l] for l in exp_down[b]])),
            "layers_with_min_expert_bits": [l for l, v in experts[b].items() if v == min(experts[b].values())],
            "layers_with_max_expert_bits": [l for l, v in experts[b].items() if v == max(experts[b].values())],
        }

    st, _ = X.local_header(X.STOCK_MAIN)
    stock_types = {t["name"]: t["type"] for t in st["tensors"]}
    stock_exp = layer_bits_types(stock_types, names, shapes)
    for b in BUILDS:
        rel[b]["expert_bits_vs_stock_ud_q4km_expert_bits_spearman"] = spearman(
            [experts[b][l] for l in range(40)], [stock_exp[l] for l in range(40)])

    X.write_json("daslab_allocation.json", {
        "allocation_vs_gguf": verify,
        "fixed_tensors": {"n": len(fixed), "by_component_type": {c: dict(v) for c, v in sorted(comp_fixed.items())}},
        "searched_tensors": {"n": len(searched), "by_component": dict(comp_searched)},
        "bits_per_weight_by_component": by_comp,
        "per_layer_bits": {"stock_ud_q4km_routed_experts": stock_exp, "routed_experts": experts, "experts_gate_up": exp_gate_up, "experts_down": exp_down,
                           "gdn_searched": gdn, "full_attention_searched": attn},
        "relation_to_cartography": rel,
        "artifact_scope": {
            "published": ["per-tensor type allocation for 4 builds (911 tensors each, MTP included)",
                          "MTP patch manifest with old/new SHA-256 per build and byte offsets",
                          "method papers and code links (GSQ arXiv 2604.18556, RCO arXiv 2605.00649)",
                          "evaluation guide link"],
            "not_published": ["the GSQ per-tensor quantized-variant database", "the importance matrix "
                              "(GGUF metadata names imatrix.gguf, calib_qwen4-35b-a3b.tokids, 1000 chunks)",
                              "calibration token ids", "seeds / optimisation hyper-parameters per tensor",
                              "per-benchmark raw outputs"],
            "consequence": "the type allocation is auditable and matches the files exactly; the quantized values "
                           "are not re-derivable from the published artifacts (GSQ blocks are not round-to-nearest: "
                           "see payloads.json C_gsq_iq2s_pair, Q8_0 0/280 exact)"},
    }, __file__)
    print(json.dumps(verify, indent=0)[:1200])
    print("fixed", len(fixed), "searched", len(searched), dict(comp_searched))
    print(json.dumps(rel, indent=0))


if __name__ == "__main__":
    main()
