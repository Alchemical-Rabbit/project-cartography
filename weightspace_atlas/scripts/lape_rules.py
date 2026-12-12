"""Frozen LAPE (metadata) selection rules, PROTOCOL.md §3. Every string is an exact bundled-store entry."""
from __future__ import annotations

import json
import re
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402

ROSTER_LAYERS = [1, 7, 13, 19, 24, 28, 34, 39]
SHAPE = {"gate": "(512, 2048)", "up": "(512, 2048)", "down": "(2048, 512)"}
FOREIGN_TOKENS = ("unet", "up_blocks", "down_blocks", "mid_block", "vision", "visual", "vit.", "image", "audio",
                  "wav", "speech", "conv")


@lru_cache(maxsize=None)
def store() -> tuple[str, ...]:
    return tuple(json.loads((W.EXTERNAL / "hf/theta-200M/preprocessing/lape_index.json").read_text()))


@lru_cache(maxsize=None)
def store_set() -> frozenset:
    return frozenset(store())


def s(name: str, shape: str) -> str:
    t = f"name: {name}, shape: {shape}"
    assert t in store_set(), f"not in LAPE store: {t}"
    return t


def _shared(role: str, N: int) -> str:
    return s(f"model.layers.{N}.mlp.shared_experts.{role}_proj.weight", SHAPE[role])


def derangement(L: int) -> int:
    i = ROSTER_LAYERS.index(L)
    return ROSTER_LAYERS[(i + 4) % len(ROSTER_LAYERS)]


@lru_cache(maxsize=None)
def foreign(shape: str) -> str:
    pat = re.compile(r"^name: (.*), shape: " + re.escape(shape) + "$")
    cands = sorted(t for t in store() if (m := pat.match(t)) and any(k in m.group(1).lower() for k in FOREIGN_TOKENS)
                   and not any(k in m.group(1) for k in ("expert", "mlp.gate", "shared", "lora")) and m.group(1).endswith("weight"))
    assert cands, shape
    return cands[0]


def expert_strings() -> dict:
    return {
        "generic": {r: _shared(r, 1) for r in SHAPE},
        "role_swapped": {"gate": _shared("up", 1), "up": _shared("gate", 1), "down": _shared("down", 1)},
        "foreign_same_shape": {r: foreign(SHAPE[r]) for r in SHAPE},
        "zero": {r: None for r in SHAPE},
    }


def expert_strings_for(condition: str, L: int) -> dict:
    if condition == "layer_indexed":
        return {r: _shared(r, L) for r in SHAPE}
    if condition == "layer_permuted":
        return {r: _shared(r, derangement(L)) for r in SHAPE}
    return expert_strings()[condition]


@lru_cache(maxsize=None)
def _min_n(template: str, shape: str) -> str:
    pat = re.compile("^" + re.escape(f"name: {template}, shape: {shape}").replace(r"\{N\}", r"(\d+)") + "$")
    ns = sorted(int(m.group(1)) for t in store() if (m := pat.match(t)))
    assert ns, template
    return s(template.replace("{N}", str(ns[0])), shape)


def gdn_strings() -> dict:
    v = _min_n("model.layers.{N}.self_attn.v_proj.weight", "(128, 2048)")
    return {"q": v, "k": v, "v": v, "z": v,
            "beta": s("backbone.layers.0.linear_attn.in_proj_b.weight", "(16, 2048)"),
            "alpha": s("backbone.layers.0.linear_attn.in_proj_a.weight", "(16, 2048)")}


def hc_string() -> str:
    return _min_n("base_model.model.model.layers.{N}.mlp.down_proj.lora_A.weight", "(4, 8192)")


@lru_cache(maxsize=None)
def engram_string() -> str:
    pat = re.compile(r"^name: model\.embed_tokens\.weight, shape: \((\d+), 128\)$")
    c = sorted(((int(m.group(1)), t) for t in store() if (m := pat.match(t))), reverse=True)
    return c[0][1]


def all_rules() -> dict:
    return {"expert": expert_strings(),
            "expert_layer_indexed": {L: expert_strings_for("layer_indexed", L) for L in ROSTER_LAYERS},
            "expert_layer_permuted": {L: expert_strings_for("layer_permuted", L) for L in ROSTER_LAYERS},
            "gdn": gdn_strings(), "hc_inject": hc_string(), "engram_sensitivity": engram_string()}


if __name__ == "__main__":
    print(json.dumps(all_rules(), indent=1))
