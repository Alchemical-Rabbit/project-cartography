"""Theta-200M encodes and static features for Cartography IV (PROTOCOL.md §A, §B, §E, §G).

  python encode_all.py theta  <subject> <conds,comma> [precision] [layers: all | roster]
  python encode_all.py static <subject> [precision] [layers: all | roster]
  python encode_all.py repro                        Stage A reproducibility: re-encode Qwen4 layers 8, 24 in I
Writes results/encode_<subject>_<cond>_<precision>[_roster].json or static_<subject>_<precision>[_roster].json
(timing and window counts; latents/features go to the git-ignored cache).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tc_common as T  # noqa: E402
import tc_data as TD  # noqa: E402


def roster(subject: str, which: str) -> list[int]:
    L = TD.gdn_layers(subject)
    return L if which == "all" else L[::3]


def theta_cmd(subject: str, conds: str, precision: str = "bf16", which: str = "all"):
    for cond in conds.split(","):
        rec = {"subject": subject, "condition": cond, "precision": precision, "layers": roster(subject, which), "per_layer": {}}
        t0 = time.time()
        for L in roster(subject, which):
            e = TD.encode(subject, L, cond, precision)
            rec["per_layer"][L] = {"encode_seconds": float(e["_seconds"]), "windows": int(e["_windows"])}
            print(subject, cond, precision, L, rec["per_layer"][L], flush=True)
        sec = sum(v["encode_seconds"] for v in rec["per_layer"].values())
        win = sum(v["windows"] for v in rec["per_layer"].values())
        rec.update({"encode_seconds_total": sec, "windows_total": win, "s_per_window": sec / max(win, 1),
                    "wall_seconds_this_condition": time.time() - t0,
                    "note": "seconds are from cache records when the layer was already encoded"})
        sfx = "" if which == "all" else "_roster"
        T.write_json(f"encode_{subject}_{cond}_{precision}{sfx}.json", rec, __file__)


def static_cmd(subject: str, precision: str = "bf16", which: str = "all"):
    t0 = time.time()
    for L in roster(subject, which):
        TD.static(subject, L, precision)
        print(subject, precision, L, round(time.time() - t0, 1), flush=True)
    sfx = "" if which == "all" else "_roster"
    T.write_json(f"static_{subject}_{precision}{sfx}.json", {"subject": subject, "precision": precision,
                                                             "layers": roster(subject, which), "wall_seconds": time.time() - t0}, __file__)


def repro():
    out = {"condition": "I", "subject": "qwen4", "layers": [8, 24]}
    th = TD.theta()
    lp = TD._lape()
    for L in (8, 24):
        ref = TD.encode("qwen4", L, "I")
        mx = 0.0
        for n, a in TD.tensors("qwen4", L):
            enc = th.encode([(n, a)], {n: lp})
            mx = max(mx, float(np.abs(enc.pooled(0).astype(np.float64) - ref[n]).max()))
        out[f"L{L}_max_abs_diff_repeat"] = mx
    out["bit_identical"] = all(out[f"L{L}_max_abs_diff_repeat"] == 0.0 for L in (8, 24))
    T.write_json("stage_a_reproducibility.json", out, __file__)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "theta":
        theta_cmd(a[1], a[2], *(a[3:5]))
    elif a[0] == "static":
        static_cmd(a[1], *(a[2:4]))
    elif a[0] == "repro":
        repro()
