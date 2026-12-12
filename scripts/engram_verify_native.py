"""Priority 2 — verify the Engram addressing against native state and recover the context gates.

The native Engram conv history (recurrent row p_l of layer 1: 9 columns x 8192 channels) holds
the conv INPUT of the last 9 consumed positions:

    x_s(t) = RMSNorm(g_s(t) * v(t)) * gamma_conv_s = g_s v / sqrt(g_s^2 ms(v) + eps) * gamma_conv_s

with v(t) = W_value e(t) shared by the 4 streams and g_s(t) = sigmoid(sgn(s) sqrt|s|) the
context-dependent gate (src/models/qwen4exp.cpp:1446-1518; eps = 1e-6).

Test 1 (addressing): u_s = x_s / gamma_conv_s must be exactly parallel to v(t) recomputed from the
        snapshot's own token ids with the ported hash, the stock IQ4_NL rows and the BF16 W_value.
Test 2 (eps model): with g_s solved from rms(u_s) = g rms(v)/sqrt(g^2 ms(v)+eps), the whole vector
        u_s must equal g_s v / sqrt(g_s^2 ms(v) + eps).
Controls: wrong addressing (swapped predecessors, reversed multipliers, n-gram shifted one token)
        must lose parallelism.

Output: results/engram_native_verification.json.  Reads snapshots only; no model execution.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402
import engram as E  # noqa: E402
import native_state as N  # noqa: E402

SNAPS = [
    "phase4/A2-s5101-p1.llama", "phase4/A2-s5101-p512.llama", "phase4/C1-s5102-360.llama",
    "phase4/G2-s5101-195.llama", "phase5/D1-s7101-p1.llama", "phase5/D1-s7101-p2048.llama",
    "phase5/D1-s7102-final.llama", "phase5/D1-s7103-1320.llama",
]


def value_for(tokens, pidx, variant="native"):
    prefix, tok = tokens[:pidx], tokens[pidx]
    c = E.contexts([tok], prefix)[0]
    if variant == "swap_predecessors":
        c = [c[0], c[2], c[1]]
    elif variant == "multipliers_reversed":
        c = c[::-1]
    elif variant == "shift_one":
        c = E.contexts([tokens[pidx - 1]], tokens[:pidx - 1])[0]
    e = E.embed(E.rows_for_ctx(c)[None, :])[0].astype(np.float64)
    return e @ E.weights()["value"].T.astype(np.float64)


def solve_gate(r, ms):
    """g from r = g sqrt(ms) / sqrt(g^2 ms + eps)."""
    r = np.clip(r, 0, 1 - 1e-12)
    return np.sqrt(E.EPS * r ** 2 / (ms * (1 - r ** 2)))


def analyse(rel):
    st = N.parse(str(C.SNAP / rel))
    hist = st.ple_history()
    toks = [int(t) for t in st.tokens()]
    n, cols = len(toks), hist.shape[1]
    native = hist.T.reshape(cols, E.HC, E.N_EMBD).astype(np.float64)
    u = native / E.weights()["norm_conv"]
    out = {"snapshot": rel, "cells": n, "positions": []}
    for j, pidx in enumerate(range(n - cols, n)):
        v = value_for(toks, pidx)
        ms = float(np.mean(v ** 2))
        cos = (u[j] @ v) / (np.linalg.norm(u[j], axis=1) * np.linalg.norm(v))
        r = np.sqrt(np.mean(u[j] ** 2, axis=1))
        g = solve_gate(r, ms)
        model = g[:, None] * v[None, :] / np.sqrt(g[:, None] ** 2 * ms + E.EPS)
        model_err = np.linalg.norm(u[j] - model, axis=1) / np.linalg.norm(u[j], axis=1)
        ctrl = {}
        for variant in ("swap_predecessors", "multipliers_reversed", "shift_one"):
            vc = value_for(toks, pidx, variant)
            ctrl[variant] = float(np.mean((u[j] @ vc) / (np.linalg.norm(u[j], axis=1) * np.linalg.norm(vc))))
        out["positions"].append({
            "position": pidx, "token": E.piece(toks[pidx]),
            "context_pieces": [E.piece(t) for t in E.contexts([toks[pidx]], toks[:pidx])[0]],
            "rms_value": float(np.sqrt(ms)),
            "cos_per_stream": cos.tolist(), "rms_after_gamma": r.tolist(),
            "implied_gate": g.tolist(), "eps_model_rel_err": model_err.tolist(),
            "control_mean_cos": ctrl,
        })
    return out


def main():
    rep = {"snapshots": [analyse(s) for s in SNAPS]}
    P = [p for s in rep["snapshots"] for p in s["positions"]]
    cos = np.array([p["cos_per_stream"] for p in P])
    err = np.array([p["eps_model_rel_err"] for p in P])
    gate = np.array([p["implied_gate"] for p in P])
    ctrl = np.array([[p["control_mean_cos"][k] for k in ("swap_predecessors", "multipliers_reversed", "shift_one")] for p in P])
    rep["summary"] = {
        "n_snapshots": len(SNAPS), "n_positions": len(P),
        "addressing_min_cos": float(cos.min()), "addressing_median_1_minus_cos": float(np.median(1 - cos)),
        "eps_model_max_rel_err": float(err.max()), "eps_model_median_rel_err": float(np.median(err)),
        "controls_max_mean_cos": float(ctrl.max()), "controls_median_mean_cos": float(np.median(ctrl)),
        "implied_gate_median_by_stream": np.median(gate, axis=0).tolist(),
        "implied_gate_range_by_stream": [gate.min(axis=0).tolist(), gate.max(axis=0).tolist()],
    }
    C.write_json(C.RESULTS / "engram_native_verification.json", rep, __file__)
    for k, v in rep["summary"].items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
