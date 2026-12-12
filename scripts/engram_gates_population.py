"""Priority 2 — recover native Engram context gates from every archived native state snapshot.

For each snapshot the Engram conv history holds the conv input of the last 9 positions,
x_s = g_s v / sqrt(g_s^2 ms(v) + eps) * gamma_conv_s, from which the context gate g_s of each
stream is solved exactly (validated in engram_verify_native.py).  Positions are deduplicated by
the hash of their complete token prefix, so sibling snapshots of one trajectory contribute each
position once.  This is descriptive: positions from one trajectory are dependent, and every
snapshot comes from the stock UD-Q4_K_M runs of Phases IV-VI (mostly CUDA).

Also reported per position: r_s = rms(x_s / gamma_conv_s), the fraction of the unit-normalised
static value that reaches the (ungated) conv branch, and the RMS of the gated direct term g_s v.
For the last position of each snapshot, the conv output is computed from the three history taps
(t, t-3, t-6) plus the t-9 tap rebuilt from its static value with the median r of that stream
(flagged approximate).

Output: results/engram_gates_population.json
"""
from __future__ import annotations

import collections
import hashlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402
import engram as E  # noqa: E402
import native_state as N  # noqa: E402


def token_class(t: int) -> str:
    if t >= 248044:
        return "special"
    s = E.vocab_pieces()[t]
    core = s.replace("Ġ", "").replace("Ċ", "\n")
    if core == "" or set(core) <= {"\n", " "}:
        return "whitespace/newline"
    if core.isdigit():
        return "digits"
    if all(not ch.isalnum() for ch in core):
        return "punct/symbol"
    if core.isalpha():
        return "word" if len(core) > 1 else "single_letter"
    return "mixed"


def main():
    files = sorted((C.SNAP / "phase4").glob("*.llama")) + sorted((C.SNAP / "phase5").glob("*.llama")) + \
        sorted((C.SNAP / "phase6" / "primed").glob("*.llama"))
    gconv = E.weights()["norm_conv"].astype(np.float64)
    wv = E.weights()["value"].T.astype(np.float64)
    convw = E.weights()["conv"].reshape(E.HC, E.N_EMBD, 4).astype(np.float64)
    vcache: dict = {}

    def value_of(ctx):
        key = tuple(ctx)
        if key not in vcache:
            e = E.embed(E.rows_for_ctx(ctx)[None, :])[0].astype(np.float64)
            vcache[key] = e @ wv
        return vcache[key]

    seen = set()
    recs = []
    conv_recs = []
    for i, f in enumerate(files):
        d = N.read_light(str(f))
        toks = [int(t) for t in d["tokens"]]
        if np.any(d["pos"] != np.arange(len(toks))):
            continue  # non-contiguous cells: skip (none expected)
        hist = d["ple_history"].T.reshape(-1, E.HC, E.N_EMBD).astype(np.float64)
        cols = hist.shape[0]
        n = len(toks)
        u_all, v_all, r_all = [], [], []
        for j, pidx in enumerate(range(n - cols, n)):
            ctx = E.contexts([toks[pidx]], toks[:pidx])[0]
            v = value_of(ctx)
            u = hist[j] / gconv
            ms = float(np.mean(v ** 2))
            r = np.sqrt(np.mean(u ** 2, axis=1))
            g = np.sqrt(E.EPS * np.clip(r, 0, 1 - 1e-12) ** 2 / (ms * (1 - np.clip(r, 0, 1 - 1e-12) ** 2)))
            cos = (u @ v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v))
            u_all.append(u); v_all.append(v); r_all.append(r)
            key = hashlib.sha1(np.asarray(toks[:pidx + 1], np.int32).tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            recs.append({
                "phase": f.parent.name if f.parent.name != "primed" else "phase6",
                "snapshot": f.name, "position": pidx, "token": toks[pidx], "class": token_class(toks[pidx]),
                "gate": g.tolist(), "r": r.tolist(), "rms_value": float(np.sqrt(ms)),
                "rms_gated_term": (g * np.sqrt(ms)).tolist(), "min_cos": float(cos.min()),
            })
        # approximate conv output at the last position (taps t, t-3, t-6 native; t-9 rebuilt)
        if n >= 10:
            P = n - 1
            rP9 = np.median(np.stack(r_all), axis=0)
            ctx9 = E.contexts([toks[P - 9]], toks[:P - 9])[0]
            v9 = value_of(ctx9)
            x9 = (rP9[:, None] * v9[None, :] / np.sqrt(np.mean(v9 ** 2))) * gconv
            taps = {0: x9, 1: hist[cols - 7], 2: hist[cols - 4], 3: hist[cols - 1]}   # k: x[t-(3-k)*3]
            acc = sum(convw[..., k] * taps[k] for k in range(4))
            conv_out = acc / (1 + np.exp(-acc))
            gated = recs[-1]["gate"] if recs and recs[-1]["snapshot"] == f.name and recs[-1]["position"] == P else None
            g_last = np.array(gated) if gated is not None else None
            vP = v_all[-1]
            conv_recs.append({
                "snapshot": f.name, "position": P,
                "rms_conv_out": np.sqrt(np.mean(conv_out ** 2, axis=1)).tolist(),
                "rms_gated_term": (g_last * np.sqrt(np.mean(vP ** 2))).tolist() if g_last is not None else None,
            })
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(files)} files, {len(recs)} unique positions", flush=True)

    G = np.array([r["gate"] for r in recs])
    R = np.array([r["r"] for r in recs])
    q = lambda a: {p: float(np.quantile(a, p / 100)) for p in (1, 5, 25, 50, 75, 95, 99)}
    by_class = collections.defaultdict(list)
    for r in recs:
        by_class[r["class"]].append(r["gate"])
    summary = {
        "n_files": len(files), "n_unique_positions": len(recs),
        "min_cos_all": float(min(r["min_cos"] for r in recs)),
        "gate_quantiles_by_stream": {s: q(G[:, s]) for s in range(4)},
        "r_quantiles_by_stream": {s: q(R[:, s]) for s in range(4)},
        "log_gate_corr_between_streams": np.corrcoef(np.log(G).T).tolist(),
        "gate_median_by_class": {k: {"n": len(v), "median": np.median(np.array(v), axis=0).tolist()} for k, v in by_class.items()},
        "fraction_gate_above_0.5": (G > 0.5).mean(axis=0).tolist(),
        "fraction_gate_above_0.1": (G > 0.1).mean(axis=0).tolist(),
    }
    CR = [c for c in conv_recs if c["rms_gated_term"] is not None]
    if CR:
        co = np.array([c["rms_conv_out"] for c in CR]); ga = np.array([c["rms_gated_term"] for c in CR])
        summary["conv_vs_gated_at_last_position"] = {
            "n": len(CR), "rms_conv_out_median": np.median(co, axis=0).tolist(),
            "rms_gated_term_median": np.median(ga, axis=0).tolist(),
            "ratio_conv_over_gated_median": np.median(co / ga, axis=0).tolist(),
        }
    # top / bottom gate contexts for stream 3 (descriptive)
    order = np.argsort(G[:, 3])
    summary["lowest_gate_s3"] = [(E.piece(recs[k]["token"]), recs[k]["gate"]) for k in order[:15]]
    summary["highest_gate_s3"] = [(E.piece(recs[k]["token"]), recs[k]["gate"]) for k in order[-15:]]
    C.write_json(C.RESULTS / "engram_gates_population.json",
                 {"summary": summary, "positions": recs, "conv_last_position": conv_recs}, __file__)
    for k, v in summary.items():
        print(k, v)


if __name__ == "__main__":
    main()
