"""Figures for REPORT.md, drawn only from results/*.json (no recomputation).

Palette: reference categorical slots 1-4 (validated light mode, adjacent pairs; contrast WARN relieved by
direct labels + the numeric tables in REPORT.md). Sequential: single blue ramp.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402

STREAM = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARK = ["o", "s", "^", "D"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False})
R = lambda n: json.load(open(C.RESULTS / n))


def fig_engram():
    g = R("engram_gates_population.json")["summary"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.9), gridspec_kw={"wspace": 0.45})
    for s in range(4):
        qs = g["gate_quantiles_by_stream"][str(s)]
        ax[0].plot([qs["5"], qs["95"]], [s, s], color=STREAM[s], lw=2, solid_capstyle="round")
        ax[0].plot([qs["25"], qs["75"]], [s, s], color=STREAM[s], lw=6, solid_capstyle="round")
        ax[0].plot(qs["50"], s, MARK[s], color="white", mec=STREAM[s], ms=8, mew=2)
        ax[0].text(qs["95"] * 1.5, s, f"s{s}  median {qs['50']:.4f}", va="center", color=TEXT, fontsize=8)
    ax[0].set_xscale("log"); ax[0].set_xlim(8e-5, 10); ax[0].set_yticks([]); ax[0].invert_yaxis()
    ax[0].set_xlabel("native Engram context gate g_s (log)")
    ax[0].set_title("Gate is nearly closed in every stream\n6,445 archived positions (5–95% / IQR / median)", loc="left", fontsize=9, color=TEXT)
    cv = g["conv_vs_gated_at_last_position"]
    x = np.arange(4); w = 0.38
    ax[1].bar(x - w / 2 - 0.01, cv["rms_gated_term_median"], w, color=STREAM, alpha=0.45, label="gated direct term  g_s·v")
    ax[1].bar(x + w / 2 + 0.01, cv["rms_conv_out_median"], w, color=STREAM, label="conv branch output")
    ax[1].axhline(0.0122, color=TEXT2, lw=1, ls="--")
    ax[1].text(3.55, 0.0124, "token-embedding RMS", ha="right", va="bottom", color=TEXT2, fontsize=8)
    ax[1].set_xticks(x, [f"stream {s}" for s in range(4)]); ax[1].set_ylabel("median RMS added to residual")
    ax[1].set_title("Conv branch carries most of the Engram write\n(light = gated term, solid = conv output)", loc="left", fontsize=9, color=TEXT)
    ax[1].grid(axis="x", visible=False)
    fig.savefig(C.FIGURES / "engram_gates.png"); plt.close(fig)


def fig_stream_depth():
    d = R("streams_structure.json")
    pts = {7: d["phase3"]["7"], 19: d["phase3"]["19"], 23: d["phase7o"]["discovery"]["23"],
           31: d["phase3"]["31"], 34: d["phase7o"]["discovery"]["34"], 39: d["phase3"]["39"]}
    L = sorted(pts)
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.0), gridspec_kw={"wspace": 0.3})
    for s in range(4):
        y = [pts[l]["rms_by_stream"][str(s)]["50"] for l in L]
        v = [pts[l]["variance_fraction_by_stream"][s] for l in L]
        ax[0].plot(L, y, color=STREAM[s], lw=2, marker=MARK[s], ms=6, mec="white", mew=1)
        ax[0].text(39.8, y[-1] * {0: 0.85, 1: 1.12, 2: 0.9, 3: 1.0}[s], f"s{s}", color=TEXT, va="center", fontsize=8)
        ax[1].plot(L, v, color=STREAM[s], lw=2, marker=MARK[s], ms=6, mec="white", mew=1, label=f"stream {s}")
    ax[0].set_yscale("log"); ax[0].set_xlabel("captured depth (l_last-L)"); ax[0].set_ylabel("median per-stream RMS (log)")
    ax[0].set_title("Stream magnitudes diverge with depth", loc="left", fontsize=9, color=TEXT)
    ax[1].set_xlabel("captured depth (l_last-L)"); ax[1].set_ylabel("share of across-frame variance")
    ax[1].set_title("Variance concentrates in stream 1 mid-depth", loc="left", fontsize=9, color=TEXT)
    ax[1].legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8)
    for a in ax:
        a.set_xticks(L)
    fig.text(0.01, -0.2, "Depths 7/19/31/39: Phase III/IV captures (775 frames). Depths 23/34: Phase VII-O discovery (12,178 frames).",
             color=TEXT2, fontsize=7.5)
    fig.savefig(C.FIGURES / "stream_depth.png"); plt.close(fig)


def fig_hc():
    d = R("hc_pathways.json")["reconstruction"]
    rows = [("blk 8 attn", "phase3_attn_read_blk8_from_l_last-7"), ("blk 20 attn", "phase3_attn_read_blk20_from_l_last-19"),
            ("blk 24 attn", "phase7o_discovery_attn_read_blk24_from_l_last-23"), ("blk 32 attn", "phase3_attn_read_blk32_from_l_last-31"),
            ("blk 35 attn", "phase7o_discovery_attn_read_blk35_from_l_last-34"), ("final head", "phase3_final_head_from_l_last-39")]
    W = np.full((len(rows), 4), np.nan); Sh = np.zeros((len(rows), 4))
    for i, (_, k) in enumerate(rows):
        for s in range(4):
            Sh[i, s] = d[k]["read_share_by_stream"][str(s)]["50"]
            if "write_weight_by_stream" in d[k]:
                W[i, s] = d[k]["write_weight_by_stream"][str(s)]["50"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), gridspec_kw={"wspace": 0.08})
    for a, M, title, vmax in ((ax[0], Sh, "Read: median share of the mixed input", 0.65),
                              (ax[1], W, "Write: median weight 2·sigmoid(inject_s)", 2.0)):
        im = a.imshow(np.nan_to_num(M, nan=0), cmap=BLUES, vmin=0, vmax=vmax, aspect="auto")
        for i in range(M.shape[0]):
            for s in range(4):
                if np.isnan(M[i, s]):
                    a.text(s, i, "—", ha="center", va="center", color=TEXT2, fontsize=8)
                else:
                    a.text(s, i, f"{M[i, s]:.2f}", ha="center", va="center", fontsize=8,
                           color="white" if M[i, s] > 0.55 * vmax else TEXT)
        a.set_xticks(range(4), [f"s{s}" for s in range(4)]); a.set_yticks(range(len(rows)), [r for r, _ in rows])
        a.grid(False); a.set_title(title, loc="left", fontsize=9, color=TEXT)
        for sp in a.spines.values():
            sp.set_visible(False)
    ax[1].set_yticks(range(len(rows)), [""] * len(rows))
    fig.text(0.01, -0.04, "CPU F64 reconstruction from exact captured residuals (validated: final head reproduces 775/775 native top tokens). "
             "Final head has no write.", color=TEXT2, fontsize=7.5)
    fig.savefig(C.FIGURES / "hc_read_write.png"); plt.close(fig)


def fig_timescales():
    d = R("recurrent_timescales.json")
    rec = [il for il in range(40) if (il + 1) % 4 != 0]
    H = np.array([d["static"][str(il)]["halflife_at_alpha0"] for il in rec])
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.6), gridspec_kw={"width_ratios": [1.5, 1], "wspace": 0.45})
    im = ax[0].imshow(np.log10(H), cmap=BLUES, aspect="auto", vmin=-2, vmax=5)
    ax[0].set_yticks(range(len(rec))[::3], [str(rec[i]) for i in range(len(rec))][::3])
    ax[0].set_xlabel("value head"); ax[0].set_ylabel("GDN layer"); ax[0].grid(False)
    cb = fig.colorbar(im, ax=ax[0], fraction=0.04); cb.set_label("log10 static half-life (tokens)", color=TEXT)
    ax[0].set_title("Static half-life at alpha=0: every layer spans orders of magnitude", loc="left", fontsize=9, color=TEXT)
    st = np.array(d["static"]["24"]["halflife_at_alpha0"])
    re = np.array(d["realised"]["blk24_phase7o_discovery"]["halflife_median_by_head"])
    ax[1].loglog(st, re, "o", color=STREAM[0], ms=6, mec="white", mew=1)
    lim = [min(st.min(), re.min()) / 2, max(st.max(), re.max()) * 2]
    ax[1].plot(lim, lim, color=TEXT2, lw=1, ls="--"); ax[1].text(lim[1], lim[1] * 0.6, "static = realised", ha="right", color=TEXT2, fontsize=8)
    rho = d["realised"]["blk24_phase7o_discovery"]["spearman_static_h0_vs_realised_halflife"]
    ax[1].set_xlabel("static half-life, block 24 (tokens)"); ax[1].set_ylabel("median realised half-life")
    ax[1].set_title(f"Block 24, 32 heads, 12,178 Phase VII-O frames\nSpearman {rho:.2f}; realised ≈ 2.3× longer", loc="left", fontsize=9, color=TEXT)
    fig.savefig(C.FIGURES / "recurrent_timescales.png"); plt.close(fig)


def main():
    C.FIGURES.mkdir(exist_ok=True)
    fig_engram(); fig_stream_depth(); fig_hc(); fig_timescales()
    print(sorted(p.name for p in C.FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
