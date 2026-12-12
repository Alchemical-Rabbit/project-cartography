"""Figures for engram_census/REPORT.md, drawn only from results/*.json (no recomputation).

Palette: the reference categorical slots 1-4 already validated for Cartography I (light mode);
identity is never colour-alone (direct labels / legends), sequential = single blue ramp.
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402

CAT = ["#257de0", "#f47230", "#00b894", "#f2a600"]
MARK = ["o", "s", "^", "D"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f2f7fe", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#0f4a96", "#0e3d7e"])
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150,
                     "savefig.bbox": "tight", "legend.frameon": False})


def R(n):
    return json.loads((CC.RESULTS / n).read_text())


def title(ax, t):
    ax.set_title(t, loc="left", fontsize=9, color=TEXT)


def fig_concentration():
    c = R("coverage_curves.json")["curves"]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.1), gridspec_kw={"wspace": 0.3})
    names = [("assays:all", "computational assays"), ("historical:all", "historical Vivisection"), ("reference:all", "reference prose + code")]
    for i, (g, lab) in enumerate(names):
        for j, order in enumerate(("bigram", "trigram")):
            cv = c[g]["event"][order]
            x, y = np.asarray(cv["fraction_of_distinct"]), np.asarray(cv["lookup_share"])
            ax[j].plot(x, y, color=CAT[i], lw=2, label=lab)
            k = np.searchsorted(x, 0.01)
            if k < len(y):
                ax[j].plot(x[k], y[k], MARK[i], color="white", mec=CAT[i], mew=2, ms=7)
    for j, order in enumerate(("bigram", "trigram")):
        ax[j].set_xscale("log")
        ax[j].set_xlim(1e-5, 1)
        ax[j].set_ylim(0, 1.01)
        ax[j].set_xlabel(f"top fraction of observed distinct {order} rows (log)")
        ax[j].set_ylabel("share of lookup events")
        title(ax[j], f"{order.capitalize()} heads: cumulative lookup share (markers at top 1%)")
    ax[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3, fontsize=8)
    fig.savefig(CC.FIGURES / "concentration.png")
    plt.close(fig)


def fig_ple25_regions():
    cov = R("ple25_coverage.json")
    rows = []
    for s in ("assays", "historical"):
        for r, v in cov["regions"][s].items():
            if v and not r.startswith("__") and v["positions"] >= 5000:
                rows.append((f"{s}: {r.replace('_', ' ')}", v["event_retained"], v["all16_retained"], v["positions"]))
    for g, lab in (("reference:ref_prose", "reference: prose (WikiText-2 test)"), ("reference:ref_python", "reference: Python stdlib"),
                   ("reference:ref_javascript", "reference: JavaScript (npm)")):
        v = cov["groups"][g]
        rows.append((lab, v["event_retained"], v["all16_retained"], v["positions"]))
    rows.sort(key=lambda r: r[1])
    fig, ax = plt.subplots(figsize=(7.2, 0.26 * len(rows) + 1.0))
    y = np.arange(len(rows))
    ax.axvline(0.25, color=TEXT2, lw=1, ls="--")
    ax.text(0.258, -0.6, "uniform 25% per head", color=TEXT2, fontsize=7.5, va="center")
    for i, (lab, ev, a16, n) in enumerate(rows):
        ax.plot([a16, ev], [i, i], color=GRID, lw=2, zorder=1)
        ax.plot(a16, i, "s", color=CAT[1], ms=7, mec="white", mew=1, zorder=3)
        ax.plot(ev, i, "o", color=CAT[0], ms=5.5, mec="white", mew=1, zorder=4)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=7.5)
    ax.set_ylim(-1.1, len(rows) - 0.4)
    ax.set_xlim(-0.02, 1.04)
    ax.set_xlabel("share retained by the published PLE25 bitmap")
    ax.plot([], [], "o", color=CAT[0], label="lookup events retained")
    ax.plot([], [], "s", color=CAT[1], label="positions with all 16 rows retained")
    ax.legend(loc="lower right", fontsize=8)
    title(ax, "PLE25 keeps chat scaffolding and prose; assay content sits at the uniform rate")
    fig.savefig(CC.FIGURES / "ple25_coverage.png")
    plt.close(fig)


def fig_retention():
    rs = R("retention_sim.json")
    targets = [("assays:all", "assays (held-out pairs)"), ("historical:all", "historical (held-out items)"),
               ("reference:ref_prose", "reference prose (held-out articles)")]
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True, gridspec_kw={"wspace": 0.12})
    B = [0.01, 0.05, 0.10, 0.25, 0.50]
    for k, (t, lab) in enumerate(targets):
        cur = rs["targets"][t]["curves"]
        series = [("per_head", "frequency-ranked per head (pooled dev)"), ("cross_task", "ranked on other populations only"),
                  ("random", "uniform random rows (5 seeds)")]
        for i, (key, sl) in enumerate(series):
            y = [cur[f"full_table|{b}"][key]["event"]["mean"] if key == "random" else cur[f"full_table|{b}"][key]["event"] for b in B]
            ax[k].plot(B, y, color=CAT[i], lw=2, marker=MARK[i], ms=6, mec="white", mew=1, label=sl)
        p = cur["full_table|0.25"]["ple25"]["event"]
        ax[k].plot(0.25, p, "D", color=CAT[3], ms=8, mec=TEXT, mew=0.8, label="published PLE25 bitmap")
        ax[k].set_xscale("log")
        ax[k].set_xticks(B, ["1%", "5%", "10%", "25%", "50%"])
        ax[k].set_ylim(0, 1.02)
        ax[k].set_xlabel("retained rows (fraction of the full table)")
        title(ax[k], lab)
    ax[0].set_ylabel("held-out lookup events retained")
    ax[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=8)
    fig.savefig(CC.FIGURES / "retention.png")
    plt.close(fig)


def fig_surface():
    sf = R("surface_forms.json")["families"]
    order = ["semantic_minimal", "construction_slice", "construction_constructor", "rename_k0", "format_doctest",
             "channel_chat_nothink", "python_to_js"]
    labels = {"semantic_minimal": "minimal-pair edit (answer changes)", "construction_slice": "copy via slice (same answer)",
              "construction_constructor": "copy via list() (same answer)", "rename_k0": "identifier rename (same answer)",
              "format_doctest": "comment → doctest format", "channel_chat_nothink": "raw → chat channel",
              "python_to_js": "Python → JavaScript"}
    fams = [("list_state", "aliasing / copying"), ("variable_tracing", "variable tracing"), ("kv_lookup", "dict lookup")]
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    y = np.arange(len(order))
    for i, (f, lab) in enumerate(fams):
        xs = [sf[f][t]["pooled_V_lookups_on_rows_absent_from_O"]["mean"] if t in sf[f] else np.nan for t in order]
        ax.plot(xs, y + (i - 1) * 0.18, MARK[i], color=CAT[i], ms=7, mec="white", mew=1, label=lab)
    ax.set_yticks(y, [labels[t] for t in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.set_xlabel("share of the variant's lookups on rows absent from the original")
    ax.legend(loc="upper right", fontsize=8)
    title(ax, "Answer-preserving surface edits move more addresses than answer-changing edits")
    fig.savefig(CC.FIGURES / "surface_forms.png")
    plt.close(fig)


def fig_overlap():
    p = CC.RESULTS / "overlap.json"
    if not p.exists():
        return
    ov = json.loads(p.read_text())["matched"]["content_only"]["1000"]["trigram"]
    names = list(ov)
    M = np.array([[np.nan if ov[a][b] is None else ov[a][b]["mean"] for b in names] for a in names])
    vmax = float(np.nanmax(M))
    fig, ax = plt.subplots(figsize=(7.8, 6.6))
    im = ax.imshow(M, cmap=BLUES, vmin=0, vmax=vmax)
    lab = [n.replace("_", " ") for n in names]
    ax.set_xticks(range(len(names)), lab, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(names)), lab, fontsize=7.5)
    ax.grid(False)
    for i in range(len(names)):
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, edgecolor=TEXT, lw=0.8))
        for j in range(len(names)):
            if np.isnan(M[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", fontsize=5.5, color=TEXT2)
            elif M[i, j] >= 0.03:
                ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if M[i, j] > 0.55 * vmax else TEXT)
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("Jaccard of distinct trigram rows")
    title(ax, "Trigram-row overlap between task categories, content tokens only\n"
              "1,000-position samples of whole independent origins, mean of 24 draws;\n"
              "boxed diagonal = two samples from disjoint origins of the same category")
    fig.savefig(CC.FIGURES / "overlap.png")
    plt.close(fig)


def main():
    CC.FIGURES.mkdir(exist_ok=True)
    fig_concentration()
    fig_ple25_regions()
    fig_retention()
    fig_surface()
    fig_overlap()
    print(sorted(p.name for p in CC.FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
