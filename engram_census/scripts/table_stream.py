"""One bounded streaming pass over the full stock Engram table (IQ4_NL, 160,003,584 x 128).

Never materialises the table: memory-maps the shard and dequantises 1M-row blocks in
worker processes. Per hash head (and for the 498 converter padding rows) it accumulates:
  * row count, sum vector, sum of squared values, row-norm histogram (log bins);
  * the same sums split by the PLE25 retention bitmap (retained vs omitted buckets),
    so the three candidate "head means" (all rows / retained / omitted) are exact.

Output: data/head_stats.npz, results/table_head_stats.json
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402

import gguf  # noqa: E402  (pinned gguf-py via carto_common)

SHARD2 = CC.C.Q4_SHARDS[1]
TABLE_ROWS = 160003584
ROW_BYTES = 72
BLOCK = 1 << 20
BITS = CC.EXTERNAL / "ple25" / "donor-tool-prompts-25.bits"
NORM_EDGES = np.geomspace(1e-3, 10.0, 81)


def _table():
    _, t = CC.C.tensor_index("q4")["per_layer_token_embd.weight"]
    return np.memmap(SHARD2, np.uint8, "r", offset=int(t.data_offset), shape=(TABLE_ROWS, ROW_BYTES))


def _bits():
    raw = np.fromfile(BITS, np.uint8)
    return np.unpackbits(raw, bitorder="little")[:CC.HASH_ROWS].astype(bool)


def work(a: int):
    tab = _table()
    b = min(a + BLOCK, TABLE_ROWS)
    x = gguf.quants.dequantize(np.array(tab[a:b]), gguf.GGMLQuantizationType.IQ4_NL).reshape(b - a, 128)
    x = x.astype(np.float64)
    rows = np.arange(a, b)
    head = np.where(rows < CC.HASH_ROWS, CC.head_of_row(np.minimum(rows, CC.HASH_ROWS - 1)), 16)
    kept = np.zeros(b - a, bool)
    hb = rows < CC.HASH_ROWS
    kept[hb] = _bits()[rows[hb]]
    nrm = np.linalg.norm(x, axis=1)
    out = {}
    for h in np.unique(head):
        m = head == h
        d = {"n": int(m.sum()), "sum": x[m].sum(0), "sumsq": (x[m] ** 2).sum(0),
             "hist": np.histogram(np.clip(nrm[m], NORM_EDGES[0], NORM_EDGES[-1] * 0.999), NORM_EDGES)[0],
             "norm_sum": nrm[m].sum(), "norm_sq_sum": (nrm[m] ** 2).sum()}
        for tag, mm in (("kept", m & kept), ("drop", m & ~kept)):
            d[f"n_{tag}"] = int(mm.sum())
            d[f"sum_{tag}"] = x[mm].sum(0)
            d[f"norm_sum_{tag}"] = nrm[mm].sum()
        out[int(h)] = d
    return out


def main() -> None:
    starts = list(range(0, TABLE_ROWS, BLOCK))
    acc = {}
    with ProcessPoolExecutor(32) as ex:
        for part in ex.map(work, starts, chunksize=2):
            for h, d in part.items():
                if h not in acc:
                    acc[h] = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in d.items()}
                else:
                    for k, v in d.items():
                        acc[h][k] = acc[h][k] + v
    H = sorted(acc)
    mean = np.stack([acc[h]["sum"] / acc[h]["n"] for h in H])
    mean_kept = np.stack([acc[h]["sum_kept"] / max(1, acc[h]["n_kept"]) for h in H])
    mean_drop = np.stack([acc[h]["sum_drop"] / max(1, acc[h]["n_drop"]) for h in H])
    var = np.stack([acc[h]["sumsq"] / acc[h]["n"] for h in H]) - mean ** 2
    np.savez(CC.DATA / "head_stats.npz", heads=np.array(H), mean=mean, mean_kept=mean_kept, mean_drop=mean_drop,
             var=var, hist=np.stack([acc[h]["hist"] for h in H]), norm_edges=NORM_EDGES)
    js = {}
    for i, h in enumerate(H):
        d = acc[h]
        rms_norm = float(np.sqrt(d["norm_sq_sum"] / d["n"]))
        js["padding" if h == 16 else str(h)] = {
            "rows": d["n"], "retained_ple25": d["n_kept"], "omitted_ple25": d["n_drop"],
            "mean_row_norm": float(d["norm_sum"] / d["n"]), "rms_row_norm": rms_norm,
            "norm_of_head_mean": float(np.linalg.norm(mean[i])),
            "head_mean_norm_over_mean_row_norm": float(np.linalg.norm(mean[i]) / (d["norm_sum"] / d["n"])),
            "mean_row_norm_retained": float(d["norm_sum_kept"] / max(1, d["n_kept"])),
            "mean_row_norm_omitted": float(d["norm_sum_drop"] / max(1, d["n_drop"])),
            "per_dim_variance_mean": float(var[i].mean()),
        }
    CC.write_json(CC.RESULTS / "table_head_stats.json",
                  {"table": {"rows": TABLE_ROWS, "hash_rows": CC.HASH_ROWS, "type": "IQ4_NL", "row_dim": 128,
                             "source": str(SHARD2)}, "per_head": js,
                   "method": "full streaming pass, 1M-row blocks, float64 accumulation"}, script=__file__)
    for k, v in js.items():
        print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
