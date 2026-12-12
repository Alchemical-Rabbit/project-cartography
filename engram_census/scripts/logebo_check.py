"""§20 LoGebo addendum: static checks that the comparison needs (no persona / steering / shutdown work).

  1  layer-0 attention inject row l2 per stream (Q4 and BF16), tensor types
  2  output_hc_norm (LM-head read) RMS per stream
  3  MTP head (blk.40.nextn.hc_head_norm) RMS per stream: our checkpoint (Unsloth main) and the
     earlier Unsloth revision 00b08184 (PLE25's source), the latter from cached byte windows
  4  block-0 attention write weights w_s = 2 sigmoid(inject_s) for real tokens. At block 0 every
     stream holds the token embedding (the Engram enters at block 1), so these weights are exact
     token-only static quantities; they are weighted by token frequency over the census corpora.

Output: results/logebo_check.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import census_common as CC  # noqa: E402
import census_stats as ST  # noqa: E402
import gguf_head  # noqa: E402

C = CC.C
sys.path.insert(0, str(CC.CARTO / "scripts"))
import hc_pathways as HP  # noqa: E402

COORD = {"l0_inject_row_l2": [7.352371, 7.136916, 8.118317, 0.369612],
         "lm_head_norm_rms": [4.331941, 2.319326, 3.321432, 4.335721],
         "mtp_norm_rms": [4.557024, 2.888944, 4.455897, 5.514809]}
LOGEBO = {"checkpoint": "Qwen4-35B-A3B-UD-IQ2_XXS (Unsloth), llama.cpp aa16847+ Metal",
          "l0_inject_row_l2": [7.348, 7.134, 8.117, 0.363],
          "lm_head_norm_rms": [4.3319, 2.3193, 3.3214, 4.3357],
          "mtp_norm_rms": [4.5438, 2.8967, 4.4735, 5.5141],
          "s3_norm_plateau_L14_35": [8.53, 9.54], "norm_definition": "norm of the token-averaged state, averaged over records"}


def rms4(x):
    x = np.asarray(x, np.float64).reshape(4, -1)
    return np.sqrt((x ** 2).mean(1)).tolist()


def mtp_from_windows():
    log = json.loads((CC.EXTERNAL / "fetch_log.json").read_text())
    head = gguf_head.parse((CC.EXTERNAL / "unsloth" / "shard1_00b08184.head32M.bin").read_bytes())
    t = next(x for x in head["tensors"] if x["name"] == "blk.40.nextn.hc_head_norm.weight")
    a0, n = t["abs_offset"], t["n_bytes"]
    buf = bytearray(n)
    have = np.zeros(n, bool)
    for w in log["windows"]:
        if w["tensor"] != t["name"]:
            continue
        a, b = w["range"]
        data = (CC.EXTERNAL / "unsloth" / "windows" / f"{a}_{b}.bin").read_bytes()
        lo = a - a0
        buf[lo:lo + len(data)] = data[:max(0, min(len(data), n - lo))]
        have[lo:lo + len(data)] = True
    out = {"type": t["type"], "ne": t["ne"], "bytes": n, "bytes_covered": int(have.sum())}
    if have.all() and t["type"] == "F32":
        out["rms"] = rms4(np.frombuffer(bytes(buf), "<f4"))
    return out


def main() -> None:
    res = {"coordinator": COORD, "logebo_reported": LOGEBO, "ours": {}}
    for src in ("q4", "bf16"):
        w = HP.hc_weights("blk.0.hc_attn", "attn")  if src == "q4" else None
        if src == "q4":
            inj = w["inject"]
        else:
            di = C.tensor_f32("blk.0.hc_attn_down_inject.weight", "bf16").astype(np.float64)
            inj = di[-4:]
        res["ours"][f"{src}_l0_inject_row_l2"] = np.linalg.norm(inj, axis=1).tolist()
        res["ours"][f"{src}_lm_head_norm_rms"] = rms4(C.tensor_f32("output_hc_norm.weight", src))
        res["ours"][f"{src}_mtp_norm_rms"] = rms4(C.tensor_f32("blk.40.nextn.hc_head_norm.weight", src))
    res["ours"]["types_q4"] = {n: C.tensor_type(n, "q4") for n in ("blk.0.hc_attn_down_inject.weight", "output_hc_norm.weight",
                                                                    "blk.40.nextn.hc_head_norm.weight", "token_embd.weight")}
    res["unsloth_00b08184_mtp_norm"] = mtp_from_windows()
    # block-0 write weights for real tokens
    toks = np.concatenate([np.asarray(ST.store(s)["arr"]["tokens"]) for s in ("assays", "historical", "reference")])
    u, c = np.unique(toks, return_counts=True)
    emb = C.tensor_rows_f32("token_embd.weight", u, "q4").astype(np.float64)
    X = np.repeat(emb[:, None, :], 4, axis=1)
    w = HP.hc_weights("blk.0.hc_attn", "attn")
    r = HP.read(X, w)
    ww = r["write_w"]                                   # [n_tokens, 4]
    wt = c / c.sum()

    def wq(x, ps=(1, 5, 25, 50, 75, 95, 99)):
        o = np.argsort(x)
        cw = np.cumsum(wt[o])
        return {str(p): float(x[o][np.searchsorted(cw, p / 100)]) for p in ps}

    res["block0_attn_write_weight"] = {
        "tokens": int(u.size), "events": int(c.sum()),
        "frequency_weighted_quantiles_by_stream": {s: wq(ww[:, s]) for s in range(4)},
        "frequency_weighted_mean_by_stream": (wt @ ww).tolist(),
        "inject_logit_abs_max_by_stream": np.abs(np.log(ww / (2 - ww))).max(0).tolist(),
        "note": "w = 2 sigmoid(inject); inject = W_inject RMSNorm(x) gamma / 4 with x = token embedding in every stream"}
    CC.write_json(CC.RESULTS / "logebo_check.json", res, script=__file__)
    print(json.dumps({k: v for k, v in res["ours"].items()}, indent=0)[:1500])
    print("unsloth 00b08184 mtp", res["unsloth_00b08184_mtp_norm"])
    print("block0 write mean", np.round(res["block0_attn_write_weight"]["frequency_weighted_mean_by_stream"], 4))
    for s in range(4):
        print(s, {k: round(v, 4) for k, v in res["block0_attn_write_weight"]["frequency_weighted_quantiles_by_stream"][s].items()})


if __name__ == "__main__":
    main()
