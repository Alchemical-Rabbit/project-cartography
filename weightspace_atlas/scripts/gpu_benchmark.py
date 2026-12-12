"""Theta-1B GPU benchmark and CPU/GPU agreement (user-authorized; PROTOCOL.md §10 item 14).

The user explicitly authorized running the Theta-1B *encoder* on the idle RTX 4090 (Astra not using it) and
asked for the speedup over CPU. Qwen4 is still never executed; only Theta runs on the GPU. The frozen
protocol and Addendum A1 specify CPU fp32, so the CPU latents remain the primary results; GPU latents are
cached separately (external/cache/1B-cuda/) and used only for timing and agreement.

  WSA_DEVICE=cuda .venv-gpu/bin/python -I scripts/gpu_benchmark.py encode   # the Addendum A1 encode set on GPU
  uv run --project . python -I scripts/gpu_benchmark.py compare             # after the CPU 1B run (CPU env)

GPU settings: strict fp32 (float32 matmul precision "highest", TF32 off), deterministic algorithms, batch 1
(identical to CPU). Timing = Theta.encode's own clock around batch_encode, synchronized, excluding windowing
(same definition as the CPU timings). Writes results/gpu_benchmark_encode.json and gpu_benchmark.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import features as F  # noqa: E402
import lape_rules as LR  # noqa: E402
import stage_d_gdn as D  # noqa: E402
import size_gdn as S  # noqa: E402

EXTRA = {"protocol_sha256": W.sha256_file(W.WSA / "PROTOCOL.md"),
         "addendum_sha256": W.sha256_file(W.WSA / "PROTOCOL_ADDENDUM_1B_GDN.md")}


def encode():
    import torch
    assert W.DEVICE == "cuda" and torch.cuda.is_available(), "run with WSA_DEVICE=cuda in the GPU env"
    t_load = time.time()
    th = TR.Theta("1B")
    t_load = time.time() - t_load
    out = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
           "float32_matmul_precision": torch.get_float32_matmul_precision(),
           "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
           "model_load_seconds": t_load, "batch_size": 1, "layers": {}}
    # warm-up (CUDA context, kernel selection) on one window pair, excluded from timings
    tens = D.layer_tensors(8)
    strs = LR.gdn_strings()
    lp = {n: th.lape_vector(strs[n.rstrip("0123456789")]) for n, _ in tens}
    w = th.encode(tens[:4], {n: lp[n] for n, _ in tens[:4]})
    out["warmup_seconds_2_windows"] = w.seconds
    # Q1 on GPU: two full encodes of layer 8 must be bit-identical
    ea = th.encode(tens, lp); eb = th.encode(tens, lp)
    out["Q1_gpu_repeat_max_abs_diff"] = float(np.abs(ea.latents - eb.latents).max())
    out["Q1_gpu_s_per_window"] = (ea.seconds + eb.seconds) / (2 * ea.latents.shape[0])
    # secondary: batch 8 throughput on the same layer (CPU used batch 1; not used for any result)
    e8 = th.encode(tens, lp, batch_size=8)
    out["layer8_batch8_s_per_window"] = e8.seconds / e8.latents.shape[0]
    out["layer8_batch8_vs_batch1_max_abs_diff"] = float(np.abs(e8.latents - ea.latents).max())
    # the 30 GDN layers (cached under external/cache/1B-cuda/gdn/)
    for L in D.GDN_LAYERS:
        lay = D.encode_layer(th, L)
        out["layers"][str(L)] = {"seconds": float(lay["seconds"]), "windows": int(lay["n_windows"])}
    # Addendum Q2/Q3 encodes of layers 8 and 24
    for L in S.QL:
        for tag, kw in (("_permk", {"tensors": D.layer_tensors(L, perm_k=S.PERM_K)}),
                        ("_permv", {"tensors": D.layer_tensors(L, perm_v=S.PERM_V)}),
                        ("_zerolape", {"zero_lape": True})):
            lay = D.encode_layer(th, L, tag=tag, **kw)
            out["layers"][f"{L}{tag}"] = {"seconds": float(lay["seconds"]), "windows": int(lay["n_windows"])}
    sec = sum(v["seconds"] for v in out["layers"].values()); win = sum(v["windows"] for v in out["layers"].values())
    out["total_encode_seconds"] = sec
    out["total_windows"] = win
    out["s_per_window"] = sec / win
    W.write_json("gpu_benchmark_encode.json", out, __file__, EXTRA)


def compare():
    g = json.loads((W.RESULTS / "gpu_benchmark_encode.json").read_text())
    qc = json.loads((W.RESULTS / "size_gdn_qualify_1B.json").read_text())
    rows = [json.loads(l) for l in (W.RESULTS / "resources.jsonl").read_text().splitlines() if l.strip()]
    res = {"gpu": {k: v for k, v in g.items() if k not in ("provenance", "layers")}, "per_layer": {}}
    cpu_s, gpu_s, win = 0.0, 0.0, 0
    lat_rel, pooled_ratio = [], []
    for key in g["layers"]:
        cp = W.CACHE / "1B" / "gdn" / f"L{key}_bf16.npz" if key.isdigit() else \
            W.CACHE / "1B" / "gdn" / f"L{key.split('_', 1)[0]}_bf16_{key.split('_', 1)[1]}.npz"
        gp = Path(str(cp).replace("/cache/1B/", "/cache/1B-cuda/"))
        c, gg = np.load(cp), np.load(gp)
        assert int(c["n_windows"]) == int(gg["n_windows"])
        cpu_s += float(c["seconds"]); gpu_s += float(gg["seconds"]); win += int(c["n_windows"])
        e = {"windows": int(c["n_windows"]), "cpu_s_per_window": float(c["seconds"]) / int(c["n_windows"]),
             "gpu_s_per_window": float(gg["seconds"]) / int(gg["n_windows"])}
        e["speedup"] = e["cpu_s_per_window"] / e["gpu_s_per_window"]
        if key.isdigit():
            Tc, Tg = S.strict(dict(c)), S.strict(dict(gg))
            d = np.linalg.norm(Tg - Tc, axis=1) / S.dbetween(Tc)
            e["strict_embedding_gpu_cpu_over_D_between_max"] = float(d.max())
            ks = [k for k in c.files if k.startswith("theta:")]
            e["max_abs_pooled_latent_diff"] = float(max(np.abs(c[k] - gg[k]).max() for k in ks))
            lat_rel.append(e["max_abs_pooled_latent_diff"]); pooled_ratio.append(float(d.max()))
        res["per_layer"][key] = e
    sp = [v["speedup"] for v in res["per_layer"].values()]
    res["summary"] = {"windows": win, "cpu_encode_seconds": cpu_s, "gpu_encode_seconds": gpu_s,
                      "cpu_s_per_window": cpu_s / win, "gpu_s_per_window": gpu_s / win,
                      "speedup_total": cpu_s / gpu_s, "speedup_per_layer_median": float(np.median(sp)),
                      "speedup_per_layer_range": [float(min(sp)), float(max(sp))],
                      "cpu_q1_s_per_window": qc["Q4_encode_s_per_window"],
                      "gpu_q1_s_per_window": g["Q1_gpu_s_per_window"],
                      "max_abs_pooled_latent_diff_gpu_vs_cpu": float(max(lat_rel)),
                      "max_strict_embedding_shift_over_D_between": float(max(pooled_ratio))}
    # P3 point estimates from GPU embeddings vs CPU embeddings (no permutation tests: agreement check only)
    y, layer, head, _ = D.targets()
    outer = layer % 5
    lay = {s: {L: np.load(W.CACHE / s / "gdn" / f"L{L}_bf16.npz") for L in D.GDN_LAYERS} for s in ("1B", "1B-cuda")}
    p3 = {}
    for variant, roles in (("primary", D.PRIMARY), ("strict", D.STRICT)):
        conv = np.array([D.head_features(lay["1B"][L], j, "conv", roles) for L, j in zip(layer, head)])
        v = {}
        for s in ("1B", "1B-cuda"):
            T = np.array([D.head_features(lay[s][L], j, "theta", roles) for L, j in zip(layer, head)])
            for name, blocks in (("theta", [T]), ("conv+theta", [conv, T])):
                pr = F.cv_predict(blocks, y, outer, layer)
                v[f"{s}|{name}"] = {"r2": F.r2(y, pr), "spearman": F.spearman(y, pr)}
        p3[variant] = v
    res["P3_point_estimates_cpu_vs_gpu_latents"] = p3
    cpu_load = [r for r in rows if r.get("script") in ("size_gdn.py", "stage_d_gdn.py") and "1B" in str(r.get("result"))]
    res["cpu_context"] = {"threads": 16, "note": "CPU 1B encodes ran while an unrelated ~24-core job shared the 64-core host "
                          "(load average 27-37 observed); CPU timings are therefore contended, as measured.",
                          "stage_a_uncontended_projection_s_per_window": 2.3, "cpu_runs": cpu_load}
    W.write_json("gpu_benchmark.json", res, __file__, EXTRA)


if __name__ == "__main__":
    {"encode": encode, "compare": compare}[sys.argv[1]]()
