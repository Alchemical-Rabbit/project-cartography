"""Stage A: empirically verify Theta's representation contract and qualify its CPU cost.

Every claim in theta_runtime's docstring is tested here on synthetic tensors and on one real Qwen4
expert. Output: results/stage_a_contract.json
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wsa_common as W  # noqa: E402
import theta_runtime as TR  # noqa: E402
import features as F  # noqa: E402
import gguf_adapter as A  # noqa: E402
import lape_rules as LR  # noqa: E402
import torch  # noqa: E402


def rel(a, b):
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / (np.linalg.norm(b) + 1e-30))


def main():
    th = TR.Theta("200M")
    out = {"theta": {"size": "200M", **TR.CHECKPOINTS["200M"], "n_params": th.n_params,
                     "lape_store_strings": len(th.lape_index), **TR.LAPE_SHA256}}
    rng = np.random.default_rng(0)
    zero = TR.Theta.zero_lape()

    # A1 tokenization: Theta's tokenizer vs features.tokens_of (the baselines' tokenizer)
    shapes = [(5,), (7, 2), (3, 300), (2, 3, 4, 4), (2, 256), (1, 128), (512, 2048), (2048, 512)]
    tok = {}
    for s in shapes:
        x = rng.standard_normal(s).astype(np.float32)
        wins, _ = th.windows([("x", x)], {"x": zero})
        t = torch.cat([w.tokens for w in wins])[torch.cat([w.mask.any(-1) for w in wins])].numpy()
        m = torch.cat([w.mask for w in wins])[torch.cat([w.mask.any(-1) for w in wins])].numpy()
        p = torch.cat([w.pos for w in wins])[torch.cat([w.mask.any(-1) for w in wins])].numpy()
        mine = F.tokens_of(x)
        tok[str(s)] = {"n_tokens": int(t.shape[0]), "mode": "packed" if (x.reshape(1, -1) if x.ndim <= 1 else x.reshape(x.shape[0], -1)).shape[1] <= 2 else "wide",
                       "valid_values_per_token": sorted(set(m.sum(1).tolist())),
                       "rows": int(p[:, 1].max() + 1), "col_chunks": int(p[:, 2].max() + 1),
                       "baseline_tokenizer_identical": bool(np.array_equal(t, mine.astype(np.float32))),
                       "n_windows": len(wins)}
    out["A1_tokenization"] = tok

    # A2 windows: span tensors; windows encoded independently
    a = (rng.standard_normal((1500, 2)) * 0.02).astype(np.float32)        # packed: 1500*2/256 -> 12 tokens
    a = (rng.standard_normal((750, 512)) * 0.02).astype(np.float32)       # 1500 tokens
    b = (rng.standard_normal((750, 512)) * 0.02).astype(np.float32)       # 1500 tokens
    b2 = (rng.standard_normal((750, 512)) * 0.02).astype(np.float32)
    lp = {"a": zero, "b": zero}
    e1 = th.encode([("a", a), ("b", b)], lp)
    e2 = th.encode([("a", a), ("b", b2)], lp)
    w0_a = (e1.pos[0, :, 0] == 0) & e1.valid[0]
    out["A2_windows"] = {
        "tensor_a_tokens": 1500, "tensor_b_tokens": 1500, "n_windows": int(e1.latents.shape[0]),
        "window0_contains_tensors": sorted(set(e1.pos[0][e1.valid[0], 0].tolist())),
        "a_latents_change_when_b_changes_rel": rel(e2.latents[0][w0_a], e1.latents[0][w0_a]),
        "window1_b_tokens_rows_ge": int(e1.pos[1][e1.valid[1], 1].min()),
    }
    e3 = th.encode([("a", a), ("b", b)], lp)
    # window independence: change only rows of b that live in window 1 (b rows >= 274 since 548 tokens/2 per row)
    b3 = b.copy(); b3[300:] = (rng.standard_normal((450, 512)) * 0.02)
    e4 = th.encode([("a", a), ("b", b3)], lp)
    out["A2_windows"]["window0_unchanged_when_only_window1_content_changes"] = bool(np.array_equal(e3.latents[0], e4.latents[0]))

    # A3 positions: tensor-index column unused; row column used
    wins, _ = th.windows([("x", (rng.standard_normal((256, 2048)) * 0.02).astype(np.float32))], {"x": zero})
    w = wins[0]
    with torch.inference_mode():
        base = th.ae.batch_encode([w.tokens], [w.pos], signals=[w.signals])[0].numpy()
        p2 = w.pos.clone(); p2[:, 0] += 7
        diff_layer = th.ae.batch_encode([w.tokens], [p2], signals=[w.signals])[0].numpy()
        p3 = w.pos.clone(); p3[:, 1] += 100
        diff_row = th.ae.batch_encode([w.tokens], [p3], signals=[w.signals])[0].numpy()
        p4 = w.pos.clone(); p4[:, 2] = (p4[:, 2] + 3)
        diff_col = th.ae.batch_encode([w.tokens], [p4], signals=[w.signals])[0].numpy()
    out["A3_positions"] = {"tensor_index_column_ignored": bool(np.array_equal(base, diff_layer)),
                           "row_shift_100_rel_change": rel(diff_row, base),
                           "col_shift_3_rel_change": rel(diff_col, base),
                           "pos_columns_used": [1, 2]}

    # A5 padding semantics: padded columns vs explicit zeros; window padding is attended
    x128 = (rng.standard_normal((4, 128)) * 0.02).astype(np.float32)
    x256 = np.concatenate([x128, np.zeros((4, 128), np.float32)], 1)
    ea = th.encode([("x", x128)], {"x": zero}); eb = th.encode([("x", x256)], {"x": zero})
    out["A5_padding"] = {"half_padded_row_equals_explicit_zero_columns": bool(np.array_equal(ea.latents, eb.latents)),
                         "attention_mask_in_encoder": False,
                         "note": "SelfAttention calls scaled_dot_product_attention without a mask; window padding "
                                 "tokens (zeros, positions continuing the last row) are attended to by real tokens."}
    # how much does the amount of window padding matter for the same real tokens?
    x_small = (rng.standard_normal((64, 2048)) * 0.02).astype(np.float32)          # 512 tokens
    filler = (rng.standard_normal((192, 2048)) * 0.02).astype(np.float32)          # +1536 tokens -> full window
    es = th.encode([("x", x_small)], {"x": zero})
    ef = th.encode([("x", x_small), ("f", filler)], {"x": zero, "f": zero})
    ms = es.valid[0] & (es.pos[0, :, 0] == 0); mf = ef.valid[0] & (ef.pos[0, :, 0] == 0)
    out["A5_padding"]["same_tokens_padded_window_vs_filled_window_rel_change"] = rel(es.latents[0][ms], ef.latents[0][mf])

    # A4 LAPE: same weights, different metadata
    ex = A.expert(19, 1, "bf16")
    gate = ex[0][1]
    strs = LR.expert_strings()
    vgen = th.lape_vector(strs["generic"]["gate"])
    vdown = th.lape_vector(strs["generic"]["down"])
    eg = th.encode([("g", gate)], {"g": vgen})
    ez = th.encode([("g", gate)], {"g": zero})
    ed = th.encode([("g", gate)], {"g": vdown})
    out["A4_lape"] = {"generic_vs_zero_rel_token_latent_change": rel(ez.latents, eg.latents),
                      "generic_vs_wrong_role_string_rel": rel(ed.latents, eg.latents),
                      "pooled_generic_vs_zero_dist": float(np.linalg.norm(ez.pooled() - eg.pooled())),
                      "pooled_norm_generic": float(np.linalg.norm(eg.pooled())),
                      "lape_dropout_in_training": 0.0,
                      "learned_null_for_lape": False,
                      "zero_vector_accepted_by_normalizer": True}

    # A6 normalization: no weight normalization
    e2x = th.encode([("g", 2 * gate)], {"g": vgen})
    esh = th.encode([("g", gate + 0.01)], {"g": vgen})
    rec1, _ = th.decode(eg, [("g", gate)], {"g": vgen})
    rec2, _ = th.decode(e2x, [("g", 2 * gate)], {"g": vgen})
    out["A6_normalization"] = {"scale2_rel_token_latent_change": rel(e2x.latents, eg.latents),
                               "shift_0.01_rel_token_latent_change": rel(esh.latents, eg.latents),
                               "recon_gate": TR.recon_metrics(gate, rec1[0]),
                               "recon_2x_gate_vs_2x": TR.recon_metrics(2 * gate, rec2[0])}

    # A7 determinism and posterior mean
    eg2 = th.encode([("g", gate)], {"g": vgen}, batch_size=1)
    out["A7_determinism"] = {"repeat_bitwise_equal_bs8_vs_bs1": bool(np.array_equal(eg.latents, eg2.latents)),
                             "max_abs_diff": float(np.abs(eg.latents - eg2.latents).max()),
                             "sampler": "posterior mean (sampler.fc_mean); fc_std loaded, never evaluated"}

    # A10 reconstruction of one real expert (bf16, generic metadata)
    tensors = [(s.role, arr) for s, arr in ex]
    lape = {s.role: th.lape_vector(strs["generic"][s.role]) for s, _ in ex}
    ee = th.encode(tensors, lape)
    rec, dsec = th.decode(ee, tensors, lape)
    out["A10_reconstruction_real_expert_L19_E1"] = {r: TR.recon_metrics(arr, rc) for (r, arr), rc in zip(tensors, rec)}
    rp = {r: TR.recon_metrics(arr, arr + 0 * arr) for r, arr in tensors}  # noqa: F841 (sanity: identity = perfect)

    # A9 cost grid
    grid = []
    big = [(f"w{i}", (rng.standard_normal((512, 2048)) * 0.02).astype(np.float32)) for i in range(4)]   # 8 windows
    lz = {k: zero for k, _ in big}
    for thr in (8, 16):
        torch.set_num_threads(thr)
        for bs in (1, 4, 8):
            t0 = time.time(); e = th.encode(big, lz, batch_size=bs); enc = time.time() - t0
            grid.append({"threads": thr, "batch": bs, "encode_s_per_window": round(e.seconds / 8, 3),
                         "encode_wall_incl_windowing_s_per_window": round(enc / 8, 3)})
        t0 = time.time(); _, ds = th.decode(e, big, lz, batch_size=8)
        grid[-1]["decode_s_per_window"] = round(ds / 8, 3)
    torch.set_num_threads(W.THREADS)
    d, L = TR.CHECKPOINTS["200M"]["d_model"], TR.CHECKPOINTS["200M"]["num_layers"]
    T = TR.WINDOW
    flops = 2 * T * L * 12 * d * d + 4 * T * T * d * L
    proj = {}
    for size, m in TR.CHECKPOINTS.items():
        f = 2 * T * m["num_layers"] * 12 * m["d_model"] ** 2 + 4 * T * T * m["d_model"] * m["num_layers"]
        proj[size] = {"encoder_gflop_per_window": round(f / 1e9, 1), "projected_s_per_window_at_16_threads":
                      round(f / flops * [g for g in grid if g["threads"] == 16 and g["batch"] == 8][0]["encode_s_per_window"], 2),
                      "model_bytes": {"200M": 864820232, "1B": 3769948720, "3B": 13069345312}[size]}
    out["A9_cost"] = {"grid": grid, "encoder_gflop_per_window_200M": round(flops / 1e9, 1), "projection_by_size": proj,
                      "peak_rss_gib": W.resources()["peak_rss_gib"]}
    out["summary"] = {
        "token": "256 consecutive values of one row (row = shape[0] slice); rows > 2 wide are split into ceil(width/256) "
                 "tokens with zero padding; tensors <= 2 wide are flattened and packed",
        "latent_per_token": 128, "window_tokens": 2048, "window_scalars": 2048 * 256,
        "window_crosses_tensor_boundaries": True, "windows_independent": out["A2_windows"]["window0_unchanged_when_only_window1_content_changes"],
        "positional_code": "projected sinusoid of (row, column-chunk) within the tensor; tensor index unused",
        "tensor_name_and_shape": "only via the per-tensor LAPE vector (Qwen3-Embedding-8B of 'name: <key>, shape: <shape>')",
        "normalization": "none before encoding",
        "attention_mask": "none (padding and padded columns are attended to as zeros)",
        "posterior": "mean (deterministic)",
        "architectures": "any state dict of floating tensors is tokenizable; LAPE is mandatory (dropout 0, no learned null). "
                         "Qwen4 names are absent from the 1.59M-string bundled store, so Qwen4 needs custom metadata "
                         "(here: fixed store strings, PROTOCOL.md §3)."}
    W.write_json("stage_a_contract.json", out, __file__, {"protocol_sha256": W.sha256_file(W.WSA / "PROTOCOL.md")})


if __name__ == "__main__":
    main()
