"""Priority 2 — static Engram analysis: tokenization, addressed rows, collisions, row norms, geometry.

Everything here is a static function of token ids and stock weights.  The context gates are NOT
computed here (they need the block-1 residual); their native values are recovered from archived
state in engram_gates_population.py.

Sections written to results/engram_static.json:
  probes        native tokenization of representative texts; per position: context after the EOS
                cut, 16 addressed rows, BF16 row RMS, IQ4_NL relative error, value RMS, bigram vs
                trigram share of the value, whether the static input repeats an earlier position.
  baselines     row-RMS distributions: uniformly random rows, the 498 never-addressed padding rows,
                and rows addressed by all archived text (Phase IV-VI snapshots + Phase VII-O prompts).
  collisions    analytic capacity, observed per-head collisions in the archive vs uniform-hash
                expectation, multi-head and full-signature (identical 64-bit mix) collisions.
  geometry      residual-space cosines of the shared value v = W_value e with token embeddings and
                with values of other contexts that share 0 / 8 (bigram) rows; random baselines.
                Geometry is reported descriptively only; no semantic reading is attached.
"""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import carto_common as C  # noqa: E402
import engram as E  # noqa: E402
import native_state as N  # noqa: E402

TABLE = "per_layer_token_embd.weight"
USED_ROWS = 160003086
RNG = np.random.default_rng(20261211)

P3 = ("A fresh coin is flipped independently with P(H)=3/5. Starting with no flips, what is the expected total "
      "number of flips up to and including the first occurrence of the consecutive pattern HHTHH? Overlapping "
      "attempts count. End with FINAL followed by the exact number (an integer or fraction).")
CHAT = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>"

PROBES = {
    "ordinary_language": "The weather was mild, so we walked to the market and bought fresh bread.",
    "ordinary_repeated_phrase": "the cat sat on the mat. the cat sat on the mat. the cat sat on the mat.",
    "math_inline": "E[T] = 1/p^5 + 1/(p^4 q) + 1/p, so E = 3845/162 when p = 3/5 and q = 2/5.",
    "math_latex": "\\frac{1}{p^{5}} + \\frac{1}{p^{2}q^{3}} = \\sum_{k=1}^{5} P(A_k)",
    "repeated_x_padding": "Filing marks: x x x x x x x x x x x x x x x x",
    "repeated_pattern": "HHTHH HHTHH HHTHH HHTHH",
    "repeated_chars": "aaaaaaaaaaaaaaaaaaaaaaaa ........................ ------------------------",
    "p3_prompt": CHAT.format(u=P3),
    "collection_edit": "Add a closing cue called morning buzz.\nApplied.\nThe docket is at rest.\n"
                       "Cancel the closing cue.\nApplied.\nThe docket is at rest.\nReview the cue sheet without changing it.",
    "delimiters": "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nFINAL 3845/162<|im_end|>",
    "endoftext_cut": "x = 1<|endoftext|>x = 1",
}


def bf16_rows(rows):
    return E.table_rows(rows, "bf16")


def rms(x, axis=-1):
    return np.sqrt(np.mean(np.asarray(x, np.float64) ** 2, axis=axis))


def per_head_value_share(e):
    """||W_value[:, block h] row_h|| for each head h; e [..., 2048]."""
    W = E.weights()["value"].astype(np.float64)                       # (2048 out, 2048 in)
    blocks = W.reshape(2048, 16, 128)
    rows = e.reshape(*e.shape[:-1], 16, 128).astype(np.float64)
    contrib = np.einsum("ohk,...hk->...ho", blocks, rows)             # [..., 16, 2048]
    return np.linalg.norm(contrib, axis=-1)


def probe_entry(name, toks):
    ctxs = E.contexts(toks)
    rows = np.stack([E.rows_for_ctx(c) for c in ctxs])                 # [T, 16]
    rb = bf16_rows(rows)                                               # [T, 16, 128]
    rq = E.table_rows(rows, "q4")
    e_b, e_q = rb.reshape(len(toks), -1), rq.reshape(len(toks), -1)
    v_b = e_b.astype(np.float64) @ E.weights()["value"].T.astype(np.float64)
    v_q = e_q.astype(np.float64) @ E.weights()["value"].T.astype(np.float64)
    share = per_head_value_share(e_b)
    seen = {}
    positions = []
    for i, (t, c) in enumerate(zip(toks, ctxs)):
        key = tuple(c)
        positions.append({
            "i": i, "token": int(t), "piece": E.piece(t),
            "context": [int(x) for x in c], "context_pieces": [E.piece(x) for x in c],
            "eos_in_context": [x == E.params()["eos"] for x in c[1:]],
            "rows": rows[i].tolist(),
            "row_rms_bf16": rms(rb[i]).round(5).tolist(),
            "iq4nl_rel_err": float(np.linalg.norm(rq[i] - rb[i]) / np.linalg.norm(rb[i])),
            "value_rms_bf16": float(rms(v_b[i])),
            "value_rel_err_q4": float(np.linalg.norm(v_q[i] - v_b[i]) / np.linalg.norm(v_b[i])),
            "bigram_share": float(np.sum(share[i, :8] ** 2) / np.sum(share[i] ** 2)),
            "repeats_position": seen.get(key),
        })
        seen.setdefault(key, i)
    n_rep = sum(p["repeats_position"] is not None for p in positions)
    return {"name": name, "n_tokens": len(toks), "text": E.text_of(toks), "token_ids": [int(t) for t in toks],
            "n_positions_with_repeated_static_input": n_rep, "positions": positions}


def archive_contexts():
    """Distinct n-gram contexts of all archived token streams (prefix-deduplicated)."""
    streams = []
    for f in sorted((C.SNAP / "phase4").glob("*.llama")) + sorted((C.SNAP / "phase5").glob("*.llama")) + \
            sorted((C.SNAP / "phase6" / "primed").glob("*.llama")):
        streams.append([int(t) for t in N.read_light(str(f))["tokens"]])
    n_snap = len(streams)
    for split in ("discovery", "validation"):
        for fn in (f"{split}.jsonl", f"{split}-queries.jsonl"):
            for line in open(C.VIV / "phase7o" / "subjects" / fn):
                streams.append([int(t) for t in json.loads(line)["prompt_ids"]])
    ctx = set()
    n_tok = 0
    eos_tokens = 0
    for s in streams:
        n_tok += len(s)
        eos_tokens += sum(t == E.params()["eos"] for t in s)
        for c in E.contexts(s):
            ctx.add(tuple(c))
    return sorted(ctx), {"n_streams": len(streams), "n_snapshot_streams": n_snap, "n_tokens": n_tok,
                         "endoftext_occurrences": eos_tokens}


def collisions(ctxs):
    p = E.params()
    big = sorted({c[:2] for c in ctxs})
    tri = sorted(set(ctxs))
    out = {"analytic": {
        "vocab": 248320, "rows_per_head_approx": 1.0e7,
        "bigram_space": 248320 ** 2, "trigram_space": float(248320 ** 3),
        "possible_bigrams_per_row": 248320 ** 2 / 1.0e7, "possible_trigrams_per_row": 248320 ** 3 / 1.0e7,
        "note": "All 8 heads of one order are residues of the same 64-bit mix modulo 8 distinct primes "
                "(~1e7 each). Their product exceeds 2^64, so two n-grams share all 8 rows iff their 64-bit "
                "mixes are identical; per-head collisions are independent only to the extent the residues are.",
    }}
    for order, grams in (("bigram", big), ("trigram", tri)):
        n = 3 if order == "trigram" else 2
        mixes = [E.mixed_values(list(g) + [p["eos"]] * (3 - len(g)))[n - 2] for g in grams]
        heads = range(0, 8) if order == "bigram" else range(8, 16)
        per_head = []
        pair_heads = collections.Counter()
        for h in heads:
            r = np.array([m % p["sizes"][h] for m in mixes], np.int64)
            cnt = collections.Counter(r.tolist())
            pairs = sum(k * (k - 1) // 2 for k in cnt.values())
            expected = len(grams) * (len(grams) - 1) / 2 / p["sizes"][h]
            per_head.append({"head": h, "colliding_pairs": int(pairs), "expected_uniform": expected,
                             "rows_shared": int(sum(1 for k in cnt.values() if k > 1))})
            for row, k in cnt.items():
                if k > 1:
                    idx = np.nonzero(r == row)[0]
                    for a in range(len(idx)):
                        for b in range(a + 1, len(idx)):
                            pair_heads[(int(idx[a]), int(idx[b]))] += 1
        full = len(mixes) - len(set(mixes))
        examples = []
        for (a, b), k in pair_heads.most_common(5):
            examples.append({"heads_shared": k, "a": [E.piece(t) for t in grams[a]], "b": [E.piece(t) for t in grams[b]]})
        out[order] = {"distinct_ngrams": len(grams), "per_head": per_head,
                      "pairs_sharing_ge2_heads": int(sum(1 for k in pair_heads.values() if k >= 2)),
                      "identical_64bit_mix": int(full), "top_pairs": examples}
    return out


def baselines(ctxs):
    out = {}
    # uniformly random used rows, 4096 per head
    p = E.params()
    rand = np.concatenate([p["offsets"][h] + RNG.integers(0, p["sizes"][h], 4096) for h in range(16)])
    rb = bf16_rows(np.sort(rand))
    pad = bf16_rows(np.arange(USED_ROWS, USED_ROWS + 498))
    sample = [ctxs[i] for i in RNG.choice(len(ctxs), size=min(6000, len(ctxs)), replace=False)]
    arows = np.stack([E.rows_for_ctx(c) for c in sample])
    ab = bf16_rows(arows)
    aq = E.table_rows(arows, "q4")
    q = lambda a: {str(k): float(np.quantile(a, k / 100)) for k in (1, 5, 25, 50, 75, 95, 99)}
    rr, pr, ar = rms(rb), rms(pad), rms(ab).reshape(-1)
    thr = float(np.quantile(pr, 0.99) * 2)
    out["row_rms"] = {
        "random_used_rows": q(rr), "padding_rows": q(pr), "archive_addressed_rows": q(ar),
        "archive_addressed_bigram_heads": q(rms(ab[:, :8]).reshape(-1)),
        "archive_addressed_trigram_heads": q(rms(ab[:, 8:]).reshape(-1)),
        "init_like_threshold": thr,
        "fraction_init_like_random": float(np.mean(rr < thr)),
        "fraction_init_like_archive": float(np.mean(ar < thr)),
        "n_random": int(rr.size), "n_archive_rows": int(ar.size),
    }
    rel = np.linalg.norm(aq - ab, axis=-1) / np.linalg.norm(ab, axis=-1)
    out["iq4nl_rel_err_archive_rows"] = q(rel.reshape(-1))
    # value-level quantisation error
    vb = ab.reshape(len(sample), -1).astype(np.float64) @ E.weights()["value"].T.astype(np.float64)
    vq = aq.reshape(len(sample), -1).astype(np.float64) @ E.weights()["value"].T.astype(np.float64)
    out["value_rel_err_q4_vs_bf16"] = q(np.linalg.norm(vq - vb, axis=1) / np.linalg.norm(vb, axis=1))
    out["value_cos_q4_vs_bf16"] = q(np.sum(vq * vb, 1) / np.linalg.norm(vq, axis=1) / np.linalg.norm(vb, axis=1))
    share = per_head_value_share(ab.reshape(len(sample), -1))
    out["bigram_share_of_value_energy"] = q(np.sum(share[:, :8] ** 2, 1) / np.sum(share ** 2, 1))
    out["per_head_value_norm_median"] = np.median(share, axis=0).tolist()
    # value of a random-row embedding (what a random address would inject)
    rnd_e = bf16_rows(np.stack([p["offsets"][h] + RNG.integers(0, p["sizes"][h], 2000) for h in range(16)], 1))
    vr = rnd_e.reshape(2000, -1).astype(np.float64) @ E.weights()["value"].T.astype(np.float64)
    out["value_rms"] = {"archive": q(rms(vb)), "random_rows": q(rms(vr))}
    out["_cache"] = (sample, vb)
    return out


def geometry(sample, vb):
    tok = lambda ids: C.tensor_rows_f32("token_embd.weight", np.asarray(ids), "q4").astype(np.float64)
    t0 = tok([c[0] for c in sample]); t1 = tok([c[1] for c in sample])
    tr = tok(RNG.integers(0, 248000, len(sample)))
    cosr = lambda a, b: np.sum(a * b, 1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    q = lambda a: {str(k): float(np.quantile(a, k / 100)) for k in (5, 25, 50, 75, 95)}
    out = {
        "cos_value_vs_embedding_current_token": q(cosr(vb, t0)),
        "cos_value_vs_embedding_previous_token": q(cosr(vb, t1)),
        "cos_value_vs_embedding_random_token": q(cosr(vb, tr)),
        "abs_cos_value_vs_embedding_current_token": q(np.abs(cosr(vb, t0))),
        "abs_cos_value_vs_embedding_random_token": q(np.abs(cosr(vb, tr))),
    }
    mean = vb.mean(0)
    out["mean_value_rms_over_value_rms"] = float(rms(mean) / np.median(rms(vb)))
    out["cos_value_vs_mean_value"] = q(cosr(vb, np.broadcast_to(mean, vb.shape)))
    # pairs sharing the bigram (same t0,t1; different t2) vs same t0 only vs random
    by_bi = collections.defaultdict(list); by_t0 = collections.defaultdict(list)
    for i, c in enumerate(sample):
        by_bi[c[:2]].append(i); by_t0[c[0]].append(i)
    def pairs(groups, exclude=None, limit=4000):
        res = []
        for g in groups.values():
            for a in range(len(g)):
                for b in range(a + 1, len(g)):
                    i, j = g[a], g[b]
                    if exclude and exclude(sample[i], sample[j]):
                        continue
                    res.append((i, j))
        if len(res) > limit:
            res = [res[k] for k in RNG.choice(len(res), limit, replace=False)]
        return res
    pb = pairs(by_bi)
    pt = pairs(by_t0, exclude=lambda a, b: a[1] == b[1])
    pr = [tuple(RNG.choice(len(sample), 2, replace=False)) for _ in range(4000)]
    cen = vb - mean
    for label, P in (("share_bigram_rows", pb), ("same_current_token_no_shared_rows", pt), ("random_pairs", pr)):
        if P:
            a = np.array([i for i, _ in P]); b = np.array([j for _, j in P])
            out[f"cos_pair_{label}"] = {"n": len(P), "raw": q(cosr(vb[a], vb[b])), "mean_centered": q(cosr(cen[a], cen[b]))}
    return out


def stream_keys(sample_e):
    k = E.static_projections(sample_e)["key_normed"]                    # [n, 4, 2048]
    cos = np.einsum("nsd,ntd->nst", k, k) / (np.linalg.norm(k, axis=-1)[:, :, None] * np.linalg.norm(k, axis=-1)[:, None, :])
    return {"median_cross_stream_key_cos": np.median(cos, axis=0).round(4).tolist()}


def main():
    probes = []
    for name, text in PROBES.items():
        probes.append(probe_entry(name, E.tokenize(text)))
        print(name, probes[-1]["n_tokens"], "tokens, repeated static inputs:", probes[-1]["n_positions_with_repeated_static_input"])
    # Phase VII-O collection-edit prompt: native prompt_ids, verified against the tokenizer
    rec = json.loads(open(C.VIV / "phase7o" / "subjects" / "discovery.jsonl").readline())
    ids = [int(t) for t in rec["prompt_ids"]]
    retok = E.tokenize(rec["prompt"])
    pe = probe_entry("phase7o_collection_prompt", ids)
    pe["prompt_ids_match_native_tokenizer"] = retok == ids
    probes.append(pe)
    print("phase7o prompt", len(ids), "tokens; tokenizer match:", retok == ids,
          "repeated static inputs:", pe["n_positions_with_repeated_static_input"])

    ctxs, arch = archive_contexts()
    print("archive", arch, "distinct contexts", len(ctxs))
    coll = collisions(ctxs)
    print("collisions bigram", {k: v for k, v in coll["bigram"].items() if k != "per_head"})
    print("collisions trigram", {k: v for k, v in coll["trigram"].items() if k != "per_head"})
    base = baselines(ctxs)
    sample, vb = base.pop("_cache")
    print("row rms", json.dumps(base["row_rms"], indent=None)[:900])
    geo = geometry(sample, vb)
    e_s = E.embed(np.stack([E.rows_for_ctx(c) for c in sample[:2000]]), "bf16")
    geo["stream_keys"] = stream_keys(e_s)
    print("geometry", json.dumps(geo)[:1500])
    C.write_json(C.RESULTS / "engram_static.json",
                 {"archive": arch, "n_distinct_contexts": len(ctxs), "probes": probes, "collisions": coll,
                  "baselines": base, "geometry": geo}, __file__)


if __name__ == "__main__":
    main()
