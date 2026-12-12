# Cartography V — Addendum A1: Complete Swift Engram table equality — PROTOCOL ADDENDUM

Status: written and frozen **before** any A1 payload acquisition. The SHA-256 of this file at freeze is recorded in
`results/protocol_addendum_freeze.sha256`. Deviations go only into §A1.K at the end (append-only after freeze).

## §A1.0 Authority, scope and relation to Cartography V

- This is a separately authorised extension of Cartography V (branch `posttraining-anatomy`, commit `0483908`). It does
  not modify Cartography V's frozen protocol (`../../PROTOCOL.md`; frozen prefix 20,472 bytes, SHA-256
  `535788761946107416bb295665ee610522e452e1c85f5b934911f7f519074a92`; whole file incl. §K at A1 start
  `e07f1ca56e762f3ef1cd0fc0553e9a95009688ee410d3a0750158c1b21c1276e`), its results, its acquisition ledger, its report or
  its historical coverage claims. All A1 outputs live under `posttraining_anatomy/addenda/A1_swift_ple/`.
- Sole objective: decide whether every byte of Swift's 128 Engram (PLE) table parts equals the pinned stock table, so that
  Gemini's separately authorised Swift conversion with `--no-ple` plus the registered common stock Engram artifact is or is
  not admissible.
- Excluded (directive §9): routed-expert equality, MTP or vision payloads, any general weight-delta analysis, the BF16
  low-rank rounding study, full derivative checkpoints, hybrid checkpoints, GGUF conversion, changes to Temperance or MRI,
  subject-model inference, GPU use, training.

## §A1.1 Subjects

| Role | Repository @ pinned revision | Use |
|---|---|---|
| Reference | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` | Local read-only HF BF16 copy `/data/qwen4-reference/stock`; shards re-hashed in §A1.3. |
| Derivative | `ukisai/Swift-Qwen4-35B-A3B` @ `b4be5d497ee6c2ac6312aa32f88fdfead364422e` | Metadata, headers and exact HTTP 206 range reads only. |

A newer Swift revision, if one exists, is recorded and never substituted.

## §A1.2 Units

- **Table parts (decision units):** the 128 BF16 tensors
  `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`, each `[1250028, 128]`
  (320,007,168 bytes). Part *i* is logical rows `[i·1250028, (i+1)·1250028)` × columns `[0,128)` of the single table
  `[160003584, 128]` that the pinned converter (`llama.cpp` `f7c9e791`, `conversion/qwen4exp.py::_place_ple_shard`)
  concatenates by shard index into `per_layer_token_embd.weight`. That is the only tensor `--no-ple` removes.
- **Reconfirmed context (not decision units for the table, but required for the compatibility decision):** the nine other
  Engram tensors (I64 `layer_multipliers [3]`, `ngram_heads_offsets [16]`, `ngram_heads_vocab_sizes [16]`; BF16
  `key_proj`, `value_proj`, `conv1d`, `norm_conv`, `norm_key`, `norm_query`), and the Engram-relevant `text_config` fields
  (`ngram_size`, `heads_per_ngram`, `ngram_vocab_size_base`, `make_ngram_vocab_size_divisible_by`, `split_ngram_parts`,
  `ple_embed_dim`, `ple_conv_kernel_size`, `ple_layer_ids`), plus whole `config.json` identity.

## §A1.3 Pre-acquisition verification (all must pass before any A1 payload byte is requested)

- **V1 revision.** The Hub reports the pinned Swift commit as an existing revision; the current head is recorded.
- **V2 file identities at the pinned revision.** For Swift files `model-00001…00011-of-00033`, `model-00032/00033-of-00033`,
  `config.json` and `model.safetensors.index.json`: size, LFS SHA-256 and Xet hash (or blob id for non-LFS files) as served
  now for the pinned revision equal the values in `ARTIFACT_REGISTRY.json`.
- **V3 local stock.** SHA-256 of local stock shards `00001…00011`, `00032`, `00033` and `config.json` recomputed now and equal
  to the pinned stock LFS SHA-256 / registered values.
- **V4 index.** Swift's `model.safetensors.index.json` re-read now is byte-identical to the cached copy; every Engram tensor
  maps to the file used below.
- **V5 Swift header, resolved independently.** Bytes `[0,8)` and the JSON header of Swift `model-00011-of-00033` re-read now
  (uncached, exact 206) equal the cached header; parsed: the eight parts, dtype BF16, shape `[1250028,128]`, data offsets
  contiguous, last offset + header = served file size. Headers of Swift `00032`/`00033` (for the nine context tensors):
  cached bytes equal their ledger SHA-256.
- **V6 stock offsets** come only from the local stock headers; dtype and shape equal Swift's for every unit.
- **V7 pinned resolve.** A HEAD on the pinned `/resolve/<rev>/model-00011-of-00033.safetensors` URL (redirect not followed)
  reports `X-Repo-Commit` = pinned revision and a linked ETag/size consistent with V2.
- **V8 cache integrity.** Every Cartography V cached window that A1 reuses has SHA-256 equal to its ledger record.

Any failure: stop before acquisition, disposition **INCOMPLETE**, blocker recorded.

## §A1.4 Residual definition

For each part: residual = part byte range − (bytes proven equal by whole-file LFS SHA-256 identity or by Xet chunk identity
in `results/identity_map_swift.json`) − (bytes already directly compared in Cartography V and present in the verified
cache). Ranges are computed from the identity map's recorded gaps and the cached window list, and written to
`results/a1_residual_plan.json` before any request. Retrieval windows are ≤ 32 MiB and lie inside the residual only:
no already-verified byte is re-requested.

## §A1.5 Acquisition rule and allowance

- Allowance: **3 GiB = 3,221,225,472 payload bytes**, incremental to Cartography V's 12 GiB, enforced in code against a
  separate A1 ledger (`external/a1/fetch_log.jsonl`); the original ledger `external/fetch_log.jsonl` is not written. Header,
  index and HEAD reads are logged as non-payload (as in Cartography V) and reported.
- If the residual exceeds the allowance, nothing is fetched; disposition INCOMPLETE with the exact requirement.
- Every request is `Range: bytes=a-b` on the pinned `/resolve/` URL. Accepted only if HTTP 206, `Content-Range` =
  `bytes a-b/<registered size>`, and `Content-Length` = b−a+1; otherwise the connection is closed before the body is read and
  the run aborts. Transport errors retry ≤ 4 times; a non-206 response is never retried into acceptance. Concurrency ≤ 4.
- Bytes are cached under git-ignored `external/a1/bytes/`, each with SHA-256 in the A1 ledger. Nothing downloaded is executed.

## §A1.6 Comparison and classification

- Every retrieved byte is compared with the local stock byte at the same tensor-relative offset (offsets from independently
  parsed headers, never from shard offsets alone). Unit of difference: BF16 element bit pattern; ±0 reported separately.
- A difference is recorded (part, logical row, column, stock and Swift values, |Δ|) and never repaired or replaced.
- Per part: `proven_bytes` (cryptographic: LFS whole-file or Xet), `compared_bytes` (Cartography V cache + A1), `unresolved_bytes`.
  Class (Cartography V §C vocabulary): `crypto_identical` (all proven), `full_identical` (all proven or compared, ≥1 compared,
  no difference), `full_different`, `sampled_identical`, `sampled_different`, `not_inspected`. Sampled equality is never promoted.

## §A1.7 Payload hashes

- Stock tensor-payload SHA-256 (raw stored bytes of the tensor, no header) for all 137 Engram tensors from the local stock.
- Swift tensor-payload SHA-256 for parts 120–127 streamed from Swift-served bytes (Cartography V cache + A1 windows), with
  any Xet-proven bytes taken from stock under the proof; the substituted byte count is reported per part.
- Parts 0–119 (Swift files `00001…00010` LFS-identical to stock at identical offsets): Swift payload hash = stock payload hash
  by the whole-file identity; labelled `implied_by_lfs_whole_file_identity`, not recomputed from Swift-served bytes.

## §A1.8 Independent whole-file test (pre-registered corroboration)

SHA-256 of (Swift `model-00011-of-00033` header bytes as served ‖ local stock payload bytes of the eight parts placed at
Swift's data offsets) is compared with Swift's published LFS SHA-256 for that file. This test uses no Swift payload byte and
rests on provider-attested file hashes, a different trust path from the served ranges. It does **not** reduce the retrieval
set of §A1.4. Outcomes are reported side by side. If the exhaustive comparison finds no difference but this test fails (or
the reverse), the contradiction is reported and the disposition is INCOMPLETE until explained.

## §A1.9 Decision gate

- **PASS** — every one of the 128 parts has 100 % byte coverage by cryptographic identity and/or exhaustive comparison, zero
  differing bytes, no unexplained contradiction (§A1.8), and V1–V8 passed. Compatibility decision for shared-table conversion
  additionally requires the three I64 addressing tensors and the Engram config fields to be identical (else PASS for the
  table with the compatibility decision withheld and the reason given).
- **FAIL** — at least one verified differing byte in any table part (exact tensor, coordinates, changed-element count and
  magnitude reported). Substitution of the stock table is not authorised.
- **INCOMPLETE** — anything else; the exact missing coverage, acquisition requirement and blocker are reported.

Scope of the claim: equality of the static associative table (and its addressing) under the HF BF16 representation, hence of
any deterministic conversion of it. It does not establish identical Engram gating, retrieval use or behaviour: the gate and
query inputs are hidden states produced by layers whose parameters Swift changed (Cartography V: Swift's GDN mixers of
layers 0 and 1 are `full_different`).

## §A1.10 Outputs

`SWIFT_PLE_EQUALITY_CERTIFICATE.json` (schema `cartography.swift_ple_equality/1`), `REPORT.md`, `HANDOFF_TO_GEMINI.md`,
`results/` (pre-flight, residual plan, whole-file test, comparison, versioned equality ledger
`swift_engram_equality_ledger.v2.json`, acquisition receipt, resources), `scripts/` (reproducible verification), and an
additive MRI export under `export/` that does not touch `posttraining_anatomy/export/posttraining_anatomy_v1/`.

## §A1.R Resources

CPU only (`CUDA_VISIBLE_DEVICES=''`), `../weightspace_atlas/.venv/bin/python -I`, local hashing under `ionice -c3` and
`nice`, download concurrency ≤ 4. No GPU, no inference, no conversion, no writes to subject weights.

## §A1.K Deviations and notes (append-only after freeze)

**A1-K1 (2026-12-12, after acquisition, before any comparison result).** The first `compare` run stopped on the script's
own segment-contiguity assertion: in part 127 two Cartography V cached windows overlap (the 64 KiB Stage V validation
window and a 4 KiB sample window), and the source map de-overlapped Cartography V windows against A1 windows but not
against each other. Overlapping Cartography V windows are now merged in start order before Xet-proven bytes are filled in.
No comparison result had been written; the rerun wrote `results/a1_exhaustive_comparison.json`. No rule of this protocol changed.

**A1-K2 (note).** The §A1.8 whole-file test was run before acquisition and matched. As pre-registered, it did not reduce the
retrieval set: all 2,407,003,381 residual bytes were still fetched and compared.
