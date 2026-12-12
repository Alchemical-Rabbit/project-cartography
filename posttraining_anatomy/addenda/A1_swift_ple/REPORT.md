# Cartography V — Addendum A1: complete Swift Engram table equality — REPORT

**Disposition: PASS — complete table equality.** All 128 Engram (PLE) table parts of Swift
(`ukisai/Swift-Qwen4-35B-A3B` @ `b4be5d49`) are byte-identical to the pinned stock table (`Qwen/Qwen4-35B-A3B` @ `c93e56b8`).
Every one of the 40,960,917,504 table bytes is covered by cryptographic identity or by direct comparison with the local
stock bytes. No byte differs and none is unresolved. The addressing tensors, the other Engram parameters and `config.json`
are also identical. Machine-readable result: `SWIFT_PLE_EQUALITY_CERTIFICATE.json` (schema `cartography.swift_ple_equality/1`).

This is a separately authorised extension. Cartography V's frozen protocol, results, ledger, report and coverage
statements are unchanged; everything here is under `posttraining_anatomy/addenda/A1_swift_ple/`. Protocol:
`PROTOCOL_ADDENDUM.md`, frozen before any A1 payload request (SHA-256 `c9c271a6…`, `results/protocol_addendum_freeze.sha256`).

## 1. What was open

Cartography V proved 120 of the 128 parts and left parts 120–127 `sampled_identical`: 64 × 4 KiB windows per part matched
stock, and 47 % of part 127 was Xet-proven. That left 2,407,003,381 bytes (2.24 GiB) neither proven nor read
(`results/unresolved.json`). Gemini's conversion contract forbids `--no-ple` plus a shared stock Engram table unless all 128
parts are proven identical.

## 2. Pre-acquisition verification (`results/a1_preflight.json`) — all passed

| Check | Result |
|---|---|
| V1 revision | The Hub reports `b4be5d49` for the pinned Swift revision; it is still Swift's head, so no newer revision exists. Stock `c93e56b8` also verified. |
| V2 file identities | For Swift files `00001…00011`, `00032`, `00033`, `config.json` and the index, the size, git oid, LFS SHA-256 and Xet hash served now equal `ARTIFACT_REGISTRY.json`. The same holds for the stock counterparts. Swift `00001…00010` have the same LFS SHA-256 as stock. |
| V3 local stock | The 13 local stock shards that hold Engram tensors (`00001…00011`, `00032`, `00033`) were re-hashed: all equal the pinned LFS SHA-256. The same pass produced stock tensor-payload SHA-256 for all 137 Engram tensors. |
| V4 index | Swift's index, re-read now, is byte-identical to the Cartography V copy, and its git blob id equals the tree oid. |
| V5 Swift header | The Swift `model-00011-of-00033` header was re-read uncached with exact 206 responses and equals the cached copy (1,312-byte JSON, SHA-256 `d61c364b…`). It holds exactly parts 120–127, in order, as BF16 `[1250028,128]`, contiguous from offset 0. Header plus data equals the registered size of 2,560,058,664 bytes. The headers of Swift `00001…00010` are byte-identical to the stock headers. |
| V6 layout | Stock offsets come only from the local headers. Dtype, shape and size are equal for all 137 tensors. |
| V7 pinned resolve | A HEAD on the pinned `/resolve/` URL (redirect not followed) for each of Swift `00001…00011` returned `X-Repo-Commit = b4be5d49`, with linked ETag and size equal to the registered LFS SHA-256 and size. |
| V8 cache integrity | All 522 Cartography V windows reused for Engram tensors match their ledger SHA-256. The 64 KiB Stage V window in part 127 was checked when it was compared. |

## 3. Residual and acquisition (`results/a1_residual_plan.json`, `a1_acquisition.json`, `a1_acquisition_receipt.json`)

For each part, the residual is the part's byte range minus the Xet-proven intervals and minus the verified Cartography V
windows. Xet coverage was recomputed from the cached plans and reproduces the identity map exactly. The total is 2,407,003,381 bytes,
equal to the figure in Cartography V's `unresolved.json`. It was split into 520 windows (65 per part, about 4.9 MB each), each lying inside
the residual, so no verified byte was requested again.

All 520 responses were HTTP 206, each with `Content-Range: bytes a-b/2560058664` and an exact `Content-Length`. The transfer took 40.5 s with
4 concurrent requests. A1 payload: **2,407,003,381 B = 2.24 GiB of the 3 GiB A1 allowance (74.7 %)**. Non-payload requests:
4 header reads (2,640 B), 2 small metadata files (153,908 B) and 11 HEADs.

## 4. Results

### 4.1 Coverage and equality by part (`results/a1_exhaustive_comparison.json`, certificate `parts`)

| Parts | Swift file | Evidence | Bytes | Differences | Class |
|---|---|---|---|---|---|
| 0–119 | `00001…00010` (12 parts each) | Whole-file LFS SHA-256 identity with stock, at identical offsets (headers byte-identical) | 38,400,860,160 | 0 | `crypto_identical` |
| 120–126 | `00011` | Direct comparison of every byte: 319,745,024 in A1 + 262,144 from the Cartography V cache, per part | 2,240,050,176 | 0 | `full_identical` |
| 127 | `00011` | 150,893,739 Xet-proven + 168,788,213 compared in A1 + 325,216 compared from the Cartography V cache | 320,007,168 | 0 | `full_identical` |
| **All 128** | | 38,551,753,899 proven + 2,409,163,605 compared | **40,960,917,504** | **0** | 120 `crypto_identical`, 8 `full_identical` |

Unresolved: 0 bytes.

Cartography V's scope document describes parts 0–119 as "Xet-complete". Its identity map records them as whole-file LFS
SHA-256 identity. The report above follows the identity map; the historical document is not edited.

### 4.2 Payload hashes

The Swift payload SHA-256 of each of parts 120–127 was streamed from Swift-served bytes. For part 127 only, the
150,893,739 Xet-proven bytes were taken from stock under the proof, so as not to fetch them again. Each equals the stock payload SHA-256:

| Part | Logical rows | Payload SHA-256 (Swift = stock) |
|---|---|---|
| 120 | [150003360, 151253388) | `788e88f15b9c93de56c741779bbebc7566ea9a246364e751853b216febd92d6c` |
| 121 | [151253388, 152503416) | `d53d4212f6d6fa2cc3d21f088b527e695a1c5486dfdf0504b7c5cc1b8b542f0c` |
| 122 | [152503416, 153753444) | `a8c24583022d6cc6f4d61527f18bc8a29072f8853b096c036cefa838daa259de` |
| 123 | [153753444, 155003472) | `604ef66f04b7d2043079edcd5734408112b54b8be2e0bfb5a1cf3a16030aaa76` |
| 124 | [155003472, 156253500) | `fbdbc54121a9e554da6d5555f0b92bfdf07488b6c44b973085f3b9aec50ccf4e` |
| 125 | [156253500, 157503528) | `c5a4485cc7ec61cc680e343228c0fc0777231a18c9e772ffab8c6a799006217f` |
| 126 | [157503528, 158753556) | `1068104eea8ca8cdfcbf9fc51f55f8c063048393cd07d9de700e718ec2aba723` |
| 127 | [158753556, 160003584) | `fd1b74d9f04dfb788533a6dd13882fed3504817cf5e2cea682659aab4c3fe336` (includes Xet-proven bytes from stock) |

An independent cross-check that shares no code with the verification script (`scripts/a1_crosscheck.sh`,
`logs/crosscheck.log`) reproduces these hashes. It hashes the stock side of all eight parts with coreutils (`dd | sha256sum`), and
the Swift side of parts 120–126 by standalone reassembly of the served windows.

For parts 0–119 the Swift payload hash equals the stock payload hash because the files are identical (the certificate labels this
`implied_by_lfs_whole_file_identity`). All 128 stock payload hashes are listed in the certificate.

### 4.3 Independent whole-file test (§A1.8, `results/a1_whole_file_test.json`)

SHA-256 of (Swift's served header for `model-00011-of-00033`, followed by the local stock payload of parts 120–127 at Swift's offsets) is
`15c49a73ddea94af7d6e3b7ef0c343caddbbb25de974417b56a08634f04cbf4b`. That is Swift's published LFS SHA-256 for the file,
as registered and as served now. This proof uses no Swift payload byte and rests on a different trust path (provider-attested
file hashes) from the served ranges. It agrees with the exhaustive comparison. As pre-registered, it did not shorten the retrieval.

### 4.4 Addressing, head organisation, other Engram tensors, config (`results/a1_engram_context.json`)

- **Addressing tensors.** The three I64 addressing tensors are byte-identical (full read, cached bytes re-verified):
  - `layer_multipliers` = [23703573157769, 20109073645365, 8052911324071].
  - `ngram_heads_offsets` and `ngram_heads_vocab_sizes`: 16 heads, contiguous from row 0, each about 10.0 M rows (vocab sizes 10000019…10000339).
  - Together they cover 160,003,086 hash rows. The remaining 498 of the 160,003,584 table rows are padding.
  - Heads 0–7 are bigram and 8–15 trigram (Cartography II `census_common.py`). Parts 120–127 hold trigram head 15's rows from 150,003,360 onward (all but its first 613 rows) plus the 498 padding rows.
- **Other Engram parameters.** `key_proj`, `value_proj`, `conv1d`, `norm_conv`, `norm_key` and `norm_query` are byte-identical, with equal payload SHA-256.
- **Config.** `config.json` is byte-identical: SHA-256 `14f1a743…`, the value Temperance registers. Its Engram fields are `ngram_size` 3, `heads_per_ngram` 8,
  `ngram_vocab_size_base` 10,000,000, `make_ngram_vocab_size_divisible_by` 512, `split_ngram_parts` 128, `ple_embed_dim` 2048,
  `ple_conv_kernel_size` 4 and `ple_layer_ids` [2]. The pinned converter treats `ple_layer_ids` as 1-based, so it means HF layer 1.

## 5. Compatibility decision

**Shared-table conversion is admissible.** The pinned converter (`llama.cpp` `f7c9e791`, source read, not run) handles the table as follows:

- It concatenates the 128 parts by index into `per_layer_token_embd.weight`.
- `--no-ple` removes only that tensor.
- It writes the `qwen4exp.ple.*` metadata (layers, n-gram size, heads per n-gram, conv kernel, multipliers, head offsets,
  head vocab sizes) from the config and the I64 tensors.

Because Swift's table, addressing tensors and config are all identical to stock, two things follow:

- A Swift `--no-ple` GGUF carries the same PLE metadata as the stock and ThinkingCap conversions.
- The registered common stock Engram GGUF is exactly the table a deterministic conversion of Swift's own table would give at that artifact's precision. It is the same table used for the stock and ThinkingCap pairings.

What this does **not** establish:

- Identical Engram gating, retrieval use or behaviour. The Engram block's query and gate inputs are hidden states from layers whose parameters Swift changed; the GDN mixers of layers 0 and 1 are `full_different` in Cartography V.
- That any GGUF artifact equals the HF table. The common Engram GGUFs are Temperance-registered and were not re-verified here.
- Anything about Swift tensors outside the Engram block.

## 6. Accounting and resources (`results/a1_acquisition_receipt.json`, `results/a1_resources.json`)

| | Allowance | Payload used |
|---|---|---|
| Cartography V (original, unchanged ledger) | 12 GiB | 12,616,512,673 B (11.75 GiB) |
| A1 (separate ledger `external/a1/fetch_log.jsonl`) | 3 GiB | 2,407,003,381 B (2.24 GiB) |
| Cumulative | 15 GiB | 15,023,516,054 B (13.99 GiB, 93.3 %) |

Compute was CPU only: about 70 s of wall time across the A1 steps and 63 CPU-seconds, mostly the local stock re-hash. Peak RSS was
2.7 GiB, made up of memory-mapped read-only stock pages. There was no GPU use, no inference, no conversion and no write to any subject weight. Downloaded bytes went only to the git-ignored
`external/a1/bytes/` and were never executed.

## 7. Deviations (`PROTOCOL_ADDENDUM.md` §A1.K)

- **A1-K1.** The first comparison run stopped on the script's own segment-contiguity assertion. In part 127, two Cartography V windows overlap each other. The overlap handling was fixed and the comparison rerun. No result had been written before the fix.
- **A1-K2.** The whole-file test ran before acquisition and matched. As pre-registered, it did not reduce the retrieval set.

## 8. Files

| File | Content |
|---|---|
| `SWIFT_PLE_EQUALITY_CERTIFICATE.json` | Disposition, 128 per-part records (names, shapes, coordinates, byte ranges, evidence, coverage, class, payload hashes), addressing, head organisation, config, compatibility decision with expected GGUF KV, accounting, evidence-file hashes |
| `HANDOFF_TO_GEMINI.md` | What Gemini may do now, and the checks to run after conversion |
| `PROTOCOL_ADDENDUM.md`, `results/protocol_addendum_freeze.sha256` | Frozen protocol and §A1.K |
| `results/a1_*.json` | Pre-flight, residual plan, whole-file test, acquisition, comparison, Engram context, receipt, resources |
| `results/swift_engram_equality_ledger.v2.json` | Versioned Engram equality ledger: 137 rows with the v1 class (from `scope_swift.json`) and the v2 class; 8 rows changed (`sampled_identical` → `full_identical`) |
| `scripts/verify_swift_ple.py`, `scripts/a1_common.py`, `scripts/a1_certificate.py`, `run_a1.sh` | Reproducible verification |
| `scripts/a1_crosscheck.sh`, `logs/` | Independent hash cross-check; run logs |
| `export/mri_swift_ple_a1_v1/` | Additive MRI export (`mri.posttraining_anatomy.addendum_a1/1`); `export/posttraining_anatomy_v1/` is untouched |
