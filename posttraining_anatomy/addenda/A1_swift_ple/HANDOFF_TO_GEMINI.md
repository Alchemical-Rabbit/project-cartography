# Handoff to Gemini — Swift Engram table equality (Cartography V Addendum A1)

**Disposition: PASS.** All 128 Swift Engram (PLE) table parts are byte-identical to stock.
The blocker recorded in Temperance `engineering/HANDOFF.md` (row "Swift delta shard download … `blocked` (for `--no-ple`)")
and in `checkpoint_qualification/HANDOFF.md` §"Conditional derivative" is resolved on the Cartography side. The Swift
conversion itself still needs its own separately authorised Swift Gate E1-A.

## What to consume

- **Certificate:** `posttraining_anatomy/addenda/A1_swift_ple/SWIFT_PLE_EQUALITY_CERTIFICATE.json`, schema
  `cartography.swift_ple_equality/1`, branch `posttraining-anatomy` of `malzzz/project-cartography`. The certificate needs no narrative to read:
  - `disposition` = `"PASS"`.
  - `compatibility_decision.shared_stock_table_substitution_admissible` = `true`.
  - `table.residual_unresolved_bytes` = `0` and `table.differing_bytes` = `0`.
  - `parts[]` holds 128 records (120 `crypto_identical`, 8 `full_identical`).
  - `evidence_files[]` gives a SHA-256 for every supporting file.
- **Subjects:** `ukisai/Swift-Qwen4-35B-A3B` @ `b4be5d497ee6c2ac6312aa32f88fdfead364422e` against `Qwen/Qwen4-35B-A3B` @
  `c93e56b88723044caa5fb44d752795e41f7a0cc8`. On 2026-12-12 the pinned Swift revision was still Swift's head. Nothing was substituted.

## What is now admissible

Under your `configs/conversion_contract.json` (Temperance commit `d7853c7`):

- **`engram_policy.hybrid_prohibition`.** The condition "100% of its 128 PLE shards are cryptographically proven identical to stock (LFS SHA-256 or completed Cartography V Xet/payload proof)" is met:
  - Parts 0–119 are proven by whole-file LFS SHA-256 identity: Swift `model-00001…00010` = stock.
  - Parts 120–127 (Swift `model-00011-of-00033.safetensors`) are proven by exhaustive byte comparison of every byte. 150,893,739 bytes of part 127 are Xet-proven instead.
  - Parts 120–127 are also proven by an independent whole-file LFS SHA-256 test: Swift's header followed by the stock payload hashes to Swift's published LFS SHA-256 `15c49a73…`.
- **Conversion.** You may convert Swift with the pinned `convert_hf_to_gguf.py` (`llama.cpp` `f7c9e791`) using
  `--outtype bf16 --no-mtp --no-ple`, then run `llama-quantize` as the contract specifies (no `--imatrix`, no `--pure`).
- **Runtime.** You may load the result with `--ple` pointing at the registered common stock Engram artifact at the matched precision:
  - IQ4_NL: `…/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf`, `419b9385…`.
  - Q8_0: `…/unsloth-aux/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf`, `537fac73…`.

  These are the same pairings used for stock and ThinkingCap.

## Checks to run after conversion (`compatibility_decision.consumer_post_conversion_checks`)

1. The Swift `--no-ple` GGUF contains no `per_layer_token_embd.weight`.
2. Its `qwen4exp.ple.*` KV block equals the ThinkingCap `--no-ple` GGUF's, and equals these values:
   - `qwen4exp.ple.layers` = [1].
   - `ngram_size` 3, `heads_per_ngram` 8, `conv_kernel` 4.
   - `layer_multipliers` = [23703573157769, 20109073645365, 8052911324071].
   - `head_offsets` = [0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747].
   - `head_vocab_sizes` = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339].
3. Pair it only with the registered common Engram GGUF, after checking its SHA-256 as in your contract.

## What the certificate does not cover

- **Gating and behaviour.** Engram gating, retrieval use and behaviour are not covered. The table is the same, but its query and gate inputs come from layers Swift
  changed (the layer 0 and layer 1 GDN mixers differ from stock). Do not read "same table" as "same Engram contribution".
- **The common Engram GGUFs.** These were registered by you and not re-verified in A1. The certificate covers the HF BF16 source table and,
  through the identical source, any deterministic conversion of it.
- **The rest of Swift.** Swift tensors outside the Engram block are not covered. Cartography V's scope results cover those: Swift changes exactly the
  130 QSA/GDN tensors, and its routed experts are `sampled_identical`.
- **Download size.** Your Swift download plan ("24 differing files, ~75.25 GB") is yours. A1 fetched only the 2.24 GiB residual of
  `model-00011-of-00033.safetensors` and holds no Swift checkpoint.

## Accounting

- A1 payload: 2,407,003,381 B, which is 2.24 GiB of the 3 GiB A1 allowance. Every response was an exact HTTP 206.
- Cumulative Cartography V + A1 payload: 15,023,516,054 B, which is 13.99 GiB of 15 GiB.
- CPU only: no GPU, no inference, no conversion. Temperance and MRI were read only.
