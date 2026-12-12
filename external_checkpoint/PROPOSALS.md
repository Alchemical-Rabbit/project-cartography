# Proposed studies (addendum tasks 6 and 8)

Neither study was run. Both use only our immutable local weights and need GPU time. Astra currently has exclusive GPU access, so each needs explicit authorization. The structured version is [`proposals.json`](proposals.json).

---

## P6: decoder precision × Engram precision

**Question.** Between our Q4 and BF16 files, how much of the native output change comes from the decoder weights and how much from the Engram table? Do the two interact?

**Why it is now cheap.**
- Our IQ4_NL table and the BF16 table are both exact derivations of the official weights (REPORT §3).
- The pinned runtime's `--ple FNAME` overrides the model's table with any PLE-only GGUF (`common/arg.cpp:3052`, `llama-model-loader.cpp:644-735`).
- No checkpoint changes, and no row-level editing.

| cell | load command (pinned runtime f7c9e791) | new files |
|---|---|---|
| Q4 × IQ4_NL (stock) | `-m UD-Q4_K_M-00001-of-00002.gguf` | none |
| Q4 × BF16 | `-m UD-Q4_K_M-00001-of-00002.gguf --ple <PLE-only BF16 GGUF>` | one, below |
| BF16 × BF16 (reference) | `-m Qwen4-35B-A3B-BF16.gguf` | none |
| BF16 × IQ4_NL | `-m Qwen4-35B-A3B-BF16.gguf --ple UD-Q4_K_M-00002-of-00002.gguf` | none |

**The one derived file.**
- It is the published 192-byte shard header followed by our BF16 table bytes (40.96 GB), written to a new directory for derived files.
- Accept it only if its SHA-256 equals `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`. `engram_bf16_fullhash.json` shows that this construction produces exactly that hash.
- No download is needed.

**Mechanism controls, required before any comparison.**
1. `BF16 + --ple <PLE-only BF16>` must be bit-identical to BF16 alone.
2. `UD-Q4_K_M-00001 + --ple UD-Q4_K_M-00002` must be bit-identical to the stock load.
3. The loader log must show `tensor 'per_layer_token_embd.weight' overridden` and 912 registered tensors.
4. Run the stock cell twice, to give a run-to-run floor for every metric.

**Held fixed.**
- Runtime build and tokenizer (identical in all files).
- `n_ctx` 2048, with every prompt below rank 2050, so QSA stays in the identity regime.
- chat_nothink channel at effort off.
- Single-position scoring with no sampling.
- `load_mtp=false`.

**Prompts.**
- Qualified computational-assays dev panels: list_state-aliasing, variable_tracing-reassignment, kv_lookup-overwrite, and the induction and bracket-closure controls.
- The 24 Cartography Phase III prompts.

**Stage 0: static, on CPU, can run before any GPU time.**
- Frequency-weighted Engram row error (IQ4_NL vs BF16) over the census n-grams.
- That error propagated through the near-ungated conv branch, which Cartography I identified as the Engram's main write path. This gives an expected block-1 write error per stream.
- Per-component static error budgets for the decoder, from `payloads.json`.

**Stage 1: native, capture-only.**
- Answer-slot log p(correct), accepted mass and conditional accuracy, using computational-assays scoring.
- Top-1 agreement and KL(next-token ‖ BF16×BF16) at the answer slot.
- `l_last-{7,19,31,39}` and `hc_inject-L` (Cartography I §3.4), to locate where the cells diverge.
- `ple_gate-1` and `ple_conv_out-1`, to measure the Engram write directly.

**Analysis.**
- Per item, compute Δ against BF16 × BF16.
- Decompose Δ into a decoder main effect, an Engram main effect and the decoder × Engram interaction.
- Paired bootstrap over minimal pairs, per family, reported against the run-to-run floor.

**Pre-specified expectations.**
- On answer metrics, the decoder effect exceeds the Engram effect.
- The Engram effect is non-zero at block 1. The conv-branch write is about the size of a token embedding, and the IQ4_NL row relative error is 0.076.

**Optional extension (if authorized).** An Engram dose curve: BF16 > Q8_0 > Q5_0 > IQ4_NL ≈ Q4_0.
- The Q8_0, Q5_0 and Q4_0 tables can be regenerated locally from our BF16 table with the runtime quantizer. Accept each only if it matches its published LFS oid: `537fac73…`, `2f7bee06…` and `864fccf9…` respectively. Each was shown exact in 64 windows.
- IQ4_NL vs Q4_0 is a codebook contrast at the same size.
- External decoder files are excluded. They are not authorized as replacements, and DavidAU's equals a local no-imatrix requantization.

---

## P8: neutral computational conditioning, weights held fixed

**Question.** Does neutral computational instruction text, inserted the way DavidAU's template inserts it, change relational-state accuracy beyond the effect of inserting the same number of tokens?

**Why the weights can be held fixed.**
- DavidAU's weights carry no change (finding W4), so a "Turbo Brilliance" effect can only come from the prompt or from quantization.
- This study isolates the prompt, on the stock UD-Q4_K_M.
- Optionally, repeat A0, A1 and A3 on BF16 to test for a conditioning × precision interaction.

**Channel.**
- chat_nothink, the official encoder at effort off. This is exactly DavidAU's `i`-prefixed mode rendering without the inserted turn.
- Effort is off in every arm, which removes the effort switch that non-`i` modes add.

**Families.** Both are relational state:
- `list_state`, aliasing preset (`b = a` vs `b = a.copy()`);
- `variable_tracing`, reassignment and distractors.

| arm | inserted material | position |
|---|---|---|
| A0 | none | — |
| A1 | `logic` text (140 tokens, no format or verbosity directives) | extra user turn before the item; byte-identical to DavidAU's `{REASON:ilogic}` render |
| A2 | same `logic` text | system turn, after `Reasoning effort is set to off.` (placement control) |
| A3 | fixed, non-instructional neutral passage, length-matched ±2 tokens | A1 position (insertion control) |
| A4 | `socrates` text (112 tokens) | A1 position (second content, replication) |

**Excluded.**
- `deeptree`, `hyper`, `omni`, `ultra` and `einstein`. They demand structured or multi-candidate output, and `einstein` carries in-text sampler settings, so they would test format compliance rather than state tracking.
- `kv_lookup-budget`, because insertions move items across the QSA budget.

**Invariants, checked before scoring.**
- Every tape stays at or below 284 + 160 + 20 tokens, so every arm is in the QSA identity regime.
- The answer slot, terminator and generation prefix are identical across arms.
- Arm tapes are built from the official encoder plus the inserted segment, and verified once against DavidAU's template through the sandboxed renderer.

**Gate.** The computational-assays measurement qualification, applied per family × arm: mean accepted mass ≥ 0.90 in every counterbalance cell. Cells that fail are reported, not interpreted. A drop in mass under conditioning is itself a finding.

**Metrics.**
- Primary: conditional p(correct) and minimal-pair accuracy.
- Secondary: accepted mass, the correct-vs-foil log-odds margin, and list_state aliasing-vs-copy flip accuracy.

**Contrasts.**

| contrast | meaning |
|---|---|
| A1 − A3 | content beyond insertion (**primary**) |
| A1 − A0 | total effect |
| A1 − A2 | placement |
| A4 − A3 | replication with a second text |

**Analysis.**
- Paired by item, with a paired bootstrap over minimal pairs.
- Holm correction over 4 contrasts × 2 families.
- An equivalence test (TOST, ±3 points) before claiming no effect.

**Size and power.**
- The pilot is 5 arms × (576 + 240) dev items = 4,080 single-position scorings.
- With about 8% discordant items, 576 list_state items detect a paired difference of roughly 3.3 points (α 0.05, power 0.8).

**Population rules.**
- Dev panels are for piloting and freezing the analysis plan only.
- Confirmatory panels are generated fresh by the computational-assays owner, under the salt ledger.
- No sealed populations are used, and none of the Phase VIII or IX-Q material.
