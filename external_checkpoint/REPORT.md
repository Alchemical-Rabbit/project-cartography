# External-checkpoint addendum: DavidAU "Turbo Brilliance V2.0 200x NEO" and ISTA-DASLab GSQ-RCO

This is an exploratory addendum to Project Cartography, not a new phase. It ran on CPU only, with no inference, and changed no checkpoint. Machine-readable results are in [`results/findings.json`](results/findings.json) (24 findings, each with its evidence class and source key). The two study designs are in [PROPOSALS.md](PROPOSALS.md).

| target | Hub revision |
|---|---|
| `DavidAU/Qwen4-35B-A3B-Turbo-Brilliance-V2.0-200x-NEO-GGUF` | `09af7728e89bf8479988fccb07bf40f27277b4dd` |
| `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `5ad37d0645bfce69cab202c1077fad1243e25bed` |

**Reference.** Our immutable BF16 GGUF, our stock UD-Q4_K_M, the official `Qwen4ChatEncoder`, and the pinned runtime llama.cpp `f7c9e791`.

**Network.** 3,942 HTTP range reads totalling 104.9 MB, cached in `external/` (git-ignored). The only whole-file reads were small text files.

## Bottom line

1. **The weights carry no "Turbo Brilliance".**
   - DavidAU's Q4_K_M and Q8_0 tensors are byte-exact plain re-quantizations (no imatrix) of the official BF16 weights. 887/911 sampled tensors are exact. The other 24 are all `ssm_a`, a converter-computed F32 that differs at ≤ 6e-8.
   - DavidAU's GSQ-RCO files are DASLab's files with the chat template replaced, and they still carry the MTP block from before the 7 December update.
   - "NEO", "200x" and "Turbo Brilliance" correspond to no weight change.
2. **The chat template is the only functional modification.**
   - It is a 253 KB mode system.
   - In ordinary use it produces the official token tape.
   - A selected mode inserts 112–949 tokens of instructions as extra turns before every message. This includes fake assistant turns and fake tool turns in the history.
   - Text that merely contains `{REASON:i…` or `{REASON:x…` silently changes the reasoning effort.
3. **Every hot-swap Engram shard derives from the official BF16 table.**
   - The BF16 shard is byte-identical to ours over all 41 GB.
   - The Q8_0, Q5_0 and Q4_0 shards are exact round-to-nearest re-quantizations of that table.
   - All five shards are loader-compatible with our runtime. The runtime's `--ple` option can swap a table without renaming files.
4. **The quantization differences are real and go in opposite directions.**
   - DavidAU's Q4_K_M lowers precision where our stock keeps Q8_0 or BF16: HC read/write, Engram module, GDN, attention and shared experts.
   - DASLab's search holds HC, the Engram module, QSA and routers fixed at Q8_0/BF16/F32, and spends its search on experts (more bits with depth) and on GDN and attention projections.
5. **No marketing or benchmark claim was verified.** No inference was run.
   - DavidAU's benchmark image is DASLab's plot, byte for byte. DavidAU's GSQ files differ from the files that were benchmarked.
   - Nothing here supports using an external file in place of our immutable model, and nothing changes a Cartography conclusion.

## 1. Chat template (tasks 1–3)

**Method.** The template was extracted from the GGUF metadata and treated as data.
- It was rendered only by sandboxed engines: the runtime's own `test-chat-template --no-common` with no weights loaded, cross-checked by a Jinja2 `ImmutableSandboxedEnvironment`. Each render ran as a separate process under `prlimit` (4 GiB, 60 s CPU).
- Tapes were tokenized with the pinned vocab-only `llama-tokenize`, with special tokens parsed only in control segments.
- Each tape was compared token by token with the official `Qwen4ChatEncoder`.
- The two engines agreed on all 31 scenarios. There were no render failures.

**Identity checks.**
- The stock (unsloth) template is 11,373 B. The official compat template, DASLab's template and our BF16 template are identical at 11,670 B. All of them render the official tape.
- DavidAU's template (253,127 B, sha `b07a499b…`) is identical across all 7 DavidAU main shards checked.

**Ordinary use adds nothing.** Nine scenarios gave DavidAU tapes identical to the official encoder's:
- user only;
- system + user;
- multi-turn;
- tools;
- effort low, xhigh and off;
- `enable_thinking` true and false.

**How modes are selected.** Writing `{REASON:<mode>}` in a user message selects one of 58 modes. Prefix `x` means xhigh effort, `0` low and `i` off. The kwargs `default_effort_override`, `reasoning_effort_keep` and `enable_thinking_keep` can also select a mode.

**Where the instruction goes.** It is inserted as an extra complete turn of the same role before every user message, assistant-history message and tool message. A caller's system message instead gets the instruction prepended inside its own turn. The official effort turn (`Reasoning effort is set to X.`) is unchanged.

| mode (neutral computational) | added tokens, one user turn | content |
|---|---|---|
| `socrates` | +118 | interrogate the premise, Socratic questioning; no format or verbosity directives |
| `logic` | +146 | reason from first principles; no format or verbosity directives |
| `einstein` | +287 | a "Brainstormer" persona with in-text `[Temperature: 1.25] [TopP: .2]` and 20 idea candidates |
| `hyper` | +705 | "MECE hyper-structure" persona; exhaustive structured output |
| `deeptree` | +738 | "Tree-of-Thought hyper-matrix"; three paths, confidence scores, exhaustive output |
| `ultra` | +902 | "xULTRA engine"; 5-draft cycle; complexity bypass |
| `omni` | +949 | "Omni-dimensional framework"; 5 dimensions; exhaustive output |

**Instructions accumulate with conversation length.** `deeptree` with system + user adds +1,472 tokens (two copies). Two turns with history add +2,214 (three copies). `logic` with one tool round adds +438, including a copy as a tool-role turn.

**Answer boundary (task 3).** At the effort the template resolves, the generation prefix equals the official one in all 31 scenarios: `<|im_start|>assistant\n<think>`, plus `</think>` when effort is off. `<|im_end|>` and the EOS ids are unchanged. Instruction texts contain no special-token strings, so each injected turn adds exactly two special tokens (its delimiters). DavidAU's metadata adds `bos_token_id` 248044, but `add_bos` stays false and the template never emits a BOS.

**Response-channel differences (task 3).**
- In multi-turn history, the instruction appears as a fake assistant turn (rendered without `<think>`) before each real assistant turn.
- It also appears as an extra tool-role turn before each tool result.
- So the model reads instructions attributed to itself and to tools.
- The `raise_exception` for an unknown role is commented out.

**Silent switches (edge cases, checked in both engines).**
- A quoted `{REASON:invalid}` anywhere in user text turns reasoning off (`<think></think>`). `{REASON:xyz}` forces xhigh. In both cases the tag text stays in the message.
- The documented `{REASON:xhigh}` renders effort *high*. `{REASON:007}` renders *low* effort and leaves the tag in the text.
- The single word `help` (and 6 variants) is rewritten and replaced by a +3,590-token help prompt containing promotion and donation links.

**Other consequences of a mode.**
- The user content starts later by the inserted length.
- Inserted tokens address 1.8k–13k new Engram rows and enter the GDN recurrent state.
- All single-turn modes on short prompts stay far below the QSA identity limit (rank 2050).

**Safety scan.** A scan of all 58 instruction texts for safety-related terms found no bypass instructions. The matches are persona descriptions and a help note about abliterated models.

Results: `template_static.json`, `template_modes.json`, `token_tapes.json`.

## 2. Metadata, tensors and payloads (task 4)

| comparison | result | evidence |
|---|---|---|
| tokenizer arrays (tokens, types, merges) | identical in every file | byte identity |
| stock vs DavidAU Q4_K_M metadata | differs only in naming and tags, added `bos_token_id`, template, and DavidAU's lack of imatrix keys | parse |
| tensor inventory | same 911 names and shapes; 412/911 types agree | parse |
| DavidAU Q4_K_M payloads vs our BF16 | **887/911 exact** no-imatrix requantization; the 24 exceptions are all `ssm_a` at ≤ 6e-8 (stock also differs on 11 `ssm_a`) | exact requantization |
| DavidAU Q8_0 payloads | 887/911 exact; same 24 `ssm_a` | exact requantization |
| positive control: stock | routed experts 0/120 exact (imatrix); every Q8_0, BF16 and F32 tensor exact | exact requantization |
| DavidAU vs DASLab GSQ IQ2_S | 881/911 tensors byte-identical; the 30 that differ are exactly `blk.40` (MTP) | byte identity |
| GSQ file sizes (4 builds) | DavidAU = DASLab + 241,472 B = template growth (241,457 B) + alignment | parse |
| DASLab `blk.40` vs our BF16 | exact (Q4_K, F32, BF16): DASLab and our BF16 carry the updated MTP | exact requantization |
| DavidAU `blk.40` | the pre-7-December MTP (relerr vs ours 0.007–0.67) | payload |

**DavidAU's GSQ files were never patched.**
- DavidAU uploaded them on 7 December, 03:33–03:42 UTC. Its file-2 commits read "Rename Qwen4-35B-A3B-ngram-Q8_0.gguf to …". DASLab updated its MTP at 14:16 UTC the same day.
- DASLab's `patch_mtp.py` (read as text) matches files by size and SHA-256, so it would refuse DavidAU's files.
- The MTP is not loaded in stock inference (`load_mtp=false`). It matters only for `--spec-type draft-mtp`.

**Bits per weight by component.**

| component | stock UD-Q4_K_M | DavidAU Q4_K_M | DASLab GSQ IQ2_S |
|---|---|---|---|
| HC read/write (attn / ffn) | 8.55 / 8.55 | 4.55 / 5.07 | 8.55 / 8.55 |
| Engram module (`ple_*`) | 16.02 | 4.55 | 16.02 |
| GDN | 8.52 | 5.25 | 4.72 |
| full attention | 8.50 | 4.55 | 5.57 |
| QSA indexer | 16.00 | 16.00 | 16.00 |
| shared expert | 8.52 | 4.86 | 8.52 |
| routed experts | 5.00 (imatrix) | 4.84 (no imatrix) | 2.50 (GSQ) |
| router | 32 | 32 | 32 |
| embedding / unembedding | 5.5 / 8.5 | 4.5 / 6.56 | 16 / 5.5 |

DavidAU's Q4_K_M therefore separates from our stock only through quantization. Relative to BF16, its median relative error is about 0.07–0.085 for Q4_K and 0.02 for Q6_K. Stock's Q8_0 is about 0.0065.

Results: `headers.json`, `tensor_inventory.json`, `payloads.json`, `provenance.json`.

## 3. Interchangeable Engram shards (task 5)

| shard | type | LFS sha256 | also published as | vs our BF16 table |
|---|---|---|---|---|
| hot-swap BF16 | BF16 | `7acac59c…` | DASLab `ngram/…BF16` | **identical over all 40,960,917,504 B** (header + our table hashes to the LFS oid) |
| hot-swap Q8_0 | Q8_0 | `537fac73…` | DASLab `ngram/…Q8_0`; file 2 of all 4 GSQ-TBrill builds and TBrill-Q8_0 | exact requantization, 64/64 windows; median row relerr 0.0053 |
| Q5_0 | Q5_0 | `2f7bee06…` | file 2 of TBrill Q4_K_M, Q5_K_M and Q6_K | exact, 64/64; 0.042 |
| Q4_0 | Q4_0 | `864fccf9…` | file 2 of TBrill IQ4_XS | exact, 64/64; 0.085 |
| stock (ours) | IQ4_NL | `419b9385…` | in neither external repo | exact, 64/64; 0.076 |

**Sampling.** The 64 windows cover 768 rows: the start and end of each hash head, 28 seeded interior windows, row 0, the last hash rows and the padding rows.

**Compatibility with our runtime.** All shards are compatible.
- They declare the same tensor name and shape. 160,003,584 rows ≥ the 160,003,086 hash rows the runtime requires.
- Split keys are 1 / 2 / 912.
- Every type is supported by CPU `get_rows`, and every table is lazily read (> 4 GiB).
- Loaded implicitly as file 2, a shard must follow the main shard's file-name prefix, so it must be renamed or linked. DavidAU's README describes this.
- The pinned runtime also accepts `--ple FNAME`, which takes any PLE-only GGUF from any path and overrides the model's own table (`common/arg.cpp:3052`, `llama-model-loader.cpp:644-735`). This works with a single-file BF16 model too.

**On DavidAU's "upgrade the ngram" claim.** "Upgrading" to the BF16 table means loading the official table, which is what our BF16 file already contains. Whether that improves outputs is untested. DASLab states that its Q8_0 table was not benchmarked.

Results: `engram_shards.json`, `engram_bf16_fullhash.json`.

## 4. DASLab's allocation and reproducibility (task 7)

**The published allocations match the files.** All four per-tensor allocations match the stored types exactly (911/911 per build). They reproduce the declared targets of 2.7505, 2.9999, 3.2490 and 3.4983 bpw, which exclude the token embedding, the n-gram table and the MTP.

**What the search actually varies.** Only 164 tensors change type across builds: routed experts 102, GDN 46, full attention 15, unembedding 1. 747 tensors are fixed.

**How this relates to Cartography's observations.** All of the following is descriptive, with no causal claim.
- **HC.** HC read/write is fixed at Q8_0 in every build.
  - Cartography I found HC writes to be near-binary lane routing.
  - On the one HC quantity that can be reconstructed exactly without inference (block-0 attention write weights over 29,529 census tokens), no closed lane opens under any file.
  - The perturbation is smallest for DASLab's GSQ Q8_0: max |Δw| 0.001. It is 0.013 for plain Q8_0, 0.088 for stock UD and 0.32 for DavidAU's Q4_K (on an open lane of a single-occurrence token).
  - The stream-3 99.9th percentile is 0.0002 / 0.0010 / 0.0060 / 0.0145 in the same order (`hc_block0_precision.json`).
- **Engram module and n-gram table.** The module is BF16 in every build and the table is copied unchanged. Stock also keeps `ple_key` and `ple_value` at BF16. Only DavidAU's own builds quantize them: Q4_K in Q4_K_M (relerr 0.072), Q8_0 in Q8_0. Cartography I's main Engram write path, the near-ungated conv branch, passes through these tensors.
- **QSA indexer.** BF16 everywhere. Cartography I showed that indexer selection is the identity below rank 2050, so its precision cannot matter for short prompts.
- **GDN.** The search varies `ssm_out` (25 tensors) and `attn_qkv_gate` (21). `ssm_beta_alpha` is fixed at BF16, and the decay and conv parameters at F32. In full attention, the search varies `attn_output` (8) and `attn_q` (7).
  - Per-layer GDN bits are unrelated to Cartography's per-layer median GDN half-life (Spearman 0.15–0.28).
  - The allocation is not organised by recurrent timescale.
- **MoE.**
  - Searched expert bits rise with depth (Spearman 0.61–0.73), as in stock UD's three depth bands.
  - `ffn_down` gets more bits than gate/up (+0.21 to +0.50 bpw).
  - The fewest expert bits go to layer 1 (layer 2 in IQ3_S; layer 5 ties in IQ2_S).
  - Routers are F32 and shared experts Q8_0 in every build.

**Reproducibility.**
- *Auditable:* the allocations and the MTP patch manifest (old and new SHA-256 per build). BF16 78/78 and F32 335/335 tensors are exact copies of ours, and the updated MTP is exact.
- *Not re-derivable:* the quantized values. GSQ blocks are not round-to-nearest: DASLab's Q8_0 matches our requantization in 0/280 tensors, with relerr 0.0074. The GSQ variant database, the imatrix (`calib_qwen4-35b-a3b.tokids`, 1000 chunks) and the calibration ids are not published.
- The benchmark recoveries (IQ3_XXS 100.2%, IQ3_S 98.4%, IQ2_S 95.3% at xhigh effort) remain DASLab's claims.

Results: `daslab_allocation.json`, `hc_block0_precision.json`.

## 5. Proposed studies (tasks 6 and 8)

Full designs are in [PROPOSALS.md](PROPOSALS.md) and `proposals.json`. Neither study was run.

- **P6: decoder precision × Engram precision.** A 2 × 2 using only our files.
  - Cells: `{UD-Q4_K_M, BF16} × {IQ4_NL, BF16 table}`, built with `--ple`.
  - BF16 × IQ4_NL needs no new file.
  - Q4 × BF16 needs one derived file: the published 192-byte header plus our table bytes, accepted only if it hashes to `7acac59c…`.
  - Controls: bit-identity placebo overrides, and a run-to-run floor.
- **P8: neutral computational conditioning.** Stock weights held fixed; chat_nothink channel; list_state and variable_tracing items.
  - Arms: baseline; `logic` as DavidAU inserts it; `logic` in the system turn; a length-matched neutral insertion; `socrates`.
  - The primary contrast is content beyond insertion, with effort off everywhere and every arm inside the QSA identity regime.
  - Dev panels are used only for piloting. Confirmatory panels must be fresh, under the assays ledger.

## Limits

- No inference, so nothing here measures behaviour. Speed, quality and benchmark claims are untested in both directions.
- Payload checks are sampled windows (16 KiB per tensor, or the whole tensor if ≤ 64 KiB). The only full-length check is the BF16 Engram hash.
- Template conclusions cover the 31 rendered scenarios plus static parsing. Kwargs-only branches gated by the tamper check were parsed, not rendered.
- Third-party files were treated as untrusted data throughout: no downloaded script was executed, and `patch_mtp.py` was read as text.

## Files

| path | content |
|---|---|
| `scripts/xc_headers.py` | headers, KV and template identity, tensor inventory, provenance (LFS oids) |
| `scripts/xc_template.py`, `render_sandboxed.py` | static template analysis, sandboxed renders, token tapes vs the official encoder |
| `scripts/xc_payloads.py` | exact-requantization and pairwise payload comparisons |
| `scripts/xc_engram.py`, `xc_engram_fullhash.py` | Engram shard compatibility, row windows, full BF16 hash |
| `scripts/xc_daslab.py` | allocation parsing, verification, relation to Cartography |
| `scripts/xc_hc_precision.py` | block-0 HC write weights under each file's precision |
| `scripts/xc_findings.py` | builds `results/findings.json` |
| `run_all.sh` | reproduces every result (range reads are cached) |
