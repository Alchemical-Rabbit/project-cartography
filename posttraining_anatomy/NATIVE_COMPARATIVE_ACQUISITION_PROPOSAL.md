# Native comparative acquisition proposal (Gemini / Astra) — Cartography V follow-up

**Status: proposal [P]. Nothing in this document has been run. It requests no change to any active experiment and needs
separate authorisation.** All static facts it relies on are in `REPORT.md` and `SWIFT_MODIFICATION_SCOPE.md` /
`THINKINGCAP_MODIFICATION_SCOPE.md`.

## 1. Why a native measurement is now well posed

The static census (Cartography V, CPU-only, no inference) establishes, against the pinned stock `c93e56b8`:

| Component | Swift `b4be5d49` | ThinkingCap `9273e6f8` |
|---|---|---|
| QSA `q/k/v/o_proj` (10 layers) | changed (full) | changed (full) |
| GDN `in_proj_qkv`, `in_proj_z`, `out_proj` (30 layers) | changed (full) | changed (full) |
| GDN `in_proj_a`, `in_proj_b` (decay / write gate inputs) | identical (full) | **changed** (full) |
| GDN `A_log`, `dt_bias`, conv, norm | identical (full) | identical (full / Xet) |
| Routers (`mlp.gate`), shared-expert gates | identical (full) | identical (full / Xet) |
| Shared experts | identical (full) | **changed** (full) |
| Routed experts (30,720 units) | no difference in 78.1 % of bytes (Xet-proven + inspected); every unit sampled | no difference in 93.4 % of bytes; every unit sampled |
| Hyper-connections, embeddings, readout, Engram projections / conv / norms | identical (full) | identical (full / Xet) |
| Engram table (128 parts) | 120 parts Xet-identical, 8 sampled-identical | all 128 Xet-identical |
| MTP | identical to pinned stock (full; experts sampled) | identical to the **pre-update** stock `849378c8` (export lineage) |

Because the router, routed experts (to the inspected extent), shared experts (Swift), hyper-connections and Engram
parameters are unchanged, **any difference in expert recruitment, shared-expert gating, HC mixing or Engram gating between
stock and Swift is necessarily induced by the modified QSA/GDN projections upstream** — a clean static control that native
measurement can exploit. ThinkingCap adds two further loci (GDN a/b gate inputs; shared experts), so it is the contrast arm.

Static identity does **not** imply unchanged recruitment, gating or utilisation. None of these were measured.

## 2. Smallest informative native design

**Teacher-forced, identical-token comparison** (removes generation divergence as a confound):

1. Fixed prompt panel (pre-registered; e.g. 64 reasoning prompts at the Temperance effort settings) run on **stock** with
   the pinned chat template; record the stock token sequence.
2. Feed the identical token sequence (teacher forcing) to stock, Swift and ThinkingCap at BF16 (no quantisation: on the
   §Q roster, plain requantisation error exceeds the learned deltas in Frobenius norm by ≈ 6× (Swift) / 14× (ThinkingCap)
   at Q8_0 and ≈ 80× / 160× at Q4_K, although the learned direction survives in projection).
3. Per token and layer record only:
   - router top-8 indices and renormalised weights (40 decoder layers + MTP);
   - shared-expert gate value;
   - HC read/mix weights actually applied (attn and mlp sides);
   - GDN realised per-head decay `g_t` and write strength `β_t` (needed to separate ThinkingCap's a/b change from static h0, which is unchanged in both derivatives);
   - Engram gate value at layer 2 (the single PLE layer).
4. Summaries: per layer, Jensen–Shannon divergence of expert-usage histograms vs stock; top-8 set Jaccard per token;
   shared-gate and Engram-gate distribution shifts; GDN realised log-decay shift per head, joined to the Cartography IV/V
   head table by `unit_id = qwen4.blk.<L>.gdn.vhead.<GGUF j>`.
5. Generation-level outcome (separately, untied from step 3): reasoning-token counts at matched effort settings.

Independent support is prompts × layers, not tokens; use prompt-level bootstrap.

## 3. Pre-specified contrasts

- **C1 (Swift vs stock):** recruitment shift with routers/experts held fixed — attributable to upstream QSA/GDN changes.
- **C2 (ThinkingCap vs stock):** same, plus shared-expert and GDN gate-input changes.
- **C3 (ThinkingCap vs Swift, both vs stock):** do the two releases, whose QSA/GDN deltas are measured in Cartography V,
  move recruitment in the same direction?
- **C4 (MTP):** ThinkingCap's MTP is the pre-update stock MTP — any speculative-decoding acceptance comparison must
  attribute differences to that lineage, not to ThinkingCap's training.

## 4. Resource sketch and guardrails

Three BF16 35B-A3B forward passes per prompt, teacher-forced, no sampling; activation capture limited to the scalars and
indices above (no hidden states). Read-only weights; no adapters, merges, steering or recurrent-state interventions; no
Engram table changes. Do not reopen IX-O/IX-R or sealed populations. Theta is not involved.
