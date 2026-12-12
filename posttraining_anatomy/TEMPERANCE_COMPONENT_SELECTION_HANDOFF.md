# Temperance — component-selection handoff from Cartography V

**Status:** static evidence plus a prioritised proposal [P]. **No training is authorised by this document.** Every
measurement cited is from released BF16 checkpoints versus the pinned stock (`REPORT.md`); none is behavioural.

## 1. What the released checkpoints actually show

| Component (rank-16 LoRA parameters) | Swift | ThinkingCap | Release support |
|---|---|---|---|
| QSA `q/k/v/o_proj` (3,440,640) | changed, all 40 | changed, all 40 | both |
| GDN `in_proj_qkv`, `in_proj_z`, `out_proj` (10,813,440) | changed, all 90 | changed, all 90 | both |
| GDN `in_proj_a`, `in_proj_b` (3,932,160 full; 32×2048 each) | identical | changed, all 60 | ThinkingCap only |
| Shared experts gate/up/down (+4,915,200) | identical | changed, all 120 (28 % of its update energy) | ThinkingCap only |
| GDN `A_log`, `dt_bias` (1,920 scalars) | identical | identical | none |
| Routers, shared-expert gates | identical | identical | none |
| Routed experts (+922,746,880) | no difference found (78.1 % of bytes) | no difference found (93.4 %) | none |
| HC, Engram, embedding, readout | identical | identical | none |

Further measured properties of the common QSA + GDN deltas:

- **Small and dense:** relative Frobenius displacement ≈ 1.1e-3 (Swift) / 5e-4 (ThinkingCap); 12–28 % of elements change,
  mostly by one BF16 ULP; orthogonal to W0.
- **High-rank:** rank 16 captures a median 13.8 % (Swift) / 24.2 % (ThinkingCap) of delta energy; merging the rank-16
  approximation and rounding it to BF16 leaves 95 % / 84 % error; 90 % of energy needs rank ≈ 1,000–1,500. The deltas are not
  concentrated in W0's leading subspaces or in a few rows/columns.
- **Not shared in direction:** the two releases' updates on the same 130 tensors are mutually orthogonal (0/130 aligned
  beyond nulls). Both releases changing the same tensors is not evidence that those tensors carry a common "efficiency"
  update.
- **Below quantisation error:** on the §Q roster the learned delta is ≈ 16 % (Swift) / 7 % (ThinkingCap) of plain Q8_0
  requantisation error and ≈ 1.3 % / 0.6 % of Q4_K error in norm; the learned direction is still carried in projection.
- **Timescale-dependent magnitude:** at fixed stock norm, longer-lived GDN heads' v projections moved relatively more (both).

## 2. Assessment of Kimi's seven-target rank-16 recommendation

**Supported as a starting target set; not supported as a reproduction of either release [R/X].**

- The seven targets (`q_proj, k_proj, v_proj, o_proj, in_proj_qkv, in_proj_z, out_proj`) are exactly Swift's released
  scope and the intersection of the two releases. The count 14,254,080 reproduces.
- Overlap with Swift is not, by itself, a reason to select them: the overlap shows where the releases differ from stock, not
  which components produce any behavioural change. Swift's training card also claims MoE-directed optimisation that the
  release does not carry, so the released scope may reflect export choices as much as training.
- A rank-16 adapter cannot reproduce either release's geometry (≤ 24 % of energy). Temperance should not aim to match
  released deltas and should not read geometric mismatch as failure. The test is behavioural.
- Both releases leave static timescales fixed, which is consistent with Kimi's exclusion of temporal parameters.

## 3. Prioritised configurations

| Priority | Configuration | Release evidence | Source-level training support (Temperance inspection) | Export / runtime compatibility |
|---|---|---|---|---|
| **1** | **QSA + GDN** seven targets, r16 (14.25 M) | both releases change all seven | Unsloth Qwen4 notebook names exactly these targets [I] | safetensors and standalone GGUF-adapter export exist [I]; Qwen4 adapter load in llama.cpp and adapter-on-Q4 behaviour **[U]** |
| **2a** | **GDN only** (qkv/z/out), r16 (10.81 M) | both; 79 % (Swift) / 57 % (ThinkingCap) of update energy | ordinary `target_modules` subset [I] | as 1 [U] |
| **2b** | **QSA only** (q/k/v/o), r16 (3.44 M) or parameter-matched r48 (10.32 M) | both; 21 % / 15 % of update energy | ordinary subset [I] | as 1 [U] |
| 3 | QSA + GDN + **GDN a/b** (full-parameter a/b: +3.93 M) | ThinkingCap only | a/b are ordinary linear projections but were omitted from the inspected recipes; explicit targets needed [I/U] | a/b map to GGUF `ssm_beta_alpha` with a fused, permuted layout (verified here) — adapter export for fused tensors **[U]** |
| 4 | QSA + GDN + **shared experts** (+4.92 M) | ThinkingCap only | ordinary modules; avoid accidental routed targeting [I] | per-module export [I]; runtime **[U]** |
| 5 | **Restricted routed experts** (layer- or rank-restricted subset of 922.7 M) | none (unchanged in both, to the inspected extent) | packed `target_parameters` [I]; memory large [R] | per-expert export code exists [I]; merged-sync and offload conflicts [I/U] |
| 6 | **GDN temporal parameters** (`A_log`, `dt_bias`) | none — bitwise unchanged in both | not linear modules; LoRA does not apply; would need explicit full-parameter training of 1,920 scalars | GGUF stores `ssm_a = −exp(A_log)` and `dt_bias`; conversion path verified here, runtime adapter path **[U]** |

Priority 6 is **not scientifically justified as an efficiency target** by these releases. It is justified only as an
explicit hypothesis test (e.g. AR-Prime's learned-timescale question), separate from Temperance's first comparison.

## 4. Smallest comparison that separates computational execution from reasoning behaviour

**Recommendation [P]:** two adapter arms plus stock, same data, same optimiser settings and independently tuned learning
rates:

- **Arm G:** GDN-only (`in_proj_qkv`, `in_proj_z`, `out_proj`), r16, 10.81 M;
- **Arm Q:** QSA-only (`q/k/v/o_proj`), parameter-matched (r48, 10.32 M; report the r16 variant as a secondary arm if run);
- **Stock**, plus the seven-target arm only if neither single-family arm reproduces the behavioural effect.

Measure every arm in **two separate frames**:

1. **Execution frame (teacher-forced, identical tokens):** replay a fixed stock-generated token sequence through each
   adapted model and record internal execution scalars only — router top-8 sets, shared-expert gate, HC mixing, GDN
   realised decay `g_t` and write strength `β_t`, Engram gate (the design in `NATIVE_COMPARATIVE_ACQUISITION_PROPOSAL.md`).
   Because the tokens are identical, any difference is a change in computation, not in what was generated.
2. **Behavioural frame (free-running):** reasoning-token counts, accuracy, transitions and hard-item retention under
   Temperance's existing evaluation design.

Why this is the smallest informative design: the releases give no basis for choosing between the two mixer families
(both changed, in unrelated directions), so a single seven-target arm cannot localise anything; and a behavioural
metric alone cannot tell whether a change in reasoning length comes with a change in internal execution (routing,
recurrent gating) or only in the output policy. The G/Q split localises; the two frames separate execution from behaviour.
If both single-family arms change behaviour with different execution signatures, execution and behaviour are dissociable;
if only one arm does, the effect is localised to that family.

## 5. Precision and export cautions

- Training on a Q4 packed base (Temperance's best-supported local path) places the adapter on a base whose quantisation
  error is ≈ 80–160× the norm of either released update on the §Q roster. This does not preclude training, but behavioural
  evaluation should include the adapter applied to BF16 and to the exact deployable form.
- If an adapter is merged and requantised, expect most changed elements to equalise (71–94 % on the roster) while the
  learned direction survives in projection; measure the delivered delta (Q(W + Δ) − Q(W)) on a roster as here.
- Record realised target names and counts, adapter rank, and the merged-delta spectrum, so future comparisons can use this
  report's metrics.

## 6. What this handoff does not establish

That any component produces the releases' reported efficiency; that rank 16 is sufficient or insufficient behaviourally;
that unchanged routers/experts imply unchanged recruitment; anything about either release's training method.
