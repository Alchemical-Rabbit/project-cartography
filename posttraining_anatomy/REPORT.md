# Project Cartography V — Comparative anatomy of reasoning-efficiency post-training

**Report.** CPU-only, read-only static census of the released BF16 weights of two Qwen4-35B-A3B derivatives against the
pinned stock checkpoint. No inference, training, adapter construction, merging, steering or intervention was performed.
The analysis plan was frozen in `PROTOCOL.md` (frozen prefix SHA-256 `53578876…4a92`, 20,472 bytes) before any derivative
payload byte was read; deviations are logged append-only in PROTOCOL §K.

| Subject | Repository @ pinned revision | Role |
|---|---|---|
| Stock | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` | reference (local BF16, all 33 shards SHA-256-verified) |
| Swift | `ukisai/Swift-Qwen4-35B-A3B` @ `b4be5d497ee6c2ac6312aa32f88fdfead364422e` | derivative |
| ThinkingCap | `bottlecapai/ThinkingCap-Qwen4-35B-A3B` @ `9273e6f8463052c255d8af74e48e11306859032c` | derivative |
| Stock (historical) | `Qwen/Qwen4-35B-A3B` @ `849378c8` (before the 2026-12-07/08 MTP update) | lineage control for MTP only |

Evidence labels: **[I]** inspected, **[R]** recomputed here, **[A]** publisher-reported, **[T]** third-party, **[X]** bounded
inference from measurements, **[P]** proposal, **[U]** unresolved/undisclosed. "Changed"/"unchanged" always means the
released BF16 bytes relative to the pinned stock; nothing here is a statement about training procedure, behaviour or function.

---

## 0. Principal findings

1. **Swift's released modification is exactly the public 130-tensor set and nothing else that was inspected [R].** All 40 QSA
   `q/k/v/o_proj` and all 90 GDN `in_proj_qkv/in_proj_z/out_proj` tensors differ (each compared in full); every other tensor
   whose bytes are known (1,184 tensors complete, cryptographically or by read) is bitwise identical. Routers, shared experts,
   shared-expert gates, GDN a/b and decay parameters, hyper-connections, embedding, readout, Engram projections and MTP are
   identical in full. Routed experts: no difference in any of 30,720 expert×projection units' inspected windows (78.1 % of
   routed-expert bytes proven or read); 13.1 GiB remain uninspected **[U]**.
2. **ThinkingCap modifies a strict superset [R]:** the same 130 QSA/GDN projections, plus GDN `in_proj_a`/`in_proj_b` in all
   30 GDN layers (the input-dependent decay and write-gate projections) and all 120 shared-expert projections. Its MTP block
   differs from the pinned stock but is bitwise identical to the pre-update stock `849378c8` — export lineage, not learning.
   Engram (whole table Xet-identical), routers, HC, embeddings/readout and decay parameters are identical.
3. **Neither derivative changes any static GDN timescale [R]:** `A_log` and `dt_bias` are bitwise identical in all 960 heads
   in both; Δlog10 h0 = 0 everywhere. Both are outcome class **B** (temporal parameters unchanged, geometry changes).
4. **The changes are small, dense and high-rank [R].** Relative Frobenius displacement ≈ 1.1e-3 (Swift) and ≈ 5e-4
   (ThinkingCap) per tensor; 12–28 % of elements change, ~65–75 % of them by exactly one BF16 ULP; deltas are orthogonal to
   W0 (no shrinkage component). A rank-16 truncation captures a median 13.8 % (Swift) / 24.2 % (ThinkingCap) of delta
   energy; 90 % of the energy needs rank ≈ 1,000–1,500 on 2,048-wide inputs.
5. **The two derivatives' update directions are not aligned [R]:** 0/130 common tensors are aligned beyond the frozen nulls;
   |cos(ΔS, ΔT)| ≤ 0.0044 (median 1.5e-4), sign agreement on co-changed elements 0.500, subspace overlaps at chance. The
   apparent head-wise co-variation of relative displacement is entirely a shared-W0-norm effect.
6. **Cartography IV's geometry–timescale correspondence survives unchanged [R]:** a frozen stock predictor applied to the
   released geometry gives Δρ = −0.0002 [−0.0014, 0.0010] (Swift) and +0.0005 [−0.0005, 0.0015] (ThinkingCap): no detectable
   change (neither D nor E).
7. **Adaptation magnitude depends modestly on stock timescale [R]:** after removing the dependence on stock head norm within
   layer, relative v displacement rises with log h0 in both derivatives (mean within-layer ρ = 0.32 and 0.22, Holm
   p = 0.002); z displacement in Swift (0.30) and out displacement in ThinkingCap (0.14) also; geometry-shape changes
   (T4, T5) show nothing.
8. **The learned changes are small relative to ordinary requantisation error, but survive it in projection [R]:** on the
   21-tensor roster ‖Δlearned‖ is ≈ 16 % (Swift) / 7 % (ThinkingCap) of the plain Q8_0 error and ≈ 1.3 % / 0.6 % of the Q4_K
   error; yet the projection of the delivered quantised difference onto Δlearned is retained (0.96–1.06) and the top-16
   learned directions are retained.

---

## 1. Stage A — artifact registry (`ARTIFACT_REGISTRY.json`)

- All three revisions resolve on the Hub; none gated by the API. Swift's card carries a `gated` YAML field while the API
  reports not gated **[I]**. Both derivative cards name `Qwen/Qwen4-35B-A3B` as base model; both Apache-2.0 **[I]**.
- Configs: `config.json` and `generation_config.json` git blobs are identical across all three **[I]**.
- Safetensors schema (1,466 tensors; 1,463 BF16 + 3 I64; 56,823,261,808 BF16 elements; 113,646,523,896 bytes) is identical
  across the three and reproduces the Temperance/Kimi manifest exactly **[R]**.
- Whole-file identity: Swift shares 10 shards (01–10) with stock by LFS SHA-256; ThinkingCap shares 26 (01–18, 21–26,
  29–30) **[I]**. Swift's headers omit `__metadata__` (32 bytes shorter), so whole-file hashes differ even where every tensor
  byte is identical; whole-file differences were never read as tensor differences.
- Stock history: the only weight change between `849378c8` and the pin is the MTP update (`e45bb952`, `c93e56b8`, both
  titled "Update MTP weights (1207)"); every non-MTP tensor is Xet-proven identical across the two stock revisions and every
  MTP tensor differs **[R]**.
- Swift history: `883127eb` first BF16 → `633b5c20` "with MTP + vision" → `c8c2d5b5`/`729a0671` "Fix MTP self_attn … to
  exact Dec-8 Qwen4 MTP (c93e56b8)" → `bb9d7d22` "Separate PLE shards" → pin (2026-12-11) **[I]**. ThinkingCap's weights were
  uploaded 2026-12-09 (`f36d502a`); later commits are card edits **[I]**.
- The Swift GSQ-RCO GGUF repository (`e7d39139`) and other GGUF conversions were registered and **not used** for the learned
  comparison (different quantisation) **[I]**.

## 2. Stage B — canonical correspondence (`TENSOR_CORRESPONDENCE.json`, `results/stage_b_verification.json`)

Every HF tensor was mapped to its GGUF counterpart in the local stock BF16 GGUF with an explicit transform (GDN value-head
permutation `j ↔ 2(j mod 16) + ⌊j/16⌋`, q/k/v and gate fusions, out_proj column-block permutation, conv1d v-channel
permutation, `ssm_a = −exp(A_log)`, the converter's `1 + w` norm storage, MTP `eh_proj` halves). 1,130 of 1,466 tensors
were checked **exactly** under the declared transforms (vision 333 and I64 Engram metadata 3 are absent from the GGUF);
`ssm_a` max relative error 5.7e-8 **[R]**. Cartography IV's GDN features recomputed from HF slices reproduce IV's cache
exactly (max |diff| 0.0 at layers 0, 13, 28) and its 960 h0 targets to 2.5e-8 in log10 **[R]**. Every GDN head carries a
`unit_id = qwen4.blk.<L>.gdn.vhead.<GGUF j>` shared with Cartography IV.

## 3. Acquisition and coverage

Bounded HTTP range reads only; every payload response was verified HTTP 206 with the exact requested `Content-Range`
before use; no whole-shard transfer occurred. Xet chunk-identity was used to prove bytes identical without download and
was validated on 96 random 64 KiB windows (16 per identity rule per derivative) — all identical **[R]**. Positive control:
an independently confirmed identical ThinkingCap shard is only 19–58 % Xet-provable, so "unproven" never means "changed".

| Phase | Content | Result |
|---|---|---|
| V | Xet-rule validation windows | 96/96 identical |
| P | one 4 KiB pilot block per expert×projection unit, Engram part, embed/readout, vision | Swift 9,649 blocks, 0 differ; ThinkingCap 4,024 blocks, 768 differ (all in MTP experts) |
| F1–F3 | full reads of the 130 claimed tensors, then all remaining non-expert tensors | — |
| H | stock `849378c8` bytes at ThinkingCap's differing MTP coordinates | ThinkingCap MTP = `849378c8` |
| F5 | full ThinkingCap MTP experts | — |
| F4 | embedding and readout (both) | identical |
| F7 | 64 KiB densification of routed-expert units, round-robin | 24,605 blocks, 0 differ |

Remote payload **12,616,512,673 bytes = 11.750 GiB (97.9 % of the 12 GiB authorisation)**; metadata/headers/Xet plans a
further ≈ 0.10 GB. Unknown bytes after acquisition: Swift 18.69 GB (16.4 % of the checkpoint: routed experts 14.08 GB,
MTP experts 1.51 GB, Engram parts 120–127 2.41 GB, vision 0.69 GB); ThinkingCap 4.75 GB (4.2 %: routed experts 4.23 GB,
vision 0.52 GB).

## 4. Stage C — Swift (`SWIFT_MODIFICATION_SCOPE.md`)

| Class | Tensors | Parameters |
|---|---:|---:|
| crypto_identical | 203 | 30.56 B |
| full_identical | 981 | 1.61 B |
| **full_different** | **130** | **1.279 B** |
| sampled_identical | 152 (routed experts 52, vision 90, Engram parts 8, MTP experts 2) | 23.37 B |
| sampled_different / not_inspected / correspondence_unresolved | 0 / 0 / 0 | — |

The 130 differing tensors are exactly the publicly claimed roster; zero differences outside it. Routed experts: every one of
30,720 decoder units has evidence; 23,424 are fully known and identical; the rest were inspected by pilot plus
densification windows with no difference. If a unit carried a dense change (≥ 1 % of its elements), one 4 KiB block would
miss it with probability ≈ 1e-9; with 0/30,720 detections the one-sided 95 % bound on the fraction of such units is
9.75e-5 (≈ 3 units). Sparse changes confined to uninspected bytes cannot be excluded **[U]**.

## 5. Stage D — ThinkingCap (`THINKINGCAP_MODIFICATION_SCOPE.md`)

| Class | Tensors | Parameters |
|---|---:|---:|
| crypto_identical | 455 | 47.88 B |
| full_identical | 597 | 1.85 B |
| **full_different** | **341** = 310 learned + 31 MTP lineage | 2.27 B (1.409 B learned) |
| sampled_identical | 73 (routed experts 11, vision 62) | 4.83 B |

Learned: QSA q/k/v/o (40), GDN qkv/z/out (90), **GDN a/b (60)**, **shared experts (120)**. MTP: 29 non-expert tensors
compared in full and both MTP expert tensors on every pilot block (1.57 M elements) are identical to `849378c8` (PROTOCOL
§K K1: labelled `stock_revision_difference`, excluded from learned-delta summaries). Routed experts: 0 of 30,720 units
differ; 28,356 fully known; 93.4 % of bytes proven or read.

**Overlap:** 130 tensors changed in both; 0 Swift-only; 180 learned ThinkingCap-only (+31 MTP lineage).

## 6. Stage E — delta anatomy (`results/delta_atlas_{swift,tc}.json`, `results/gdn_head_deltas.json`)

Computed in float64 from the exact BF16 bit patterns (no BF16 arithmetic). Medians over tensors:

| Component | Subject | changed frac | rel ‖Δ‖F | max \|Δ\| | 1-ULP share | ≤2-ULP | stable rank Δ | r50 / r90 / r95 | W0-parallel energy |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| GDN qkv | Swift | 0.245 | 1.08e-3 | 7.8e-3 | 0.73 | 0.84 | 37.6 | 452 / 1457 / 1694 | < 1e-4 |
| | TC | 0.191 | 5.15e-4 | 3.1e-4 | 0.65 | 0.79 | 12.7 | 212 / 1308 / 1594 | < 1e-4 |
| GDN z | Swift | 0.244 | 1.14e-3 | 3.9e-3 | 0.74 | 0.85 | 38.4 | 358 / 1247 / 1504 | < 1e-4 |
| | TC | 0.190 | 5.40e-4 | 4.9e-4 | 0.65 | 0.79 | 13.6 | 190 / 1124 / 1410 | < 1e-4 |
| GDN out | Swift | 0.215 | 1.04e-3 | 7.8e-3 | 0.75 | 0.86 | 14.5 | 340 / 1208 / 1470 | < 1e-4 |
| | TC | 0.144 | 3.73e-4 | 2.4e-4 | 0.66 | 0.79 | 6.1 | 174 / 1032 / 1330 | < 1e-4 |
| QSA q | Swift | 0.266 | 1.18e-3 | 2.0e-3 | 0.73 | 0.84 | 25.6 | 413 / 1431 / 1676 | < 1e-4 |
| | TC | 0.210 | 5.95e-4 | 3.1e-4 | 0.65 | 0.79 | 10.3 | 169 / 1266 / 1564 | < 1e-4 |
| QSA k | Swift | 0.284 | 1.09e-3 | 2.0e-3 | 0.72 | 0.84 | 32.0 | 109 / 352 / 414 | < 1e-4 |
| | TC | 0.238 | 5.78e-4 | 2.4e-4 | 0.64 | 0.78 | 15.8 | 60 / 324 / 396 | < 1e-4 |
| QSA v | Swift | 0.269 | 1.08e-3 | 3.9e-3 | 0.72 | 0.83 | 20.5 | 106 / 348 / 410 | < 1e-4 |
| | TC | 0.217 | 4.70e-4 | 2.4e-4 | 0.63 | 0.78 | 5.4 | 48 / 302 / 378 | < 1e-4 |
| QSA o | Swift | 0.189 | 0.97e-3 | 3.9e-3 | 0.76 | 0.86 | 13.4 | 328 / 1170 / 1436 | < 1e-4 |
| | TC | 0.121 | 3.03e-4 | 1.2e-4 | 0.66 | 0.80 | 5.3 | 150 / 948 / 1252 | < 1e-4 |
| GDN a/b | TC | 0.279 | 6.53e-4 | 2.4e-4 | 0.62 | 0.77 | 6.0 | 8 / 25 / 28 (of 32) | < 1e-4 |
| Shared experts | TC | 0.239 | 7.02e-4 (max 2.5e-3) | 7.6e-4 | 0.64 | 0.78 | 7.5 | 60 / 320 / 393 | < 1e-4 |

- Signed-zero-only changes: none. Sign changes: 0.11 % (Swift) / 0.15 % (ThinkingCap) of changed elements.
- The rounding floor (expected energy of BF16 rounding noise at the released values, Σ ulp²/12, relative to ‖Δ‖²) is 2–3
  for Swift and 5–30 for ThinkingCap: the deltas are at or below BF16 resolution in energy, and an update this small
  registers mainly on weights with fine ULPs, so the changed-element pattern is partly set by W0's element magnitudes. Changed-position overlap between the derivatives (Jaccard
  0.37, vs ≈ 0.12 for independent positions) is therefore not interpreted.
- Max |Δ| reaches 3.9e-3–7.8e-3 for Swift and ≤ 7.6e-4 for ThinkingCap — isolated larger steps on top of a dense ±1-ULP
  field; ULP displacements up to ≈ 29,000 occur only for weights near zero.
- Per GDN head (960 heads), Swift's relative displacement varies with coefficient of variation 0.15–0.20 by role
  (max/median ≤ 2.7); ThinkingCap's 0.08–0.12 (max/median ≤ 1.8). No head is unchanged; no head is an outlier.

## 7. §11 — concentration atlas (`results/concentration_atlas.json`; four separate views, never combined)

Fractions of the 56.82 B architectural parameters: Swift — verified changed 2.25 %, verified unchanged (crypto or full)
56.6 %, sampled-identical 41.1 %, by bytes unresolved 16.4 %; ThinkingCap — learned changed 2.48 % (+1.51 % MTP lineage),
verified unchanged 87.5 %, sampled-identical 8.5 %, by bytes unresolved 4.2 %.

| View | Swift | ThinkingCap |
|---|---|---|
| **1. Parameter count of changed tensors** | GDN qkv 503 M (39 %), z 252 M, out 252 M, QSA q 168 M, o 84 M, k 10 M, v 10 M | same 1.279 B + shared experts 126 M + GDN a/b 3.9 M |
| **2. Update energy Σ‖Δ‖² (total 1.309 vs 0.329)** | qkv 42.2 %, z 20.0 %, out 16.8 %, q 12.5 %, o 6.8 %, v 1.1 %, k 0.7 % (effective components 3.8) | qkv 32.9 %, **shared 28.3 %**, z 16.3 %, q 11.3 %, out 7.3 %, o 2.1 %, k 0.8 %, v 0.8 %, a/b 0.3 % (effective 4.3) |
| **3. Typical relative displacement** (param-weighted rel ‖Δ‖F) | 0.96e-3–1.25e-3 across all seven components — nearly uniform | 2.9e-4 (o) – 6.4e-4 (a/b); **shared experts 1.12e-3** |
| **4. Maximum / outlier** | max rel ‖Δ‖F 1.66e-3 (QSA q); max \|Δ\| 7.8e-3 (GDN qkv/out) | max rel 2.52e-3 (shared expert); max \|Δ\| 7.6e-4 (shared expert) |

- Energy per parameter: Swift 0.9–1.3e-9 for every component; ThinkingCap 0.8–2.8e-10 except shared experts 7.4e-10.
- Depth: Swift's energy rises with depth (Spearman over 40 layers 0.69; last 10 layers 33.4 %, first 10 18.8 %; effective
  layers 35.5/40). ThinkingCap's is flat (ρ = −0.02; effective layers 39.6/40).
- Expert-index variation: no routed expert unit differs in either derivative, so there is none to report.
- Larger displacement is not evidence of larger functional contribution.

## 8. Stage F — Swift vs ThinkingCap alignment (`results/alignment.json`)

130 tensors qualify in both (support threshold ≥ 1 % and ≥ 1,000 changed elements); 180 ThinkingCap-only tensors are
reported as asymmetries, not given alignment statistics.

| Measure | Result |
|---|---|
| cos(ΔS, ΔT) | median 1.5e-4; range −1.2e-3 … 4.4e-3; 76 positive / 54 negative |
| Aligned beyond nulls (frozen rule: every family and the W0-residual) | **0 / 130** |
| Tensors exceeding ≥ 1 family | 7 (mixed signs; 2 exceed 4 of 5 families: L26 qkv cos +0.0013, L32 qkv cos −0.0012) |
| W0-parallel component | negligible (residual cos = cos to 4 digits) |
| Sign agreement on elements changed in both | 0.500 (0.498–0.505) |
| Row-/column-wise cos | p10–p90 ≈ ±0.02, centred on 0 |
| Top-16 subspace overlap (mean cos² of principal angles) | left 0.016, right 0.0075 vs chance 0.002–0.008; smallest principal angle median 73° / 81° |
| Overlap of each Δ's top-16 with W0's top-16 | 0.005–0.011 (near chance) |
| Requantisation reference (registered) | \|cos(Δq8(W0), Δq4(W0))\| median 3.6e-4 (max 2.1e-3) on the §Q roster — the same order as \|cos(ΔS, ΔT)\| there (median 4.0e-4, max 2.0e-3) |
| Spectral similarity | ThinkingCap spectra are more concentrated (stable rank 2–4× lower); median max gap in cumulative energy 0.15 |
| Layer-wise co-variation of rel ‖Δ‖F | Spearman −0.07 (GDN out) to 0.54 (QSA v); descriptive (10–30 layers) |

**Head-wise co-variation is a shared-reference artefact.** Within layer, relative displacement co-varies strongly between the
two derivatives (v 0.85, z 0.88), but relative displacement is dominated by the shared stock head norm (Spearman of rel
‖Δ‖ with ‖W0‖: −0.84 to −0.95), while the **absolute** head displacements are uncorrelated or anti-correlated between the
derivatives (v −0.22, z −0.09, out −0.26). Swift's absolute head displacement increases with ‖W0‖ (ρ ≈ +0.5), ThinkingCap's
decreases (ρ ≈ −0.7).

**Conclusion [R]:** the two releases changed the same tensor population of the same reference in mutually orthogonal
directions; the largest shared directional component (cos 0.0044) corresponds to < 2e-5 of either delta's energy. Shared
modification sites are a shared-reference fact; there is no evidence of a shared update direction.

## 9. §13 — low-rank feasibility (`results/lowrank.json`)

Seven LoRA target types; energy captured by the optimal rank-r truncation of the released delta.

| r | Swift param-weighted | Swift median | TC param-weighted | TC median | Swift merge floor | TC merge floor | LoRA params (all 130 targets) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.131 | 0.084 | 0.152 | 0.162 | 0.975 | 0.905 | 3,563,520 |
| 8 | 0.152 | 0.109 | 0.187 | 0.200 | 0.965 | 0.877 | 7,127,040 |
| **16** | **0.179** | **0.138** | **0.231** | **0.242** | **0.953** | **0.841** | **14,254,080** |
| 32 | 0.217 | 0.177 | 0.291 | 0.296 | 0.932 | 0.792 | 28,508,160 |
| 64 | 0.264 | 0.224 | 0.366 | 0.367 | 0.915 | 0.715 | 57,016,320 |
| 128 | 0.332 | 0.299 | 0.453 | 0.454 | 0.870 | 0.599 | 114,032,640 |

Merge floor = ‖(bf16(W0 + Δ_r) − W0) − Δ‖²/‖Δ‖², the error left when the rank-r approximation is merged and rounded as a
released file would be. Kimi's rank-16 count (14,254,080; QSA 3,440,640 + GDN 10,813,440) reproduces exactly.

Rank-16 comparisons (medians): random 16-dim input subspaces capture exactly their chance share (r/n); W0's leading
16-dim subspaces capture chance or slightly above (right 0.0096 vs 0.0078 for GDN qkv; two-sided ≤ 6e-4); the top-16 rows
or columns by Δ energy capture 0.6–9 %; parameter-matched row/column-restricted updates 2–15 %. By component, rank-16
captures most in QSA v/k (Swift 0.18/0.17; ThinkingCap 0.37/0.31) and least in GDN qkv/z (Swift 0.11/0.12).

**Assessment [R/X]:** neither release is geometrically compatible with a rank-16 budget in the sense of reproducing its
delta — 76–86 % of the energy lies beyond rank 16 and 90 % needs rank ≈ 1,000–1,500. The deltas do not concentrate in W0's
dominant subspaces, in a few rows/columns, or in a few directions. This does not show that LoRA was not used (high-rank or
multiple merged adapters, multi-stage training and BF16 rounding all raise apparent rank) and does not show that a rank-16
adapter cannot produce the same behaviour. No adapter was generated.

## 10. Stage G — GDN temporal co-adaptation (`results/gdn_temporal.json`, `results/gdn_temporal_heads.json`)

Instrument checks: stock targets vs IV 2.5e-8; stock features vs IV cache 4.4e-16; stock out-of-fold predictions vs IV
stage C 1.1e-8 **[R]**. Stock reference: within-layer Spearman 0.522 [0.433, 0.605], R² 0.192.

| | Swift | ThinkingCap |
|---|---|---|
| G1 `A_log`, `dt_bias` | bitwise identical, 960/960 heads; Δlog10 h0 = 0 | bitwise identical, 960/960; Δlog10 h0 = 0 |
| G2 geometry (q/k/v/z rows) | changed | changed |
| **Outcome A/B/C** | **B** | **B** |
| G3 frozen stock predictor Δρ [95 % layer bootstrap] | −0.00018 [−0.0014, +0.0010] | +0.00045 [−0.0005, +0.0015] |
| **Outcome D/E** | **no detectable change** | **no detectable change** |
| Pooled R² (stock OOF → released, frozen) | 0.1921 → 0.1921 | 0.1921 → 0.1921 |
| Δ frozen prediction, residual-SD units (p50 / p90 / max) | 0.0006 / 0.0018 / 0.034 | 0.0004 / 0.0009 / 0.0020 |
| G4 within-derivative refit, within-layer ρ | 0.522 | 0.522 |
| G5 shared-q/k pairs ρ(Δy, Δŷ) stock → released | 0.5088 → 0.5092 | 0.5088 → 0.5089 |

The relationship survives because the released geometry moved by ≈ 0.1 % (Swift) / 0.05 % (ThinkingCap) — two orders of
magnitude below what would move the frozen predictor. Outcome classes are static descriptions only. Note for ThinkingCap:
the static h0 is unchanged, but the realised per-token decay `g_t` and write strength `β_t` depend on `in_proj_a/b`, which
changed; realised decay is not measurable statically.

## 11. §15 — timescale-dependent adaptation (`results/timescale_dependence.json`)

Registered family of 10 tests; statistic = mean within-layer Spearman with stock log10 h0 over 30 layers; T1–T3 residualised
within layer on log stock Frobenius norm; 5,000 within-layer permutations (minimum attainable p = 2.0e-4); Holm over 10.

| Test | Swift ρ [95 % CI] | Holm p | ThinkingCap ρ [95 % CI] | Holm p |
|---|---|---:|---|---:|
| T1 rel. v displacement | **0.316** [0.248, 0.386] | 0.002 | **0.223** [0.119, 0.321] | 0.002 |
| T2 rel. z displacement | **0.300** [0.209, 0.384] | 0.002 | 0.060 [−0.040, 0.157] | 0.38 |
| T3 rel. out displacement | −0.023 [−0.085, 0.037] | 0.76 | **0.141** [0.075, 0.209] | 0.002 |
| T4 Δ v stable rank | −0.051 [−0.090, −0.011] | 0.57 | 0.053 [−0.000, 0.104] | 0.57 |
| T5 Δ v colcorr_top_share | 0.029 [−0.039, 0.095] | 0.76 | −0.050 [−0.113, 0.019] | 0.57 |

Positive ρ: at a fixed stock matrix norm within a layer, heads with longer static half-lives received larger relative
updates. The unresidualised correlations are weak (T1 0.08 / −0.03; T2 0.15 / −0.01), so the effect is conditional on the
norm control, which is required because relative displacement is dominated by 1/‖W0‖ (§8) and head norm is itself coupled to
h0 (Cartography IV). Shared-q/k pair versions agree in sign (T1 0.36 / 0.28). Geometry-shape changes are null. No semantic
role is assigned to short- or long-lived heads.

## 12. Stage H — Engram

| Item | Swift | ThinkingCap |
|---|---|---|
| Table (128 parts) | 120 parts Xet-identical; parts 120–127 sampled-identical (64 × 4 KiB each); 94.1 % of table bytes known | all 128 Xet-identical |
| Addressing metadata (I64 `layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) and config | identical (full; config identical) | identical (Xet) |
| N-gram head organisation (`ngram_size` 3, 8 heads per n-gram, 128 parts) | unchanged (config + metadata) | unchanged |
| Key/value projections | identical | identical |
| Conv, norms | identical | identical |

Static parameter preservation only. Upstream QSA/GDN changes alter Engram's inputs, so contextual gating and use can change.

## 13. Stage I — hyper-connections and expert machinery

| Component | Swift | ThinkingCap |
|---|---|---|
| HC read-side norm (80) | identical | identical |
| HC mixed-input formation `input_mix_weight_down/up` (160) | identical | identical |
| HC write/injection `block_inject` (80) | identical | identical |
| Final HC reduction (3) | identical | identical |
| Routers (40) | identical | identical |
| Shared-expert gates (40) | identical | identical |
| Shared experts (120) | identical | **changed** |
| Routed experts (80 tensors, 30,720 units) | no difference found (78.1 % of bytes) | no difference found (93.4 %) |

For Swift the entire routing apparatus is statically fixed (to the stated coverage), so any change in recruitment would be
induced upstream. **Gemini/Astra recommendation:** the static results motivate one bounded native measurement —
teacher-forced identical-token capture of router top-8 sets, shared-expert gate, HC weights, GDN realised `g_t`/`β_t` and
the Engram gate on stock, Swift and ThinkingCap (`NATIVE_COMPARATIVE_ACQUISITION_PROPOSAL.md`, [P]). Not run here.

## 14. §18 — quantisation and export controls (`results/quant_controls.json`)

Roster: GDN layers 0/13/26 (qkv, z, out) and QSA layers 3/19/35 (q/k/v/o); plain matched requantisation with the pinned
ggml (`ggml_quantize_chunk`, no imatrix) in GGUF tensor layout; the stock UD-Q4_K_M stores all 21 roster tensors as Q8_0.

| Metric (median over 21) | Swift Q8_0 | Swift Q4_K | TC Q8_0 | TC Q4_K |
|---|---:|---:|---:|---:|
| ‖Δlearned‖ / ‖Δquant‖ | 0.162 | 0.0127 | 0.072 | 0.0064 |
| cos(Δlearned, Δquant) | ≈ 0 (< 1e-4) | ≈ 0 | ≈ 0 | ≈ 0 |
| projection retention ⟨Δdelivered, Δlearned⟩/‖Δlearned‖² | 1.000 | 0.998 | 1.002 | 1.005 |
| distortion ‖Δdelivered − Δlearned‖²/‖Δlearned‖² | 5.5 | 557 | 14.3 | 972 |
| cos(Δdelivered, Δlearned) | 0.39 | 0.042 | 0.26 | 0.032 |
| BF16-changed elements equalised by quantisation | 89.8 % | 70.9 % | 94.2 % | 90.4 % |
| top-1 singular-direction retention | 0.999 | 0.994 | 1.001 | 1.014 |

Per tensor, Swift's ratio to the Q8_0 (= UD) error ranges 0.09–0.22, ThinkingCap's 0.035–0.10. **No learned change on the
roster is large relative to quantisation error in norm.** The learned direction is nevertheless carried in projection by
the delivered difference Q(W_rel) − Q(W_stock), because round-to-nearest acts linearly on average and the learned and
quantisation deltas are orthogonal; it is accompanied by 5–1,000× more energy in other directions. Whether that preserves
behaviour is a native question. No quantised checkpoint was generated.

## 15. §19 — statistical notes

Exact statements (full_different/full_identical/crypto) are finite-population facts. Sampled statements are reported with
coverage and a design-based bound and never promoted to equality. Head and layer tests preserve shared q/k groups, use
layer bootstraps and within-layer permutations, and are Holm-corrected within the registered family. Two derivatives are
not replicates; 130 tensors are not independent evidence of a shared recipe.

## 16. §20 — Temperance

See `TEMPERANCE_COMPONENT_SELECTION_HANDOFF.md`. Summary: both releases modify all seven of Kimi's targets and leave the
static timescales and routing machinery alone, which supports QSA + GDN as the base target set but does not select between
QSA and GDN. ThinkingCap adds GDN a/b and shared experts. Neither release's delta is reproducible at rank 16. The smallest
comparison that separates computational execution from reasoning behaviour is a matched-budget GDN-only vs QSA-only pair
(plus stock), measured in both a teacher-forced execution frame and a free-running behavioural frame.

## 17. §21 — AR-Prime interpretation

- **Fixed heterogeneous timescales:** both released post-trainings changed computation while keeping every static
  timescale (`A_log`, `dt_bias`) bitwise fixed. A fixed-timescale regime is therefore not an exotic constraint: it is what
  both publicly released efficiency adaptations of this model actually shipped.
- **Learned timescales:** these releases provide no evidence for or against learning them; neither changed them, whether by
  freezing or by negligible gradient cannot be determined.
- **Computational adaptation within fixed regimes:** the adaptation acts on q/k/v/z/out (both) and on the input-dependent
  gate projections a/b (ThinkingCap) — the dynamic part of the decay, not its static scale. AR-Prime should treat these as
  distinct levers.
- **Geometry–timescale correspondence under continued training:** at these update sizes (≈ 1e-3 relative) the
  correspondence is unchanged to within ±0.0015 in ρ. That is weak evidence of stability: it bounds drift for small
  adaptations only.
- **Stability of a specialised configuration:** update magnitude is not uniform over timescales — at fixed norm,
  longer-lived heads' v (and, in Swift, z) projections moved relatively more. Under longer adaptation this predicts
  differential drift by timescale, which AR-Prime's continued-training monitoring could check. Nothing here modifies the
  AR-Prime protocol.

## 18. §22 — Theta

Not used. No unresolved GDN question required it; Theta-3B was not downloaded.

## 19. Stopping rules and deviations

No stopping rule fired: revisions verified, correspondence exact, Xet validation 96/96, budget sufficient for every
registered non-expert conclusion (the expert statements are bounded, not complete), deltas well above zero but near the
BF16 rounding floor (identity and magnitude statements were kept separate), alignment not explained by W0-parallel
components (there is none). Deviations K1–K7 in PROTOCOL §K: ThinkingCap MTP lineage exclusion (K1); merge-floor double
rounding (K2); spectrum-matched rank (K3); F7 restart (K4); Stage F execution and null counts (K5); Stage F child-process
memory not recorded (K6); first Stage F run stopped and rerun in parallel (K7).

## 20. Resources (`results/resource_accounting.json`, `results/resources.jsonl`)

| Item | Value |
|---|---|
| Remote payload | 12,616,512,673 B (11.750 GiB; 97.9 % of budget) — Swift 6.97 GB, ThinkingCap 5.53 GB, stock `849378c8` 0.11 GB |
| Remote metadata / headers / Xet plans | 72.4 MB / 0.56 MB / 27.3 MB; 45,078 ledger rows; 3,691 Xet reconstruction queries |
| Elapsed, acquisition and setup (A, B, identity maps, plan, acquisition) | ≈ 1.0 h summed process wall |
| Elapsed, post-retrieval analysis (C/D, E, F, LR, G, Q, export) | ≈ 0.9 h wall-clock (F ran concurrently with LR/G/Q), plus ≈ 0.1 h for an aborted serial F run and ≈ 5 min GDN feature caching — within the 2-hour soft budget |
| CPU time (all logged runs) | 41,346 CPU-s ≈ 11.5 CPU-h (E 17,044; LR 12,586; F 9,095; B 1,054; acquisition 922); ≤ 16 BLAS threads on a 64-core host |
| Peak RSS | 135.8 GiB (Stage B: file-backed pages of the memory-mapped local stock safetensors and BF16 GGUF); analysis stages ≤ 16.5 GiB; Stage F workers not recorded (K6) |
| Caches (git-ignored `external/`) | fetched bytes 12.69 GB; Xet plans 5.5 MB; SVD/feature cache 3.99 GB |
| Committed results / export | 39 MB / 28 MB JSON |
| GPU | none; no subject-model inference; no dense F32 copy of any subject model |

## 21. §27 — required answers

1. **Swift tensors verified changed:** exactly 130 — GDN `in_proj_qkv`, `in_proj_z`, `out_proj` in all 30 GDN layers and
   QSA `q_proj`, `k_proj`, `v_proj`, `o_proj` in all 10 QSA layers, each compared in full **[R]**.
2. **Swift tensors verified unchanged:** 1,184 completely (203 cryptographically, 981 by full read) — every other
   non-vision tensor except 52 routed-expert tensors, 8 Engram parts and 2 MTP expert tensors, and 243 of 333 vision tensors;
   a further 152 are sampled-identical (no difference in any inspected byte), not verified unchanged **[R]**.
3. **QSA/GDN-restricted released adaptation:** yes for Swift's released BF16 checkpoint: every difference found is in QSA
   or GDN computational projections; routers, shared experts, gates, HC, Engram, embeddings, readout and MTP are identical in
   full; routed experts are identical in every inspected byte (78.1 %) **[R]**, with residual uncertainty for sparse changes
   in 13.1 GiB of uninspected expert bytes **[U]**. ThinkingCap's release is not restricted to QSA/GDN computational projections.
4. **The 130-tensor claim:** reproduces exactly — the same 130 tensors, all different, none different outside the roster **[R]**.
5. **Advertised MoE optimisation, unresolved:** whether routed-MoE/MLP optimisation took place during training and was not
   exported, or never took place [U]; whether sparse changes exist in the uninspected 21.9 % of routed-expert bytes [U]
   (dense unit-level changes bounded at < 1e-4 of units); the training recipe, data, optimiser and adapter structure [U].
   The released shared experts and routers are verifiably unchanged, consistent with the GSQ procedure's description [A/R].
6. **ThinkingCap's actual scope:** 310 learned tensors — the 130 QSA/GDN projections, GDN `in_proj_a/b` (60) and all
   shared-expert projections (120) — plus a 31-tensor MTP block equal to the pre-update stock `849378c8` **[R]**.
7. **Common modifications:** the 130 QSA q/k/v/o and GDN qkv/z/out projections, and nothing else **[R]**.
8. **Aligned beyond nulls:** no — 0/130; |cos| ≤ 0.0044, sign agreement 0.500, subspace overlaps at chance, comparable to
   the cosine between two independent requantisation errors of the same tensor **[R]**.
9. **Rank-16 energy:** median per tensor 13.8 % (Swift) and 24.2 % (ThinkingCap); parameter-weighted 17.9 % / 23.1 %;
   merging and rounding the rank-16 approximation leaves 95 % / 84 % relative error **[R]**.
10. **Recurrent decay parameters:** preserved bitwise in both (`A_log`, `dt_bias`, all 960 heads). ThinkingCap changed the
    input-dependent gate projections `in_proj_a/b` **[R]**.
11. **IV's geometry–timescale relationship:** survives — frozen-predictor Δρ CIs [−0.0014, 0.0010] and [−0.0005, 0.0015];
    refits and shared-q/k pair statistics unchanged to 3 decimals **[R]**.
12. **Adaptation magnitude vs original timescale:** yes, modestly and conditionally on head norm: norm-residualised relative v
    displacement increases with log h0 (ρ 0.32 Swift, 0.22 ThinkingCap; Holm p 0.002); z in Swift (0.30) and out in
    ThinkingCap (0.14) also; geometry-shape changes no **[R]**.
13. **Engram tables and projections:** ThinkingCap — table, metadata, projections, conv and norms all identical (table fully
    Xet-proven). Swift — projections, conv, norms, metadata identical; 120/128 table parts proven identical, 8 parts
    sampled-identical **[R]**. Static only.
14. **HC, routers, experts:** HC (all 323 tensors), routers and shared-expert gates identical in both; shared experts
    identical in Swift and changed in ThinkingCap; routed experts identical in every inspected byte in both (78.1 % / 93.4 %
    of bytes) **[R]**.
15. **Changes large relative to quantisation error:** none on the roster in Frobenius norm (ratios 0.035–0.22 vs Q8_0 and
    < 0.02 vs Q4_K); learned directions remain present in projection after both **[R]**. Larger than the BF16
    rounding floor: all of them by construction (they are the changed bytes).
16. **Findings informing Temperance's initial LoRA targets:** (a) both releases modify all seven of Kimi's target types and
    Swift modifies only those **[R]**; (b) static timescales untouched in both, so no evidential basis for temporal-parameter
    adaptation as an initial arm **[R]**; (c) ThinkingCap adds GDN a/b and shared experts, the two evidence-backed extensions
    **[R]**; (d) routed experts and routers unchanged in both, so routed-expert extension has the weakest release support
    **[R/U]**; (e) released deltas are high-rank, near BF16 resolution and below Q8_0 requantisation error, so evaluation must
    not rely on reproducing release geometry and must test the actual deliverable precision **[R/X]**.
17. **Needing native behavioural investigation:** expert recruitment and shared-gate use under modified QSA/GDN inputs;
    realised GDN decay/write gates (especially ThinkingCap's a/b change); Engram gating; HC mixing; whether the timescale-
    dependent update pattern has functional consequences; whether quantised deliverables preserve behaviour; whether a
    rank-16 adapter reproduces either release's behaviour; ThinkingCap's speculative-decoding behaviour with the pre-update MTP.
18. **Unsupported because of incomplete acquisition or lineage:** complete equality of routed experts (both), Swift MTP
    experts (6.45 % inspected), Swift Engram parts 120–127, and 90/62 vision tensors; every claim about training method
    (LoRA use and rank, MoE optimisation, data, optimiser, snapshot); whether ThinkingCap's MTP lineage was intentional;
    any behavioural, causal or "reasoning-component" attribution.

## 22. File index

`PROTOCOL.md` (frozen plan + §K) · `ARTIFACT_REGISTRY.json` · `TENSOR_CORRESPONDENCE.json` · `SWIFT_MODIFICATION_SCOPE.md` ·
`THINKINGCAP_MODIFICATION_SCOPE.md` · `TEMPERANCE_COMPONENT_SELECTION_HANDOFF.md` · `NATIVE_COMPARATIVE_ACQUISITION_PROPOSAL.md`
· `HANDOFF.md` · `results/`: `scope_*.json` (equality/coverage ledger), `scope_expert_units.json`, `delta_atlas_*.json`,
`gdn_head_deltas.json`, `concentration_atlas.json`, `alignment.json`, `lowrank.json`, `gdn_temporal*.json`,
`timescale_dependence.json`, `quant_controls.json`, `acq_*.json`, `identity_map_*.json`, `acquisition_plan.json`,
`resource_accounting.json`, `unresolved.json`, `resources.jsonl` · `export/posttraining_anatomy_v1/` (`mri.posttraining_anatomy/1`)
· `scripts/` · `run_all.sh`.
