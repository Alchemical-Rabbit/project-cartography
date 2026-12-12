# Swift — released BF16 modification scope (Cartography V, Stage C)

Subject `ukisai/Swift-Qwen4-35B-A3B` @ `b4be5d497ee6c2ac6312aa32f88fdfead364422e`; reference
`Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8`. Released-checkpoint deltas only. Evidence labels:
**[I]** inspected, **[R]** recomputed here, **[A]** publisher claim, **[T]** third-party, **[X]** bounded inference,
**[U]** unresolved. Machine-readable: `results/scope_swift.json`, `results/scope_summary.json`,
`results/scope_expert_units.json`, `results/delta_atlas_swift.json`.

## 1. Answer

**The released Swift BF16 checkpoint differs from the pinned stock in exactly the 130 tensors of the public claim** —
GDN `in_proj_qkv`, `in_proj_z`, `out_proj` in all 30 GDN layers and QSA `q_proj`, `k_proj`, `v_proj`, `o_proj` in all 10
QSA layers — **and in no other tensor whose bytes are known.** Every one of the 130 was compared in full against the local
stock BF16 values (all 130 `full_different`). Every other non-routed-expert, non-Engram-table, non-vision tensor (793
tensors including embeddings, readout, routers, shared experts, GDN a/b / decay / conv / norm, hyper-connections, Engram
projections, all QSA norms and indexers, and the whole MTP block) is bitwise identical to stock **[I/R]**.

What is not complete: 21.9 % of routed-expert bytes (13.1 GiB), 93.5 % of MTP routed-expert bytes (1.40 GiB), 8 of 128
Engram table parts (2.24 GiB) and 77 % of vision bytes (0.64 GiB) were neither cryptographically proven nor read; in all
of them **no difference was found** in any inspected byte (`sampled_identical`). The routed-expert statement is
therefore "identical in 78.1 % of bytes and in every one of 30,720 expert×projection units' inspected windows", not
"complete equality" **[R]**.

## 2. Evidence classes (1,466 tensors)

| Class | Tensors | BF16 parameters | How |
|---|---:|---:|---|
| `crypto_identical` | 203 | 30.56 B | whole-file SHA-256 identity (shards 1–10) or Xet chunk identity covering every byte |
| `full_identical` | 981 | 1.61 B | every unproven byte read (ranged, HTTP 206) and compared with the local stock |
| `full_different` | **130** | **1.279 B** | read in full; ≥1 BF16 element differs |
| `sampled_identical` | 152 | 23.37 B | routed experts 52, vision 90, Engram parts 8, MTP experts 2; no difference in any inspected byte |
| `sampled_different` / `not_inspected` / `correspondence_unresolved` | 0 / 0 / 0 | — | — |

Xet identity was validated on 48 × 64 KiB windows (16 per identity rule) — all byte-identical — before being relied on.

## 3. Component table

| Component | Tensors | Verdict | Coverage |
|---|---:|---|---|
| QSA `q/k/v/o_proj` | 40 | **changed** (all 40) | full |
| GDN `in_proj_qkv`, `in_proj_z`, `out_proj` | 90 | **changed** (all 90) | full |
| GDN `in_proj_a`, `in_proj_b` | 60 | identical | full |
| GDN `A_log`, `dt_bias` (decay) | 60 | identical | full |
| GDN `conv1d`, `norm` | 60 | identical | full |
| QSA `q_norm`/`k_norm`, indexer (`index_qk_proj`, layernorms) | 50 | identical | full |
| Router `mlp.gate` | 40 | identical | full |
| Shared experts (gate/up/down) + `shared_expert_gate` | 160 | identical | full |
| Routed experts `gate_up_proj`, `down_proj` | 80 | **no difference found** | 28 tensors Xet-complete; 52 sampled; 78.14 % of bytes known |
| Hyper-connections: read-side `hc_norm` (80), mixed-input `input_mix_weight_down/up` (160), `block_inject` (80), final mixer (3) | 323 | identical | full |
| Embedding `embed_tokens`, readout `lm_head` | 2 | identical | full (1.94 GiB read) |
| Engram table (128 parts) | 128 | **no difference found** | 120 parts Xet-complete; parts 120–127 sampled (64 × 4 KiB each) |
| Engram I64 addressing metadata, key/value projections, conv, norms | 9 | identical | full |
| MTP (all non-routed-expert tensors) | 29 | identical to the **pinned** stock | full |
| MTP routed experts | 2 | **no difference found** | 6.45 % of bytes inspected |
| Vision tower | 333 | **no difference found** | 243 tensors complete (46 Xet, 197 read), 90 sampled |

## 4. Routed experts and the advertised MoE optimisation

The Swift training card describes routed-MoE/MLP-directed optimisation **[A]**; the GSQ-RCO GGUF procedure says routed
and shared experts are copied unchanged **[A]**; a third-party audit reported the 130 changed safetensors **[T]**.

Measured **[R]**: shared experts, routers and shared-expert gates are bitwise identical in full. For routed experts, each of
the 30,720 decoder (expert, projection) units — gate rows, up rows, down — has evidence: 23,424 units are fully known
(Xet-proven and/or read) and identical; the remaining 7,296 units were inspected with one pilot block (4 KiB at a
SHA-256-seeded position) plus densification blocks (64 KiB) and none differs. Across all 30,720 units no element differs.
Detection: a unit whose elements changed densely (≥ 1 %) would be missed by a single 4 KiB block with probability ≤ 1e-9;
with 30,720 units and no detection, the one-sided 95 % bound on the fraction of units carrying a dense change is 9.8e-5
(≈ 3 units). Sparse or row-local changes confined to the 13.1 GiB of uninspected expert bytes cannot be excluded **[U]**.

**Reading [X]:** the released Swift BF16 export does not carry a dense routed-expert modification. Whether a routed-MoE
optimisation existed in training and was dropped at export/merge, or never existed, cannot be decided from the release.

## 5. Magnitude of the 130 changes (separate from scope)

All 130 are dense, small, BF16-resolution displacements (`results/delta_atlas_swift.json`, medians over tensors):

| Component | changed fraction | relative ‖Δ‖F / ‖W0‖F | max \|Δ\| | ±1-ULP share of changes | stable rank of Δ | energy in top-16 directions |
|---|---:|---:|---:|---:|---:|---:|
| GDN `in_proj_qkv` | 0.245 | 1.08e-3 | 7.8e-3 | 0.73 | 37.6 | 0.114 |
| GDN `in_proj_z` | 0.244 | 1.14e-3 | 3.9e-3 | 0.74 | 38.4 | 0.118 |
| GDN `out_proj` | 0.215 | 1.04e-3 | 7.8e-3 | 0.75 | 14.5 | 0.137 |
| QSA `q_proj` | 0.266 | 1.18e-3 | 2.0e-3 | 0.73 | 25.6 | 0.143 |
| QSA `k_proj` | 0.284 | 1.09e-3 | 2.0e-3 | 0.72 | 32.0 | 0.171 |
| QSA `v_proj` | 0.269 | 1.08e-3 | 3.9e-3 | 0.72 | 20.5 | 0.178 |
| QSA `o_proj` | 0.189 | 0.97e-3 | 3.9e-3 | 0.76 | 13.4 | 0.127 |

Deltas are orthogonal to the stock weights (median cos(Δ, W0) ≈ 0; W0-parallel energy < 1e-4): no shrinkage/decay
component. 318.1 M elements changed in total; 0.1 % of them change sign. Energy is spread over all 40 layers (effective
layer count 35.5 of 40), mildly concentrated in the last layers (L37, L33, L39, L38 hold 5–7 % each).

## 6. Export history (registry, [I])

- `883127eb` (first BF16 upload): shards 01–18, 20–26, 28–30 and the index SHA-256-identical to stock; 19, 27, 31–33 differed.
- `633b5c20` "Upload updated … BF16 weights (with MTP + vision)": shards 12–31 equal to the current files.
- `c8c2d5b5`, `729a0671`: "Fix MTP self_attn weights … to exact Dec-8 Qwen4 MTP (c93e56b8)" — consistent with the measured
  identity of Swift's MTP block to the **pinned** stock.
- `bb9d7d22`: "Separate PLE shards": shards 01–10 exact stock; new `model-00011-weights.safetensors`; index differs from stock
  only by moving 10 tensors into that file. Headers carry no `__metadata__` (32 bytes shorter than stock), so whole-file hashes
  differ even where every tensor byte is identical; whole-file differences were never read as tensor differences.
- The GSQ-RCO GGUF repository (`e7d39139`) is a publisher conversion and was excluded from the learned-release comparison.

## 7. What this does not establish

Static parameter identity only. Unchanged routers and experts do **not** imply unchanged expert recruitment: the modified
QSA/GDN projections change the router and expert inputs. No behavioural, functional or causal claim is made.
