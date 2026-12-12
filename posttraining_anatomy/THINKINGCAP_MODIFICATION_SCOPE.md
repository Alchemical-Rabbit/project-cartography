# ThinkingCap — released BF16 modification inventory (Cartography V, Stage D)

Subject `bottlecapai/ThinkingCap-Qwen4-35B-A3B` @ `9273e6f8463052c255d8af74e48e11306859032c`; reference
`Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8`; historical reference `849378c8` (stock before the
2026-12-07/08 MTP update). Released-checkpoint deltas only; ThinkingCap's optimisation scope, data and snapshot are
undisclosed **[U]**. Machine-readable: `results/scope_tc.json`, `results/scope_summary.json`, `results/delta_atlas_tc.json`.

## 1. Answer

**Scope (what differs from the pinned stock):** 341 of 1,466 tensors, in three groups **[I/R]**:

1. **Learned release changes — 310 tensors, all compared in full:**
   - the same 130 QSA/GDN computational projections that Swift changes (GDN `in_proj_qkv`, `in_proj_z`, `out_proj` × 30;
     QSA `q/k/v/o_proj` × 10);
   - **GDN `in_proj_a` and `in_proj_b` in all 30 GDN layers (60 tensors)** — the projections that form the per-token decay
     (`a`) and write-strength (`b`, β) gate inputs;
   - **all 120 shared-expert projections** (`shared_expert.gate_proj/up_proj/down_proj` × 40 layers).
2. **Export lineage — 31 tensors:** the entire MTP block differs from the pinned stock but is **bitwise identical to the
   pre-update stock `849378c8`** (29 non-expert MTP tensors compared in full; the two MTP routed-expert tensors were read in
   full against the pinned stock and compared against `849378c8` on every pilot block, 1.57 M elements, zero differences).
   ThinkingCap (released 2026-12-09) therefore carries the original MTP head, not a trained one **[R/X]**.
3. Nothing else: no difference in any other known byte.

**Unchanged (full or cryptographic):** `A_log`, `dt_bias` (so the static half-life h0 of every one of 960 GDN heads is
identical), GDN conv and norm, QSA norms and indexers, routers, shared-expert gates, all hyper-connection parameters, the
embedding and readout, the entire Engram/PLE module (all 128 table parts Xet-identical; addressing metadata, key/value
projections, conv, norms identical). **Routed experts:** no difference in 93.4 % of bytes (Xet-proven + inspected) or in
any of the 30,720 units' inspected windows; 3.94 GiB uninspected **[R/U]**.

**Magnitude (separate from scope):** ThinkingCap's learned changes are about half Swift's per element on the common
projections and lie closer to BF16 resolution (§4).

## 2. Evidence classes

| Class | Tensors | BF16 parameters | Content |
|---|---:|---:|---|
| `crypto_identical` | 455 | 47.88 B | 26 SHA-256-identical shards + Xet chunk identity |
| `full_identical` | 597 | 1.85 B | read and compared |
| `full_different` | **341** | 2.27 B | 310 learned + 31 MTP (= stock `849378c8`) |
| `sampled_identical` | 73 | 4.83 B | routed experts 11, vision 62 |
| other classes | 0 | — | — |

## 3. Component table

| Component | Tensors | Verdict |
|---|---:|---|
| QSA `q/k/v/o_proj` | 40 | **changed** (all) |
| GDN `in_proj_qkv`, `in_proj_z`, `out_proj` | 90 | **changed** (all) |
| GDN `in_proj_a`, `in_proj_b` | 60 | **changed** (all) |
| GDN `A_log`, `dt_bias` | 60 | identical (57 full, 3 Xet) |
| GDN `conv1d`, `norm` | 60 | identical |
| Shared experts (gate/up/down) | 120 | **changed** (all) |
| Shared-expert gates; routers | 80 | identical |
| Routed experts | 80 | no difference found (68 Xet-complete, 1 complete by read, 11 sampled; 93.43 % of bytes known) |
| Hyper-connections (read norms, input-mix down/up, block-inject, final mixer) | 323 | identical |
| Embedding, readout | 2 | identical (complete: Xet-proven bytes plus ranged read of the remainder) |
| Engram table, metadata, projections, conv, norms | 137 | identical (table 100 % Xet-proven) |
| MTP block | 31 | differs from pinned stock; **identical to stock `849378c8`** |
| Vision | 333 | no difference found (271 complete, 62 sampled) |

## 4. Magnitude of the 310 learned changes (`results/delta_atlas_tc.json`, medians over tensors)

| Component | n | changed fraction | relative ‖Δ‖F / ‖W0‖F | max \|Δ\| | ±1-ULP share | stable rank of Δ | top-16 energy |
|---|---:|---:|---:|---:|---:|---:|---:|
| GDN `in_proj_qkv` | 30 | 0.191 | 5.15e-4 | 3.1e-4 | 0.65 | 12.7 | 0.216 |
| GDN `in_proj_z` | 30 | 0.190 | 5.40e-4 | 4.9e-4 | 0.65 | 13.6 | 0.205 |
| GDN `out_proj` | 30 | 0.144 | 3.73e-4 | 2.4e-4 | 0.66 | 6.1 | 0.255 |
| GDN `in_proj_a/b` | 60 | 0.279 | 6.53e-4 | 2.4e-4 | 0.62 | 6.0 | 0.744 (of 32) |
| QSA `q_proj` | 10 | 0.210 | 5.95e-4 | 3.1e-4 | 0.65 | 10.3 | 0.249 |
| QSA `k_proj` | 10 | 0.238 | 5.78e-4 | 2.4e-4 | 0.64 | 15.8 | 0.309 |
| QSA `v_proj` | 10 | 0.217 | 4.70e-4 | 2.4e-4 | 0.63 | 5.4 | 0.368 |
| QSA `o_proj` | 10 | 0.121 | 3.03e-4 | 1.2e-4 | 0.66 | 5.3 | 0.270 |
| Shared experts | 120 | 0.239 | 7.02e-4 | 7.6e-4 | 0.64 | 7.5 | 0.303 |

Shared experts carry 28 % of ThinkingCap's measured learned update energy with 8.9 % of the parameters in its changed tensors (13.2 % of its changed elements); their
parameter-weighted relative displacement (1.1e-3) is the largest of any ThinkingCap component. Deltas are orthogonal to
the stock weights (median cos(Δ, W0) ≈ −5e-4; W0-parallel energy < 1e-4). Energy is spread almost uniformly over the 40
layers (effective layer count 39.6). Total learned energy Σ‖Δ‖² = 0.33, versus 1.31 for Swift.

## 5. Relationship to Swift

The 130 QSA/GDN projections are changed in both releases; the 60 GDN a/b and 120 shared-expert changes are ThinkingCap-only;
no tensor is changed in Swift alone. Shared modification of the same tensor population is a shared-reference fact, not
evidence of a shared recipe; update-direction alignment is in `results/alignment.json` and REPORT §F.

## 6. What this does not establish

Static parameter identity only. Unchanged static h0 does not imply unchanged realised decay: ThinkingCap modified the
`a`/`b` gate-input projections, so realised per-token decay and write strength can change while `A_log`/`dt_bias` are
fixed. Unchanged routers/experts/Engram do not imply unchanged recruitment or utilisation. No behavioural claim is made.
