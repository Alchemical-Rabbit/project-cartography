# Cartography III: frozen feasibility protocol

Frozen on 2026-12-11. Only the cost qualification and the contract-reading steps described in §1 had run when this was written. No Qwen4 latent had been computed. Every result file records this file's SHA-256 (`protocol_sha256`). Any later deviation is listed in §10, with its reason, and is never applied silently.

## 1. Instrument and what was known when this was frozen

- **Theta source.** Theta-200M (`weightspacelabs/theta-200M` @ `1ca50ef0`, model sha256 `b0cf54a4…`). Its LAPE store (`lape.safetensors` `cec11468…`, `lape_index.json` `b654ac41…`) is byte-identical in all three checkpoints. The code is upstream `weightspacelabs/theta` @ `c9470aa`. Its torch-only core was read in full and vendored unmodified (`vendor/VENDORED.md`). It is run offline from `scripts/theta_runtime.py`.
- **Contract read from source.** Verified empirically in Stage A.
  - Tokens are 256 consecutive values of one row, laid out row by row.
  - The latent is 128-d per token (posterior mean).
  - Windows are 2048 tokens. They are cut in state-dict order and can span tensors. Windows are encoded independently.
  - There is no attention mask, and no weight normalization is applied.
  - The position code is the (row, column-chunk) of a token within its tensor.
  - Tensor identity enters only through a 512-d LAPE vector, an embedding of `name: <key>, shape: <shape>`.
- **Cost measured before freezing.** CPU, 16 threads: encode 0.50 s per window, decode 0.58 s per window, peak RSS 2.0 GiB. Repeated encodes are bit-identical.
- **Metadata limitation.** No Qwen4 string is in the LAPE store. Embedding new strings requires Qwen3-Embedding-8B, either locally (another language model, not authorized) or through an external inference API (not authorized). Metadata is therefore always an existing store vector, chosen by the fixed rules in §3, or the all-zero vector. This also makes metadata an explicit, controllable factor.

## 2. Adapter rules (GGUF to Theta)

- **Orientation.** ggml `ne=[n_in, n_out]` maps to a (n_out, n_in) array. Theta's rows are output channels, the same as the PyTorch `Linear` convention. No transposes are applied.
- **Routed expert e of layer L.**
  - `gate = ffn_gate_exps[e]` (512×2048), `up = ffn_up_exps[e]` (512×2048), `down = ffn_down_exps[e]` (2048×512).
  - Native compute is `down · (silu(gate·x) ⊙ up·x)`.
  - The adapter is verified against `carto_common.tensor_f32` and against HF `experts.gate_up_proj[e][:512 | 512:]` and `down_proj[e]`.
- **Shared expert.** The `*_shexp` tensors, same shapes.
- **GDN value head j (GGUF order)** uses key head `j mod 16`, per the native kernel `iq1 = iv1 % neq1` and the empirically verified HF interleave `hf = 2·(j mod 16) + j//16`. Rows of `attn_qkv_gate` (12288×2048):
  - q: `[128k, 128k+128)`
  - k: `2048 + [128k, …)`
  - v: `4096 + [128j, …)`
  - z: `8192 + [128j, …)`
  - beta: row j of `ssm_beta_alpha`; alpha: row 32+j.
  - Excluded from every Theta and conventional head feature: `ssm_a[j]`, `ssm_dt.bias[j]`, `ssm_conv1d` and `ssm_out` (the last two are not used in v1; see §10 if added).
- **HC block-0 attention inject.** The last 4 rows of `blk.0.hc_attn_down_inject` (4×8192). They equal HF `block_inject_weight`, verified.
- **Precisions.**
  - `bf16`: BF16 GGUF.
  - `q4`: stock UD-Q4_K_M, dequantized with the pinned `gguf-py`.
  - `rq_<T>`: pinned-ggml `ggml_quantize_chunk` of BF16, imatrix=NULL, then dequantized. These are the "plain requantizations" whose provenance the external-checkpoint study established.
- No dense F32 copy of Qwen4 is ever made. Slices are read from memory-mapped GGUF bytes.

## 3. Encoding geometry and metadata (frozen)

- **Experts.** State dict `[gate, up, down]`. Each tensor is 4096 tokens, i.e. exactly 2 windows. A token's context is therefore only rows of its own tensor (256 rows of gate/up, or 1024 rows of down).
- **GDN.**
  - Per key head k: `[q_k, k_k]`, each 128×2048 = 1024 tokens, so one window.
  - Per value head j: `[v_j, z_j]`, one window.
  - Per layer: `[beta rows (32×2048), alpha rows (32×2048)]`, one window shared by the layer's heads (512 tokens).
  - All heads share identical row positions (0–127).
- **HC inject.** One (4×8192) tensor = 128 tokens, one window.
- **Engram rows.** Each 128-value row is its own (1×128) tensor in its own window (isolated geometry). The batched-context variant is a control.
- **Metadata (LAPE) rules.**
  - Experts, primary `generic`: `model.layers.1.mlp.shared_experts.{gate,up,down}_proj.weight` with the exact shapes (512, 2048) / (2048, 512). The same three vectors are used for every routed and shared expert in every layer. Metadata thus carries the role but not the layer or the expert.
  - GDN head slices: `model.layers.<N0>.self_attn.v_proj.weight, shape: (128, 2048)` for q, k, v and z (role-neutral, exact shape), where N0 is the smallest available N.
  - GDN beta/alpha: `backbone.layers.0.linear_attn.in_proj_{b,a}.weight, shape: (16, 2048)` (role-matched; row count mismatched).
  - HC inject: the only exact-shape string, `base_model.model.model.layers.<N0>.mlp.down_proj.lora_A.weight, shape: (4, 8192)`, with the zero vector as sensitivity.
  - Engram: the zero vector, and `model.embed_tokens.weight` with the nearest store shape as sensitivity.
- **B2 metadata conditions (experts).**
  - `generic`
  - `layer_indexed`: N = L
  - `layer_permuted`: N = π(L), a fixed derangement of the roster layers
  - `role_swapped`: gate and up strings exchanged
  - `foreign_same_shape`: the first exact-shape store string from an unrelated domain, per role
  - `zero`

## 4. Rosters (frozen before any latent is computed)

- **Expert layers** `L_E = [1, 7, 13, 19, 24, 28, 34, 39]`.
  - Early, middle and late layers.
  - The Cartography residual depths 7, 19 and 39 and the reconstructed block 24.
  - The native routing layers 28 and 34.
- **Expert indices.** Sixteen, `sorted(np.random.default_rng(20261211).choice(256, 16, replace=False))`, the same in every layer. The same index in different layers is a negative control: expert indices carry no cross-layer meaning.
- **Shared experts.** The shared expert of each `L_E` layer, as a distinct population.
- **Pilot subsets.**
  - B1/B3/B6: layers 19 and 34, experts = the first 4 roster indices.
  - B2: layers {7, 19, 28, 39} × the first 3 roster indices.
  - B4 (Qwen-derived): layers 19 and 34 × the first 2 roster indices.
  - B5: layers 28 and 34 × all 16 roster indices.
- **Recruitment extension** (conditional, §8): all 256 experts of layers 28 and 34 in `bf16` × `generic`.
- **GDN** (conditional, §8): all 30 recurrent layers × 32 value heads (960), with q/k encoded once per key head (480).
- **HC perturbations.** See §6, P4.
- **Engram** (conditional): 7 populations × 64 rows, defined in `stage_f_engram.py` from the existing Cartography II census stores:
  - frequent bigram rows
  - rare trigram rows
  - PLE25-retained rows
  - PLE25-omitted rows
  - alias/copy binding-statement rows
  - matched random used rows
  - lexical-variant rows of the same operation

## 5. Features (identical downstream treatment)

- **Theta.** The tensor embedding is the mean of valid token latents (upstream rule). The expert embedding (`joint`, prespecified) is the concatenation of the gate, up and down tensor embeddings (384-d). A GDN head embedding concatenates its role embeddings: strict `[q,k,v,z]` = 512-d; primary adds `[beta_j, alpha_j]` token means.
- **Random projection.** The same pooling applied to `R·token`, with `R ∈ ℝ^{128×256}` a fixed Gaussian (seed 7). This gives matched dimensionality and pooling.
- **Raw token mean.** The 256-d mean of raw tokens (the upstream blog's baseline).
- **Conventional.** About 40 statistics per tensor:
  - moments and quantiles
  - outlier fractions
  - Frobenius and spectral norms
  - stable rank, participation ratio, effective rank
  - the top-8 normalized singular values
  - row- and column-norm distribution summaries
  - near-zero fraction

  Scale features are log-transformed. All are computed in float64 from the identical arrays given to Theta.
- **Metadata-only.** The LAPE vectors themselves, plus the layer index where a model is explicitly allowed to see it (named "metadata").
- **Pairwise.** Theta cosine, conventional-feature cosine, flattened weight cosine, router-row cosine (experts), and an alignment-aware similarity: the mean principal-angle cosine between the top-32 right singular subspaces of gate.

## 6. Primary comparisons (the only confirmatory tests)

Shared method:
- Ridge regression on standardized features, each block reduced to ≤ 16 PCA components.
- Standardization, PCA and alpha (inner grouped CV over {0.1, 1, 10, 100, 1000}) are fitted on training folds only.
- Grouped outer CV as stated per test.
- The increment test compares conventional+Theta against conventional. Its null distribution comes from 500 refits in which the Theta block's rows are permuted across units within training and test sets.
- Uncertainty is a bootstrap over the stated independent units.
- Metric: held-out R² and Spearman.

Tests:
- **P1, expert depth beyond metadata.** Predict the layer rank of the 128 roster routed experts (`bf16`, `generic`) from the expert embedding. Outer CV leaves out 2 expert indices per fold (8 folds), so an expert index is never in both train and test. Blocks: conventional, Theta, conv+Theta, random projection, metadata-only (constant under `generic`).
- **P2, recruitment correspondence** (only if routing data suffice, §7; layers 28 and 34, all 256 experts).
  - (a) Expert-level: predict the log selection rate from features, with held-out experts (10-fold) and held-out layer (train 28 → test 34 and the reverse).
  - (b) Pair-level: predict co-recruitment association from pairwise similarities, with both experts of a test pair held out. Pair scores are aggregated per held-out expert, so the expert stays the unit.
  - Baselines: router-row features and cosine, conventional, selection frequency alone.
- **P3, GDN dynamical regime without timescale parameters.** Predict `log10 h0` for the 960 value heads.
  - Feature sets: primary (`[q,k,v,z,beta,alpha]`) and strict (`[q,k,v,z]`).
  - Held-layer outer CV: 5 folds of 6 layers, assigned by `layer mod 5`.
  - Blocks: layer depth only, conventional, Theta, conv+Theta, random projection.
  - Secondary targets, same method: the realised/static ratio at blocks 8/20/24/32 (descriptive only, 4 layers) and the 7 dead-alpha heads (descriptive rank only, no test).
- **P4, HC routing sensitivity.** Units are independent static perturbations of the block-0 inject rows, each in a bounded in-memory copy. Four families:
  - quantization (plain requant Q8_0, Q6_K, Q5_K, Q5_0, Q4_K, Q4_0, IQ4_NL, Q3_K, Q2_K)
  - isotropic Gaussian, matched in ‖Δ‖ to each quantization level, 3 seeds
  - low-rank (rank 1 and rank 4), matched ‖Δ‖, 2 seeds
  - orientation: Δ confined to the top-64 principal subspace of the actual read input `RMSNorm(e)·γ` versus its orthogonal complement, matched ‖Δ‖, 2 seeds

  The target is the exact frequency-weighted mean |Δw| over the Cartography II census tokens (`w = 2σ(inject)`). Predictors are log relative error, angular error, conventional-feature displacement, Theta latent displacement (token-level Frobenius, and pooled), and Theta plus relative error. Evaluation is leave-one-family-out (Spearman and R² of log target). The checkpoint configurations (stock Q8_0, DavidAU Q4_K/Q8_0 requant-exact, DASLab GSQ) are reported descriptively only.

Everything else (clustering, UMAP/t-SNE, redundancy, outliers, gate/up/down relations, cross-layer similarity, Engram geometry) is exploratory and labelled as such.

## 7. Recruitment data rule

Profiles are built only from released Phase III/IV native captures (`expert_ids-{28,34}`, `expert_weights-{28,34}`, `weighted_experts-{28,34}`).
- Frames are de-duplicated by residual hash.
- The independent unit is the source group (Cartography's `group`).
- Expert-level labels aggregate frames.
- All uncertainty resamples groups.

If fewer than 50 independent groups exist, or the median expert is selected in fewer than 5 groups, P2 is reported descriptively and a versioned acquisition specification is written instead. No new routing observation is generated.

## 8. Thresholds, stopping and escalation (decided now)

Distances are Euclidean on pooled tensor embeddings unless stated. `D_between` is the median distance between different roster experts of the same layer, role and precision.

| Check | Pass | Narrow (continue in restricted form) | Stop |
|---|---|---|---|
| B1 reproducibility | Repeat, new-process, thread-count and batch-size encodes: max abs latent difference ≤ 1e-3 × token-latent std, and reconstruction finite | — | Otherwise |
| B2 metadata share | η²(metadata) < η²(weights) on pooled embeddings, and displacement(generic→layer_indexed) / D_between < 1 | η²(metadata) ≥ η²(weights) but generic is stable: use only `generic`, and treat any layer prediction under named metadata as leakage | Latents ignore the weights (η²(weights) < 0.05) |
| B3 window | Neighbour-context displacement of matched tokens < 0.5 × D_between (token-matched) | ≥ 0.5: restrict to the frozen geometry of §3 (already the default) | The frozen geometry cannot represent a needed unit |
| B4 symmetry | Pooled displacement under an exact function-preserving permutation < 0.5 × D_between | 0.5–1: use only permutation-invariant summaries for interpretation | ≥ 1 for the Qwen-derived permutations |
| B5 quantization | Reported (ratio of precision displacement to D_between) | — | — |
| Cost | Pilot ≤ 30 wall-minutes | Extension ≤ 2 h, executed only if B1–B4 have no Stop | Any projected step > remaining budget |
| Baseline | — | — | P1 shows no increment (p > 0.05) and Theta alone < conventional: no larger checkpoint, and no extension beyond the already-justified P2/P3 runs |

**Escalation to Theta-1B (3.77 GB).** Escalate only if B1–B4 pass at 200M and either:
- a primary comparison shows a positive increment at p < 0.05, or
- symmetry or metadata instability is the main failure, since a larger model could change it.

The common roster for the comparison is the B2 subset, the B4 Qwen-derived permutations, 32 P1 experts (layers 28 and 34) and the P4 perturbation set. Theta-3B (13.1 GB) is considered only if 1B improves held-out P1/P4 performance or stability by a margin that cannot be explained by its seed and fold uncertainty.

## 9. Exclusions honoured

- No GPU.
- No Qwen4 or other language-model execution, including Qwen3-Embedding-8B.
- No checkpoint modification.
- No intervention, steering or latent optimization.
- No HC or Engram modification outside bounded in-memory arrays used only for Theta encoding and the exact static routing arithmetic.
- No sealed population and no Phase IX-O outcome is read.
- Nothing is written outside `weightspace_atlas/`.

## 10. Deviations log

Every result records the sha256 of this file as frozen: `f5355d99…a5bc94`, with this section empty. Entries were appended after all runs.

1. **Thread accounting (resource deviation, no effect on results).** The adapter verification, Stage A, B1 and B2 ran before a global BLAS cap existed. numpy's OpenBLAS defaulted to all 64 threads during conventional-feature SVDs, so B2 averaged about 25 busy cores (10,834 CPU-s over 437 s wall). From B3 on, `wsa_common` caps BLAS and OpenMP pools at `WSA_THREADS` = 16, and grouped-CV fits run single-threaded. Permutation nulls run in a 16-worker pool with one thread per worker. B1 shows latents are bit-identical across thread counts.
2. **Encode batch size.** The default changed from 8 to 1 after the Stage A cost grid (0.41 vs 0.56 s per window on CPU). B1 verifies latents are bit-identical across batch sizes.
3. **Recruitment sources found after freezing.** Phase V native captures (released, completed) and MRI temporal tier-1 captures were discovered after freezing. The MRI captures are 8 captures of 6 independent prompts (Phase IV C1 and Phase VII D2), with `expert_ids` for all 40 layers. The §7 rule was evaluated as frozen on Phase III/IV and failed: 95 groups, median expert selected in 3 groups. Adding Phase V would make the median exactly 5. That is reported only as a sensitivity result and was not used to unlock P2. The MRI captures are summarized descriptively. P2 is descriptive, the recruitment extension (all 256 experts at layers 28/34) was not run, and an acquisition specification was written (`proposals.json`).
4. **Clarification of the §8 escalation rule.** "B1–B4 pass" is read as "no Stop in B1–B4", because the rule's second bullet explicitly contemplates symmetry or metadata failure. This reading did not matter: the Baseline row's stop condition triggered first. P1 showed no increment (p = 0.39) and Theta alone was below conventional (R² 0.51 vs 0.75), so no larger checkpoint was downloaded.
5. **Consequence of the Baseline stop for conditional runs.** "No extension beyond the already-justified P2/P3 runs" was applied as follows:
   - The P3 GDN encodes ran.
   - P4 ran; it is a primary test and not a conditional §4 run.
   - The 7 × 64-row Engram atlas (conditional) was **not** run. Stage F was instead reduced to a contract-only qualification of the (1 × 128) tensor class: 16 frequent-bigram and 16 rare-trigram rows, covering reconstruction, metadata, context and IQ4_NL sensitivity, plus distance agreement with the raw rows and static projected values. This is Stage-A-type qualification of a new tensor class, not an atlas. The full mode remains in `stage_f_engram.py --full`, unexecuted.
6. **Stage F operationalisation** (defined in the script, as §4 allows).
   - Lexical variants are rows at the same `list_state` alias/copy binding statements in javascript raw renderings that are not used by the python renderings.
   - Population contrasts are restricted to heads shared by both populations.
   - Added controls: row norm, bucket position, head-mean–centred rows, IQ4_NL rows, and the static projected value (`ple_value` head block × row).
   - Only the contract-only subset was executed (item 5).
7. **Additional matched controls.** Random-projection-over-conventional increments (P1, P3) and a depth+conventional base (P3, secondary) were added and labelled secondary. The primary tests are unchanged.
8. **Pilot duration.** Stage A plus B1–B6 took 25.6 wall-minutes, within the 30-minute pilot.
9. **Stage D cross-check tolerance (code fix; no effect on results).** The first Stage D run finished all 30 layer encodes. It then failed on its assert that live h0 equals the Cartography II record, because the record stores h0 rounded to 4 decimals (largest relative difference 0.004). The assert now uses `atol = 5.01e-5`. The rerun reused the cached latents. The crashed run's wall time (about 14 min) is reconstructed in `results/resources.jsonl` from cache-file timestamps.
10. **Stage F pairwise-distance indexing (code fix).** The contract-only run failed on its first execution: the distance helper reused the 32-row upper-triangle indices on 8-row subsets. The helper now indexes each input by its own size. The rerun completed, and no partial result was written.
11. **CPU accounting of permutation pools.** Up to and including Stage E, `cpu_user_seconds` counted only the parent process. The forkserver permutation workers were not counted. From the Addendum A1 runs on, each `increment_test` sums the workers' `process_time` (`pool_worker_cpu_seconds`), and `resources()` reports `cpu_pool_workers_seconds`. The worker CPU of earlier permutation tests is bounded by 16 single-threaded workers × their wall time; it is listed as not measured.
12. **Theta-1B replication of P3 (user-authorized, post hoc).** After seeing the 200M P3 result, the user explicitly authorized a Theta-1B check on the GDN heads.
    - It is specified in `PROTOCOL_ADDENDUM_1B_GDN.md` (sha256 `6bd8b16e…`), frozen before any 1B latent was computed.
    - It overrides the §8 Baseline stop for this one question only. The §8 escalation rule's own trigger, "a primary comparison shows a positive increment at p < 0.05", was in fact met by P3. At the time the conflict between the two §8 rows was resolved conservatively, as a stop.
    - The frozen 1B comparison roster (B2 subset, B4 permutations, P1 experts, P4 set) is replaced by the 960 GDN heads, plus GDN-specific symmetry and metadata checks at both sizes.
    - P1, P2 and P4 were not re-run at 1B, and Theta-3B was not fetched.
13. **P4 intervals computed post hoc.** `stage_e_hc.py` reported the leave-one-family-out point estimates without the bootstrap §6 requires. `stage_e_uncertainty.py` recomputes the identical held-out predictions from the saved units, asserting equality with the stored R², and bootstraps paired predictor differences. The primary resampling is the 9 quantization levels (clusters), because all families share the matched norm within a level; a unit bootstrap is secondary. No encode was repeated.
14. **GPU benchmark of the Theta-1B encoder (user-authorized).** The user reported the RTX 4090 idle, with no other agent needing it, and explicitly asked for the Addendum A1 Theta-1B encodes to be run on it as well, with the speedup over CPU reported. This departs from the directive's CPU-only rule for that one purpose.
    - **What ran on the GPU.** Only Theta's encoder. No Qwen4 or other language model ran.
    - **Environment.** A separate git-ignored `.venv-gpu` with the same torch version (2.15.0, CUDA 13.2 build).
    - **Settings.** Strict fp32 (matmul precision "highest", TF32 off), deterministic algorithms, batch 1.
    - **Latents.** GPU latents are cached separately (`external/cache/1B-cuda/`). Repeat GPU encodes are bit-identical. GPU vs CPU token latents differ by up to 0.0064 × the token standard deviation (median 3e-6 ×). That exceeds the B1 tolerance of 1e-3 ×, so **every reported result uses the CPU latents**; the GPU latents serve only for timing and an agreement check (`results/gpu_benchmark*.json`).
    - **Opt-in switch.** The default remains CPU. `WSA_DEVICE=cuda` must be set explicitly.
    - **Isolation workaround.** Cartography II's `xc_common` blanks `CUDA_VISIBLE_DEVICES` at import, so `theta_runtime` initializes CUDA before that import. `xc_common` was not modified.
15. **Addendum A2, the GDN timescale follow-up (user-requested, post hoc).** It is specified in `PROTOCOL_ADDENDUM_A2_GDN_FOLLOWUP.md` (sha256 `411d2138…`), frozen before its analyses.
    - **F1.** Role ablation on the existing BF16 latents.
    - **F2.** Stability under the stock released quantization (GDN tensors Q8_0, byte-identical to a plain Q8_0 requant of BF16) and a plain Q4_K requant. It needed about 2,940 new 200M encodes on CPU.
    - **Unavailable.** Stage G on other checkpoints, because no GDN tensors are local and downloads are excluded.
16. **Post-hoc diagnostic of the F2 decision.** The frozen A2 rule judged the stock-q4 result *not stable*: BF16→Q8_0 transfer of conv + Theta collapsed to R² −3.55. A diagnostic that was not pre-registered (`gdn_followup.py diagnose`) traced the cause to the conventional `near_zero_frac` feature. Q8_0 is symmetric and rounds small weights to exact zeros, so the near-zero fraction rises about 10×, a shift of 45–83 BF16 SDs.
    - Without that feature, and for Theta alone, the transfer loses nothing (Δ ≤ +0.002).
    - The frozen decision is reported unchanged, with the diagnostic beside it.
    - `gdn_followup.py encode` wrote no resource record in that run. The record was reconstructed from cache timestamps, and the script now writes `gdn_followup_encode.json`.
