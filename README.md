# project-cartography

This is a bounded, CPU-only architectural investigation of stock Qwen4-35B-A3B (qwen4exp): what is physically in the checkpoint, what the native runtime actually executes, and how the Engram, the four hyper-connection streams and the Gated DeltaNet timescales behave in existing native observations. It runs independently of project-vivisection (Astra) and project-mri (Neon). It reads their artifacts and modifies neither.

- **Findings:** [REPORT.md](REPORT.md)
- **Prioritized next experiments:** [HYPOTHESES.md](HYPOTHESES.md)
- **Cartography II, the Engram address census** (distribution, redundancy, PLE25 coverage, retention simulation, LoGebo addendum): [engram_census/REPORT.md](engram_census/REPORT.md), handoff [engram_census/HANDOFF.md](engram_census/HANDOFF.md)
- **Cartography V, comparative post-training anatomy** (Swift and ThinkingCap vs stock: exact modification scope, delta atlas, update alignment, low-rank feasibility, GDN timescale co-adaptation, quantisation controls; CPU only, ranged reads): [posttraining_anatomy/REPORT.md](posttraining_anatomy/REPORT.md), handoff [posttraining_anatomy/HANDOFF.md](posttraining_anatomy/HANDOFF.md); Addendum A1 (Swift Engram table equality, PASS): [posttraining_anatomy/addenda/A1_swift_ple/REPORT.md](posttraining_anatomy/addenda/A1_swift_ple/REPORT.md)
- **External-checkpoint addendum** (DavidAU Turbo Brilliance and ISTA-DASLab GSQ-RCO GGUFs vs our stock: template, tapes, payloads, Engram shards, allocation; exploratory, CPU only): [external_checkpoint/REPORT.md](external_checkpoint/REPORT.md), findings [external_checkpoint/results/findings.json](external_checkpoint/results/findings.json)
- **Machine-readable inventory:** [`inventory/tensor_inventory.json`](inventory/tensor_inventory.json) (all 912 tensors: component, layer, Q4/BF16 type, shape, offset), [`inventory/components.json`](inventory/components.json) (present / loaded / executed, with source citations), [`inventory/gguf_metadata.json`](inventory/gguf_metadata.json), [`inventory/hf_checkpoint_summary.json`](inventory/hf_checkpoint_summary.json)

## Restrictions honoured
- No model loaded for inference. No GPU: every binary runs with `CUDA_VISIBLE_DEVICES=''`. The only native binary used is `llama-tokenize`, with a vocab-only load.
- Read-only access to project-vivisection, project-mri, the audit, the snapshot store and the checkpoints. The Q4 shard sha256s were re-verified against `project-vivisection/runs/checkpoint.json`.
- No causal surgery. No population-level recurrent-state probe on the eight sentinel paths: sentinel records are compared per head, descriptively. No per-stream cardinality regression (already covered in audit PHASE7O_REVIEW §5.3).

## Inputs (resolved in `scripts/carto_common.py`)
| input | path |
|---|---|
| stock Q4 GGUF (2 shards) | `/data/repos/qwen4-research/models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-0000{1,2}-of-00002.gguf` |
| BF16 GGUF | `/data/repos/qwen4-research/models/float/Qwen4-35B-A3B-BF16.gguf` |
| HF stock reference | `/data/qwen4-reference/stock` |
| pinned llama.cpp (+ gguf-py) | `/data/qwen4-shootout-fable/.build/llama.cpp` @ `f7c9e791ea1695e3c3ae5912e387d707d37284d3` |
| native state snapshots | `/data/repos/qwen4-research/project-vivisection-snapshots/{phase4,phase5,phase6}` |
| Phase VII-O frames | `project-vivisection/phase7o/native/{discovery,validation}/rows.jsonl` → blobs in `project-vivisection-snapshots/phase7o/sha256/` (per `phase7o/mri/manifest.json`) |
| Phase III/IV captures | `project-vivisection/phase{3,4}/**/*.npz` |

## Reproduce
```sh
./run_all.sh          # uv sync, then every script in order; logs in results/*.log
```
The full run takes a few minutes on CPU and uses fixed seeds. Each `results/*.json` carries a `provenance` block: script sha256, `carto_common.py` sha256, UTC time, llama.cpp commit, numpy/python versions, `gpu_used: false`, `model_inference_used: false`.

## Scripts
| script | priority | output |
|---|---|---|
| `carto_common.py` | — | paths; GGUF/HF readers; row-wise dequantization; provenance |
| `inventory.py` | P1 | `inventory/*.json` |
| `native_state.py` | P1/P5 | library: exact parser for `llama_state_get_data` blobs (attention KV + cell ext, GDN conv + state, Engram conv history, QSA indexer), plus a seek-based light reader |
| `state_anatomy.py` | P1/P5 | `results/state_anatomy.json` |
| `engram.py` | P2 | library: exact port of the native n-gram hash, tokenizer wrapper, static Engram projections |
| `engram_verify_native.py` | P2 | `results/engram_native_verification.json`: addressing vs native conv history, with controls |
| `engram_gates_population.py` | P2 | `results/engram_gates_population.json`: native context gates recovered at 6,445 positions |
| `engram_static.py` | P2 | `results/engram_static.json`: probes, collisions, row norms, IQ4_NL error, geometry |
| `streams_structure.py` | P3 | `results/streams_structure.json`: magnitude, variance, redundancy, rank, boundaries |
| `hc_pathways.py` | P3 | `results/hc_pathways.json`: static HC weights; read/write reconstruction; final-readout verification and per-stream decomposition |
| `recurrent_timescales.py` | P4 | `results/recurrent_timescales.json`: static A/dt, realised gates, sentinel comparison, state norms |
| `make_figures.py` | — | `figures/*.png` (drawn only from `results/*.json`) |

## Conventions
- GGUF `ne = [n_in, n_out]` maps to the numpy shape `(n_out, n_in)`. Per-stream vectors are stream-major: stream s occupies `[s·2048, (s+1)·2048)`.
- Layers are 0-based as in llama.cpp. The Engram sits at block 1 (HF `ple_layer_ids=[2]` is 1-based).
- `l_last-L` is the four-stream residual after block L's FFN write, i.e. the exact input of block L+1.
- "Reconstruction" means a CPU F64 recomputation of a deterministic native sub-computation from exact captured inputs using the stock Q4 weights. It is not bitwise native, and REPORT.md states where and how each one was validated.
