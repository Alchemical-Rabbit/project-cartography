# Reproducing Project Cartography

[Study overview](README.md) · [Full study runs](#full-study-runs) · [Study I script index](#scripts)

## Check the published evidence

From the root of any checkout, run `python3 scripts/verify_release.py` with Python 3.12+. It uses only the standard library and never writes to the checkout.

| Study | What the check does | Evidence |
|---|---|---|
| I | Checks 912 unique tensor names and pairwise Q4 / BF16 parameter counts | [Inventory](inventory/tensor_inventory.json) |
| II | Recalculates the fraction of Engram rows touched by the assay corpus | [Address counts](engram_census/results/access_distributions.json) |
| III | Recalculates conventional-only and Theta-only R² across 960 heads using predictions from held-out layers | [Predictions](weightspace_atlas/results/gdn_heads.json) · [Scores](weightspace_atlas/results/stage_d_gdn.json) |
| IV | Centers target and prediction separately in each layer, then computes a pooled rank correlation over 1,152 heads | [Predictions](temporal_coadaptation/results/stage_f_heads.json) · [Scores](temporal_coadaptation/results/stage_f_transfer.json) |
| V | Checks the recorded disposition, byte accounting and paired digests for the 128 Swift Engram parts | [Certificate](posttraining_anatomy/addenda/A1_swift_ple/SWIFT_PLE_EQUALITY_CERTIFICATE.json) |

The final check compares the byte counts and SHA-256 digests of 66 MRI payloads with their manifests for [II](engram_census/export/engram_census_v1/manifest.json), [III](weightspace_atlas/export/weightspace_atlas_v1/manifest.json), [IV](temporal_coadaptation/export/temporal_coadaptation_v1/manifest.json), [V](posttraining_anatomy/export/posttraining_anatomy_v1/manifest.json) and [V A1](posttraining_anatomy/addenda/A1_swift_ple/export/mri_swift_ple_a1_v1/manifest.json). These are consistency checks on the release. They do not verify upstream data or run the MRI application.

## Redraw the figures

Use a disposable checkout if you want the original PNGs to remain unchanged. These two scripts read only the published JSON and overwrite four figures in `figures/` and five in `engram_census/figures/`. Installing dependencies with [uv](https://github.com/astral-sh/uv) can require network access. Rendering needs no model, native runtime or private inputs.

```sh
uv sync --locked --python 3.13
uv run --locked --offline python -I scripts/make_figures.py
uv run --locked --offline python -I engram_census/scripts/make_census_figures.py
```

Fonts, platform and renderer versions can affect PNG bytes. The underlying numbers are in [Study I results](results/) and [Study II results](engram_census/results/).

## Full study runs

The launchers below are for researchers with the listed inputs. Each writes results into its own study directory and may replace existing evidence. Use a separate clone, check paths first and plan disk space before starting networked stages. The root launcher runs Study I only.

| Study and command from repository root | External inputs | Private dependencies or other limits |
|---|---|---|
| [I](REPORT.md) · `./run_all.sh` | Q4 and BF16 GGUFs, stock reference, pinned llama.cpp | Vivisection checkpoint record, Phase III/IV captures, IV–VI snapshots, VII-O frames and blobs |
| [II](engram_census/) · `./engram_census/run_all.sh` | Study I runtime and weights, [assay development data](https://github.com/Alchemical-Rabbit/computational-assays/tree/67bc34da2d2cbb76bb12580458aa386e786a8328), CPython and npm sources, WikiText and ranged third-party reads | Archived Vivisection token tapes and native fixtures. The [historical corpus builder](engram_census/scripts/build_historical_corpus.py) excludes sealed populations. |
| [GGUF comparison](external_checkpoint/) · `./external_checkpoint/run_all.sh` | Stock weights and encoder, two external releases, Linux `prlimit`, native tokenizer, `test-chat-template`, ggml shared library and a Jinja2 interpreter | Uses local study artifacts. Inspect and trust the local reference encoder before use. |
| [III](weightspace_atlas/) · `./weightspace_atlas/run_all.sh` | GGUFs, reference weights, Theta source and checkpoints, CPU PyTorch | Recruitment uses Vivisection and MRI temporal captures. Some stages reuse prior studies. The optional GPU timing comparison is separate. |
| [IV](temporal_coadaptation/) · `./temporal_coadaptation/run_all.sh` | III environment and regenerated caches, local Qwen4 inputs, pinned runtime sources and Qwen3-Next range reads | The saved head predictions support the offline transfer check without the caches. |
| [V](posttraining_anatomy/) · `./posttraining_anatomy/run_all.sh` | III environment, stock BF16 safetensors and GGUFs, IV analysis code, Swift and ThinkingCap range reads | Stage A reads Temperance’s `CHECKPOINT_LINEAGE.json`. The derivative payload budget is 12 GiB. |
| [V A1](posttraining_anatomy/addenda/A1_swift_ple/) · `./posttraining_anatomy/addenda/A1_swift_ple/run_a1.sh` | V cache and ledger, stock safetensors, additional Swift ranges, GNU coreutils and `ionice` | The certificate reads the Temperance conversion contract from its local `engineering-qualification` branch. Separate 3 GiB allowance. |

### Configure input locations

The checkout can have any name. Output locations follow the scripts. Set overrides to absolute paths because launchers change working directory. Run `python3 scripts/carto_paths.py` to list resolved directories and identify missing ones. This lists locations only and does not validate their contents.

```sh
# Example layout. Replace these with your own paths.
export CARTO_ROOT="$HOME/research"
export CARTO_LLAMA_CPP="$HOME/src/llama.cpp"
export CARTO_HF_STOCK="$HOME/models/qwen4-stock"
export CARTO_MODELS="$HOME/models"
python3 scripts/carto_paths.py
```

| Variable | Default | Contents |
|---|---|---|
| `CARTO_ROOT` | Parent of this clone | Base for sibling repositories and artifacts |
| `CARTO_MODELS` | `$CARTO_ROOT/models` | `UD-Q4_K_M/` and `float/` with the exact [GGUF filenames](scripts/carto_common.py) |
| `CARTO_HF_STOCK` | `$CARTO_MODELS/stock` | Reference config, tokenizer, compatibility template, local encoder and, for V, 33 safetensors shards |
| `CARTO_LLAMA_CPP` | `$CARTO_ROOT/llama.cpp` | Revision `f7c9e791ea1695e3c3ae5912e387d707d37284d3` with `gguf-py` and native tools under `build/bin/` |
| `CARTO_VIVISECTION`, `CARTO_SNAPSHOTS` | `project-vivisection`, `project-vivisection-snapshots` under the root | Native observations and state files |
| `CARTO_MRI`, `CARTO_AUDIT` | `project-mri`, `audit` under the root | Temporal captures and source provenance |
| `CARTO_ASSAYS`, `CARTO_TEMPERANCE` | `computational-assays`, `project-temperance` under the root | Assays development corpus and checkpoint lineage |
| `NPM_LIB` | `$CARTO_ROOT/npm/lib` | npm CLI JavaScript library. Match the [recorded file hashes](engram_census/manifest/corpus_manifest.v1.json) for an exact reference corpus. |
| `XC_SANDBOX_PYTHON` | Running interpreter | For the GGUF comparison, specify an isolated Python with Jinja2 installed. The root plotting environment does not include Jinja2. |

Use Linux for complete reruns. The measurements used CPython 3.13.12. For III–V also run `uv sync --project weightspace_atlas --locked --python 3.13`. Populate `weightspace_atlas/external/theta-src` and `weightspace_atlas/external/hf/theta-{200M,1B}` according to the [source](weightspace_atlas/manifest/theta_source.v1.json) and [checkpoint](weightspace_atlas/manifest/theta_checkpoints.v1.json) manifests, including the 200M preprocessing metadata. The [vendored core](weightspace_atlas/vendor/VENDORED.md) retains its [MIT license](weightspace_atlas/vendor/theta_core/LICENSE).

## Historical records

The original reports, frozen protocols, results, manifests, logs, handoffs and certificates retain the paths, source hashes and repository names recorded during acquisition. For example, the old assay owner in the corpus manifest refers to the same [transferred commit](https://github.com/Alchemical-Rabbit/computational-assays/commit/67bc34da2d2cbb76bb12580458aa386e786a8328). New runs use the configurable paths and current assay owner. The pre-release tree is `49217e7c2029366bddbd56411bf3fff5e7b5a46d`. Use individual provenance records for the exact code and dependencies of earlier stages.

## Study I reference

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
