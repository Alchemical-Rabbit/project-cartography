# Project Cartography

[Alchemical Rabbit](https://alchemicalrabbit.ai) · Mechanistic interpretability · Qwen4-35B-A3B

**Which parts of a language model carry a signal, and which parts use it?** We traced four residual streams through Qwen4, counted the memory addresses its tokens select, and tested how much a recurrent head’s weights reveal about its timescale. Five studies connect checkpoint structure to observations from the native runtime.

[Verify the results](#check-the-evidence) · [Reproduction guide](REPRODUCING.md) · [Tensor inventory](inventory/tensor_inventory.json) · [Open questions](HYPOTHESES.md)

![Across four residual streams, stream 1 grows fastest and holds most of the variance at intermediate depths.](figures/stream_depth.png)

**I · Where does the signal go?** Stream 1 accounted for 80–85% of the variance across captured frames at layers 23–34. Its share of the final logit margin between the top two tokens was only 8%. We reconstructed the final mixer on CPU and recovered the native top token on all 775 frames. Those shares describe the readout. A causal test would require intervening on the streams.

[Read Study I](REPORT.md) · [Stream measurements](results/streams_structure.json) · [Mixer reconstruction](results/hc_pathways.json)

## Which memory addresses do different workloads use?

**II · Engram address census.** Qwen4 maps short token sequences to rows in a 160-million-row embedding table. Across 13.56 million tokens from [Computational Assays](https://github.com/Alchemical-Rabbit/computational-assays), the model addressed just **564,417 distinct rows**. The busiest 1% of those rows accounted for 67% of lookups. In the reference sample of prose and code, the corresponding share was 29%. A pruning policy calibrated on one workload could therefore look very different on another.

![Cumulative lookup coverage for bigram and trigram rows across computational assays, archived trajectories and reference text.](engram_census/figures/concentration.png)

[Read Study II](engram_census/REPORT.md) · [Coverage curves](engram_census/results/coverage_curves.json) · [Pruned-table checks](engram_census/results/ple25_verification.json)

## Can the weights predict how long a signal lasts?

**III · Learned weight representations.** We compared a learned encoder, Theta, with conventional weight statistics and random projections. Adding Theta to the conventional features improved held-out R² from 0.20 to 0.27 when predicting static half-life from recurrent projections. It gave no detectable improvement on a separate task, predicting expert depth. [Read Study III](weightspace_atlas/REPORT.md) · [Protocol](weightspace_atlas/PROTOCOL.md) · [Head-level predictions](weightspace_atlas/results/gdn_heads.json)

**IV · Transfer across architectures.** We froze a predictor trained on Qwen4 and tested it on 1,152 Qwen3-Next heads. Conventional features gave a pooled within-layer Spearman correlation of **0.568**, with positive correlations in all 36 recurrent layers. Adding Theta reduced transfer performance. The target here is a decay parameter at a fixed input setting. Actual retention depends on the input, as the comparison below shows.

![Static half-lives vary widely even within a layer. Input-dependent measurements in block 24 preserve much of the ordering but shift the timescale.](figures/recurrent_timescales.png)

[Read Study IV](temporal_coadaptation/REPORT.md) · [Protocol](temporal_coadaptation/PROTOCOL.md) · [Transfer results](temporal_coadaptation/results/stage_f_transfer.json)

## What changed after post-training?

**V · Comparative anatomy.** Swift and ThinkingCap both differed from stock in the same 130 attention and recurrent projections. ThinkingCap also changed the input-dependent decay and write-gate projections and the shared experts. A separate check established equality across all 128 parts of Swift’s Engram table. Some routed-expert bytes remain unexamined. The comparisons establish where released weights differ and leave their behavioral effects open.

[Read Study V](posttraining_anatomy/REPORT.md) · [Swift](posttraining_anatomy/SWIFT_MODIFICATION_SCOPE.md) · [ThinkingCap](posttraining_anatomy/THINKINGCAP_MODIFICATION_SCOPE.md) · [Engram addendum](posttraining_anatomy/addenda/A1_swift_ple/REPORT.md)

## Check the evidence

With Python 3.12 or newer, run this from the repository root. It uses the standard library and the checked-in evidence. No model download, GPU or network access is needed.

```sh
python3 scripts/verify_release.py
```

The check covers the tensor inventory, Engram coverage, two held-out R² scores, the cross-model rank correlation, the Swift certificate and all 66 files listed in five MRI export manifests. It reads saved predictions and records. It does not refit models or compare the original checkpoint bytes.

[Redraw all nine figures](REPRODUCING.md#redraw-the-figures) or [see which inputs each study needs](REPRODUCING.md#full-study-runs). Some experiments rely on private native captures. The reports distinguish direct observations, reconstructed quantities, static measurements and proposed experiments.

Further reading includes an [exploratory comparison of two GGUF releases](external_checkpoint/REPORT.md), the [runtime component inventory](inventory/components.json) and the [vendored Theta source and MIT notice](weightspace_atlas/vendor/VENDORED.md).
