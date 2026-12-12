# Project Cartography II — Engram Address Distribution, Redundancy and Computational Specialization

**Scope.** A static, CPU-only census of which Engram (per-layer n-gram embedding, block 1) table rows our workloads address, and how often. It also compares those rows with the published 25% pruned table (Cyronius PLE25). The study reads archived token IDs, the immutable checkpoint and cached slices of external artifacts. It does not run the model. Nothing here establishes that any row is behaviourally necessary.

**Evidence classes.** Every result below carries one of these tags. The MRI export carries the same tags, mapped onto MRI's nine classes.

| tag | meaning |
|---|---|
| **[V] verified static fact** | Exact property of checkpoint bytes, hashing or artifact bytes, checked byte-for-byte or against native fixtures. |
| **[M] measured distribution** | Counts over our exact token IDs and addresses. Descriptive, conditional on the corpora. |
| **[R] reconstructed static value** | Deterministic F64 recomputation from static weights (token-only quantities). The context gate is never invented. |
| **[H] hypothetical replacement diagnostic** | Static effect of swapping rows. Labelled controls only; not behaviour. |
| **[P] proposed experiment** | Not run. |

Code is in `engram_census/scripts/`, results in `engram_census/results/`, figures in `engram_census/figures/`. The MRI export is in `engram_census/export/engram_census_v1/` and the corpus manifest in `engram_census/manifest/corpus_manifest.v1.json`. Reproduce with `engram_census/run_all.sh`.

---

## 0. Findings in brief

1. **Workloads touch a tiny, concentrated slice of the table. [M]** 13.56 M assay tokens address 564,417 distinct physical rows, 0.35% of the 160,003,584-row table. The top 1% of those rows carries 67% of assay lookups, and 9.2% carries 90%. The 1.34 M historical Vivisection tokens address 1.35 M rows (0.84%). The 0.58 M-token prose/code reference addresses 4.27 M rows (2.7%): its top 1% carries 29% of lookups, and 78% of its rows are needed for 90%.
2. **Reuse comes mostly from templated program text, not scaffolding. [M]** Scaffold tokens (chat delimiters, system message, empty think, instructions, fences, format markers, headers, layout) are 26.9% of assay lookups and explain 27.4% of cross-origin row reuse. Program statements are 71.7% of lookups, and 97.9% of those land on rows reused across independent origins. Historical scaffold is 5.2% of lookups.
3. **Within an n-gram order, per-head concentration carries no extra information. [V/M]** The 8 bigram heads (and the 8 trigram heads) hash the same context with different prime moduli. Their distributions are therefore identical up to collisions: the top-1% share is 0.653 on every assay bigram head. Collided contexts match a uniform hash exactly (assays 1,143 observed vs 1,184 expected; reference 62,659 vs 62,515), so equal rows almost never mean equal n-grams in these workloads.
4. **Addresses are strictly local and lexical. [V/M]** Across all 13,952 minimal-pair renderings, every row change lies within the edited span or the two tokens after it. Zero rows change from position shift. Answer-preserving surface edits move far more addresses than answer-changing edits. An identifier rename puts 22% (aliasing), 42% (tracing) or 3% (dict) of lookups on rows absent from the original; Python→JavaScript moves 31–67%. The answer-changing minimal edit moves 0.7–5.5%.
5. **Content rows barely overlap across task families. [M]** At matched 10,000-position samples of independent origins, content-only trigram Jaccard is ≤ 0.006 between every pair of assay families. The self baseline (disjoint halves of one family) is 0.19–0.59. Panels of one family overlap as much as the family overlaps with itself. Most cross-family bigram overlap is scaffolding: list × tracing is 0.149 with all tokens and 0.007 content-only. These are task-exclusive token contexts, not evidence of semantic localization.
6. **The PLE25 artifact is what it says, statically. [V]**
   - 6,144 of 6,144 sampled packed rows are byte-identical to our stock table at the bucket the bitmap selects (192/192 rank checks).
   - The bitmap keeps exactly 25.0% per head (2,500,034 per head; head 0: 2,500,040). No bits are set beyond the hash range.
   - The runtime patch's anchors apply exactly to our pinned llama.cpp. Its pinned commit is an ancestor of ours.
   - Its main shard differs from ours only in blk.40 (the MTP block).
   - The 16 fallback rows agree with head means at IQ4_NL precision (cos 0.997), but the exact averaging recipe is **not** reproducible from our bytes.
7. **PLE25 retains assay content at the uniform rate. It retains chat scaffolding and prose far above it. [M]** It keeps 27.8% of assay lookups (26.6% of content tokens), against 25% for a uniform mask. It keeps 100% of system-message lookups, 88% of chat delimiters and 86% of empty-think tokens, and 68.9% of WikiText-2 prose lookups. Only 2.0% of assay positions keep all 16 rows. At 54–64% of the per-head lookups that change between minimal-pair partners, both partners fall back to the same head mean, erasing that head's static distinction (uniform expectation 56%).
8. **A workload-ranked 1%-of-table mask covers held-out assay origins almost completely; rankings from other workloads do not. [M]** Ranked on dev origins, a 1% per-head mask keeps 97.4% of held-out assay lookups. Ranked only on other populations, a 25% mask keeps 48.5%. The PLE25 mask keeps 27.8%. On held-out prose, PLE25 (68.4%) beats our own small dev-half ranking (51.5%).
9. **Statically, PLE25's fallback is a strong perturbation. [H]** At assay content positions, a median of 11.8 of 16 heads fall back. That leaves the projected value at cos 0.57 with the original, at 0.55× its norm, and turns each stream's conv-input direction to cos ≈ 0.59. Our hypothetical head-mean control is indistinguishable from the published fallback rows, to three decimals.
10. **LoGebo comparison. [R]**
    - Block-0 attention write weights are exact token-only quantities. For 99.7% of token events, streams 0–2 receive w < 0.001, and stream 3 receives the largest (median 0.059).
    - So stream 3's small static inject norm does not insulate it; it is the least-suppressed lane.
    - LoGebo's MTP norms match the *earlier* Unsloth revision exactly, not the current one.
    - An inference in Cartography I §3.2 is corrected here (§17).

---

## 1. Corpora and exact enumeration (§4–§5)

`build_assays_corpus.py`, `build_historical_corpus.py`, `build_reference_corpus.py`, `enumerate_addresses.py`; `results/*_corpus_checks.json`, `results/address_verification.json`, `manifest/corpus_manifest.v1.json`.

| store | sequences | tokens | lookup events | distinct exact prefixes | origins |
|---|---:|---:|---:|---:|---|
| computational assays (dev) | 27,904 realizations of 4,432 items | 13,556,868 | 216,909,888 | 9,155,054 | pair_id (partners and renderings share one origin) |
| historical Vivisection | 4,651 | 1,337,303 | 21,396,848 | 655,626 | base item per population |
| reference (prose + code) | 197 documents | 584,892 | 9,358,272 | 584,107 | document |

- **Assays.** These are the package's own archived token IDs. All 27,904 realizations match their recorded SHA-256, the HF tokenizer and the prompt round trip. Labels come from re-rendering through `compassays` (IR → spans → characters → tokens). They cover region, statement unit, sub-span, channel segment, minimal-pair role, axis, edit and dependency record. No validation panel was generated.
- **Historical.** Archived token IDs from Vivisection Phases III/IV math, V reasoning, V.5 closure, VI retrieval, VII/VII-R cardinality, VII-O collections and VIII membership.
  - Segments are kept distinct: 825,674 prompt_constructed, 149,954 teacher_forced_archived, 247,151 generated_stock and 114,524 constructed_suffix tokens.
  - Phase III text was re-tokenized from the archive (`ids_kind` records this).
  - Sealed subject files were refused by path.
  - Source file hashes and the Vivisection commit are recorded.
- **Reference.** WikiText-2 raw test (CC BY-SA 3.0; 64 articles, 297,201 tokens), 24 CPython 3.13 stdlib modules (PSF; 172,125 tokens) and 109 npm CLI JavaScript files (Artistic-2.0; 115,566 tokens). Tokenized with the package's vocab-only native tokenizer. It is a sanity reference, not the training distribution.
- **Verification [V].**
  - The vectorized addressing equals the scalar port on 150 sequences per store plus edge cases.
  - Against all 829 qualified native snapshots, at 6,445 distinct positions, the census rows reproduce the native Engram conv history with min cos 0.9999985 and median 1 − cos 4.2e−15. The shifted-address control gives a median of 0.21.
  - 816/829 snapshot tapes are exact prefixes of historical sequences.
  - No EOS occurs inside any corpus. Every row is within its head's bounds.
  - Addressing config: multipliers (23703573157769, 20109073645365, 8052911324071). Heads 0–7 are bigram and 8–15 trigram. The hash range is 160,003,086 rows plus 498 converter padding rows.

## 2. Distributions, weighting and scaffolding (§6–§7)

`access_stats.py`; `results/access_distributions.json`, `coverage_curves.json`, `scaffold_attribution.json`; figure `figures/concentration.png`.

Three denominators are kept separate: the full table (160,003,584 rows), observed distinct rows, and lookup events (position × head).

| population (event weighting) | tokens | distinct rows | % of table | top 1% rows' share | rows for 90% (fraction of distinct) | effective rows (e^H) |
|---|---:|---:|---:|---:|---:|---:|
| assays: all | 13,556,868 | 564,417 | 0.353 | 0.669 | 0.092 | 12,448 |
| assays: list_state | 1,228,894 | 353,283 | 0.221 | 0.492 | 0.430 | 37,183 |
| assays: variable_tracing | 681,996 | 9,384 | 0.006 | 0.106 | 0.459 | — |
| assays: kv_lookup | 11,624,924 | 124,645 | 0.078 | 0.503 | 0.281 | 7,001 |
| assays: induction | 8,400 | 49,349 | 0.031 | 0.032 | 0.778 | — |
| assays: bracket_closure | 12,654 | 33,476 | 0.021 | 0.231 | 0.697 | — |
| historical: all | 1,337,303 | 1,347,806 | 0.842 | 0.623 | 0.125 | 42,851 |
| historical: VII-O collections | 278,229 | 161,757 | 0.101 | 0.678 | 0.076 | — |
| historical: VIII membership | 382,657 | 157,549 | 0.098 | 0.538 | 0.068 | — |
| historical: III math (teacher-forced) | 157,701 | 573,050 | 0.358 | 0.353 | 0.560 | — |
| reference: all | 584,892 | 4,269,525 | 2.668 | 0.291 | 0.781 | 1,259,005 |

- **Per-family support differs by orders of magnitude.**
  - Variable tracing uses only 278 bigram and 895 trigram contexts for 682 k tokens; its dev name and constant pools are tiny.
  - Induction's random word sequences make nearly every context unique.
  - The assay total is dominated (86% of tokens) by kv_lookup's long dictionaries.
- **Weighting matters [M].**
  - *Event weighting* counts every lookup.
  - *Prefix deduplication* counts each exact token prefix once. It barely changes the assays (top-1% share 0.682), because realizations differ early.
  - *Origin balancing* gives each independent origin a total weight of 1. For the assays it lowers the top-1% share to 0.501 and raises rows-for-90% to 29%, removing kv_lookup's length dominance. For the historical store it raises the top-1% share to 0.724: rows common to every chat transcript dominate once long trajectories stop outweighing short ones.
- **Channels.** The raw channel addresses 560,133 rows; chat_nothink 459,088 and chat_cue_historical 458,967 (chat has no doctest format). The two chat channels share almost all rows (they differ only in the cue tail).
- **Scaffolding [M].**

| population | scaffold share of lookups | lookups on rows reused across origins | scaffold share of that reuse | rows used only by scaffold |
|---|---:|---:|---:|---:|
| assays: all | 0.269 | 0.982 | 0.274 | 33,217 |
| assays: raw / chat_nothink / chat_cue | 0.248 / 0.290 / 0.278 | 0.98 | 0.253 / 0.295 / 0.282 | ~29 k each |
| historical: all | 0.052 | 0.896 | 0.058 | 3,656 |
| historical: VIII membership | 0.106 | 0.883 | 0.120 | 2,167 |

- Layout (newlines and indentation) alone is 20% of assay lookups.
- The remaining reuse is program syntax that recurs across items drawn from the same dev pools. It is templated lexical reuse, not scaffolding.

## 3. Bigram vs trigram heads, collisions (§8)

`access_stats.py collisions`, `minimal_pairs.py`, `surface_forms.py`; `results/collisions.json`.

- **[V]** All 8 heads of one order see the same context and differ only by modulus. Their distinct counts and top shares agree to 3–4 digits (e.g. assays: bigram heads 20,068–20,081 distinct rows, top-1% share 0.653 on every head). Head-level differences therefore reflect collisions only. Per-head overlap is reported for heads 0 and 8 and is otherwise redundant.
- **Bigram rows are reused far more than trigram rows [M].** In the assays, each bigram head has 391 effective rows against 1,547 per trigram head. There are 20,094 bigram contexts against 50,601 trigram contexts.
- **Sensitivity.**
  - An edit at token t changes all 16 rows at t and t+1, and only the 8 trigram rows at t+2. This holds exactly in every minimal pair (`context_d2_bigram_mismatch = 0`).
  - In renames, the trigram-row Jaccard to the original falls to 0.59 (aliasing) and 0.34 (tracing). Bigram rows change identically at the renamed token but recover one position earlier.
- **Collisions [V/M].** Observed collided contexts match the uniform-hash expectation D − m(1 − e^(−D/m)):

| population | observed | expected | max lookup share on collided rows (any head) | max contexts per row |
|---|---:|---:|---:|---:|
| assays | 1,143 | 1,184 | 0.006 | 2 |
| historical | 6,562 | 6,703 | 0.012 | 3 |
| reference | 62,659 | 62,515 | 0.035 | 4 |

## 4. Cross-task overlap (§9)

`overlap.py`; `results/overlap.json`; figure `figures/overlap.png`.

**Method.** There are 16 categories (`groups.task_categories`):
- **assays:** list membership and list cardinality (list_state by query kind); alias/copy binding statements (a sub-span of list_state items, so it is *nested* in the two list categories); variable tracing and reassignment (disjoint panels of one family); dict lookup and overwritten bindings (disjoint kv panels); induction; bracket closure;
- **historical:** NL collection reasoning (VII, VII-R, VII-O, VIII); math and reasoning (III–V); Phase VI retrieval; V.5 thought closure (focus window);
- **reference:** prose, Python, JavaScript.

The unit is the set of distinct physical rows pooled over the heads of one order. Each order is reported over all tokens and over content tokens only (scaffold regions removed). Full-population metrics:
- Jaccard;
- weighted Jaccard (Σmin/Σmax of event counts);
- both containments;
- *coverage transfer* (the share of B's lookup events that land on rows A addresses).

Full-population Jaccard depends on category size. The comparable statistic is therefore the **matched** one: 24 draws of whole independent origins in random order until 1,000 or 10,000 positions, seed 20261211, reporting the mean and the 2.5–97.5% range over draws. The **diagonal is a self baseline**: two samples from *disjoint* origin sets of the same category. Per-head matrices (heads 0 and 8) equal the pooled ones up to collisions (§3).

**Content-only trigram Jaccard, matched 10,000-position samples [M]** (mean [2.5%, 97.5%]):

| pair | across | self A | self B |
|---|---:|---:|---:|
| list membership × variable tracing | 0.004 [0.003, 0.004] | 0.194 | 0.590 |
| list membership × dict lookup | 0.000 [0.000, 0.001] | 0.194 | 0.210 |
| variable tracing × dict lookup | 0.001 [0.000, 0.006] | 0.590 | 0.210 |
| list membership × NL collection reasoning (historical) | 0.000 [0.000, 0.000] | 0.194 | 0.117 |
| list membership × reference Python | 0.000 [0.000, 0.000] | 0.194 | 0.025 |
| reference Python × reference JavaScript | 0.006 [0.005, 0.008] | 0.025 | 0.071 |
| historical math × Phase VI retrieval | 0.040 [0.017, 0.102] | 0.038 | 0.472 |
| *same family:* variable tracing × reassignment | 0.579 [0.543, 0.620] | 0.590 | 0.583 |
| *same family:* dict lookup × overwritten bindings | 0.153 [0.125, 0.186] | 0.210 | 0.146 |
| *nested:* list membership × alias/copy binding statements | 0.112 [0.095, 0.127] | 0.194 | 0.702 |

- **Across families, content trigram rows are almost disjoint [M].** Every cross-family assay pair is ≤ 0.006, against self baselines of 0.19–0.59. Assay families share no content trigram rows with natural-language collection reasoning or with reference code, at matched size.
- **Within a family, panels overlap as much as two halves of one panel.** Variable tracing × reassignment is 0.579 against self 0.59; dict lookup × overwritten bindings is 0.153 against self 0.15–0.21. Their full-population bigram Jaccard is 1.000 and 0.89. The same name, constant and key pools generate both panels.
- **Scaffolding produces most cross-family bigram overlap.** List membership × variable tracing, matched 10 k bigram rows: 0.149 with all tokens, 0.007 content-only. List membership × dict lookup: 0.054 → 0.002. Within families, removing scaffolding changes little (variable tracing × reassignment 0.868 → 0.908).
- **Coverage transfer (full populations, content-only, trigram).**
  - Variable tracing's rows cover 99.8% of reassignment's lookups, and dict lookup's rows cover 98.9% of overwritten bindings.
  - List membership's rows cover 0.2% of dict lookups and 6.4% of variable-tracing lookups.
  - Historical math covers 58% of Phase VI retrieval lookups (a shared chat/maths register; the self baseline for historical math is itself only 0.04).
- **Interpretation limits.** Task-exclusive rows here mean *task-exclusive token contexts*. They come from per-family vocabularies (names, keys, digits, words) and per-family templates. They are not evidence of semantic localization in the table. The categories are *not independent*: renderings of one item share an origin, nested categories share positions, and same-family panels share generators.


## 5. Counterfactual geometry of minimal pairs (§10)

`minimal_pairs.py`; `results/minimal_pairs.json`, `results/alias_copy_contexts.json`.

**Method.** Each pair (a, b) is compared within one rendering (language × format × channel), using exact token alignment: longest common token prefix plus longest common suffix aligned from the end. Changed lookups are attributed to semantic units, using the item's own dependency record [oracle labels].

| family (pair renderings) | changed lookup positions (median) | conv-support-only positions (median) | row changes from position shift alone | pairs with retokenization | static value cos at t+1 (median) |
|---|---:|---:|---:|---:|---:|
| list_state aliasing / receiver / target (5,040) | 4 | 9 | 0 | 1,885 (binding axis 1,872) | 0.22 (p10 0.09, p90 0.89) |
| variable_tracing constant / source (4,200) | 3 | 9 | 0 | 0 | **0.87** |
| kv_lookup value / overwrite / query (4,256) | 3 | 9 | 0 | 259 | 0.09 |
| induction successor (120) | 3 | 9 | 0 | 0 | 0.08 |
| bracket_closure opener (336) | 4 | 0 | 0 | 140 | 0.09 |

- **[V/M] Locality.** The address footprint of an edit is the changed span plus two tokens.
  - Its conv-input footprint adds the dilated taps t+3, t+6 and t+9 (taps t, t−3, t−6, t−9 seen from the output side). That gives up to 9 extra positions whose conv output reads a changed lookup without their own rows changing.
  - No change ever propagates further: the hash has no positional term, and every insertion is absorbed by the suffix alignment.
- **Where the changed lookups sit [M, oracle labels].**
  - *list_state.* Query-relevant statements hold 50% of changed lookups (both sides) and query-irrelevant statements 11%. Scaffold/format tokens after the edit hold 31%.
  - *variable_tracing.* The edited statement holds 48%, scaffold/format 38%, downstream statements 9% and unaffected statements 3%. These are all within two tokens of the edit; there is no dependency-graph reach.
  - *kv_lookup.* Effective binding 42%, query 30%, scaffold 18%, similar-key bindings 11%.
  - The *affected-vs-unaffected* dependency split therefore has no address-level counterpart beyond adjacency.
- **[R] Static value change at the context-changed positions** (same current token, new predecessor).
  - Unrelated contexts give near-orthogonal rows: raw-e cos ≈ 0.02, close to the head-mean floor.
  - Variable tracing is the exception: raw-e cos 0.56, bigram half 0.77, projected value 0.87. Its edits change a digit, and rows for (token, digit-predecessor) contexts are learned to be similar.
  - When only trigram rows change (t+2), value cos is 0.66–0.92.
- **Aliasing vs copying (`b = a` vs `b = a.copy()`, Python and JS) [M].**
  - There are 255 distinct pair-specific trigram contexts; 244 contain an identifier.
  - Every one recurs across all renderings of its language (4 Python, 3 JavaScript); **none** is shared between Python and JavaScript.
  - The only identifier-free context recurring in every Python rendering is `.copy`,`()`,`⏎` (2,496 occurrences).
  - The address-level difference between aliasing and copying is a lexical, per-language, per-identifier association, not a shared "copy" address.
- **Positive controls.**
  - Induction pairs change exactly 3 lookup positions per pair (1 token + 2 contexts) and nothing else.
  - Bracket pairs change 2–40 tokens, depending on the nesting edit.

## 6. Surface-form controls (§11)

`surface_forms.py`; `results/surface_forms.json`; figure `figures/surface_forms.png`.

**Method.** 48 dev items per family (list_state, variable_tracing, kv_lookup), balanced over panels; base rendering Python / comment / raw.
- *Rename* uses `compassays.variants.rename`, which asserts the answer is unchanged.
- *Construction* sets list_state's copy_style to slice / `list()`; the interpreter answer is checked unchanged.
- New renderings are tokenized by `qualify.realize` with the vocab-only tokenizer. No code is executed.
- The row function equals the enumerated corpus rows exactly on 200 sampled realizations.

Share of the variant's lookups on rows absent from the original [M]:

| transform | aliasing / copying | variable tracing | dict lookup |
|---|---:|---:|---:|
| minimal-pair edit (answer changes) | 0.030 | 0.055 | 0.007 |
| copy via slice / via list() (same answer) | 0.030 / 0.057 | — | — |
| identifier rename (same answer) | 0.220 | 0.417 | 0.030 |
| comment → doctest format | 0.363 | 0.595 | 0.374 |
| raw → chat channel | 0.399 | 0.573 | 0.140 |
| Python → JavaScript | 0.594 | 0.666 | 0.306 |

- Every row change in aligned regions lies within two tokens of an edit. The count beyond that is 0 for every transform.
- **[R]** At aligned positions whose rows changed, the projected value keeps median cos 0.13–0.37 under renames and 0.51–0.85 under the answer-changing edit (0.85 for tracing, again the digit-context similarity).
- **Reading.** Engram addresses track surface identity: names, layout, language and channel. The edits that change the computation's answer are the *smallest* address perturbations in this set. Recurring alias/copy contexts (§5) are hypotheses about lexical association only.

## 7. Static row geometry (§12)

`geometry.py`; `results/geometry.json`, `results/table_head_stats.json`.

**[V]** Full-table pass (`table_stream.py`, 1 M-row blocks, every row):
- Mean row norm is ≈ 2.78 in every head (RMS per element 0.246).
- The head-mean vector has norm 0.34–0.36 for bigram heads (12–13% of a row) and 0.40–0.42 for trigram heads (15%).
- PLE25-retained and PLE25-dropped rows have the same mean norm, 2.78.
- The 498 padding rows have norm 0.147.

**[R]** Bounded samples of 2,000 rows per class. Participation ratio is computed per head on 96 rows (maximum ≈ 95).

| row class | order | median norm | cos to head mean | mean pairwise cos within head | participation ratio | Q4 vs BF16 rel L2 |
|---|---|---:|---:|---:|---:|---:|
| frequent, shared by ≥ 4 task categories | bigram | 2.84 | 0.205 | 0.143 | 20.1 | 0.076 |
| frequent, shared | trigram | 2.79 | 0.164 | 0.030 | 53.2 | 0.076 |
| scaffold (≥ 90% scaffold lookups) | bigram | 2.90 | 0.200 | 0.131 | — | 0.076 |
| rare, single-category singletons | trigram | 2.77 | 0.155 | 0.023 | 53.9 | 0.076 |
| collision rows | trigram | 2.77 | 0.157 | 0.025 | 53.5 | 0.076 |
| never addressed (baseline) | bigram / trigram | 2.76 / 2.78 | 0.124 / 0.148 | 0.016 / 0.022 | 53.2 / 53.7 | 0.076 |

- Frequent and scaffold **bigram** rows share a common component: higher alignment with the head mean, six to nine times the baseline pairwise cosine, and a participation ratio of 20 instead of 53.
- Frequent trigram rows, rare rows and collision rows are indistinguishable from never-addressed rows.
- IQ4_NL quantization error is the same in every class (rel L2 0.076, cos 0.997).

## 8. Projected values, conv support and recovered gates (§13)

`geometry.py`; `results/geometry.json`. Cartography I gates: `../results/engram_gates_population.json`.

**[R] Token-only quantities** at 3,000 sampled positions per group:
- The concatenated lookup e has norm ≈ 11.2. The static value (W_value·e) has RMS 0.23–0.26 (0.43 at kv scaffold).
- Bigram heads carry 62–83% of the projected value (median share); trigram heads carry 17–38%.
- The normalized keys of streams 0 and 2 are nearly parallel (median cos 0.86). Other stream pairs are at ≤ 0.35.
- The conv input is RMSNorm(value)·γ_conv,s, scaled by r_s = g_s·rms(v)/√(g_s²·ms(v)+ε). Cartography I measured r = [0.08, 0.95–0.99] for streams 0 / 1–3.
  - For streams 1–3, the conv-input *direction* is token-only.
  - For stream 0 it is attenuated and gate-dependent.
- The conv output at t reads conv inputs at t, t−3, t−6 and t−9. Its value depends on the residual through the gates and is not reconstructed here.

**Gate join [R, Cartography I native recovery].**
- Of the 6,445 recovered gate positions, 6,328 join census positions by exact SHA-1 int32 prefix identity. The approximate t−9 tap was not used.
- Median gates: s0 0.0003, s1 0.011, s2 0.015, s3 0.018.
- Spearman correlation of log gate with log census frequency of the position's trigram row: s0 −0.51, s1 −0.32, s2 −0.49, **s3 +0.30**.
- Positions whose 16 rows PLE25 fully retains have lower s1/s2 gates (0.0096 / 0.0113) and a higher s3 gate (0.0228) than positions with ≥ 8 fallbacks (0.0133 / 0.0168 / 0.0163).
- This is descriptive. Positions from one trajectory are dependent, and it says nothing about causation.

## 9. PLE25 verification (§14)

`ple25_fetch.py`, `ple25_verify.py`, `iq4nl_replica_check.py`; `results/ple25_verification.json`, `results/iq4nl_replica_check.json`. External data were fetched with ranged reads only; nothing downloaded was executed.

| item | finding | class |
|---|---|---|
| Source checkpoint | Cyronius/Qwen4-35B-A3B-PLE25-GGUF @ 29e34724. Table GGUF LFS sha aa51d37b…; bitmap 42a97d01… (matches README and LFS). The table GGUF is a split shard 2/2 with one tensor, `per_layer_token_embd.weight`, IQ4_NL, ne [128, 40,000,566]. | V |
| Hash compatibility | PLE25 keeps the original hash and translates its output. Retained rows are byte-identical to our stock table at the bitmap-selected bucket (6,144/6,144 rows in 24 blocks spread over the whole packed range). Our shard 2 equals Unsloth's shard 2 at both revisions. | V |
| Head boundaries / logical→physical | The bitmap is indexed by global bucket (physical row). 160,003,088 bits, zero beyond 160,003,086. The patch derives the head as `i % n_heads` over the flat gather vector, matching our verified token-major/head-minor layout (`idx[i*n_heads+h]`). | V |
| Bitmap encoding | LSB-first within bytes, read into little-endian uint64 words (2,500,049 words; the loader's word-count and high-bit checks pass). | V |
| Rank / offset | packed = 16 + prefix[row/64] + popcount(word & (bit−1)), checked forward and inverse (select) on 192 + 6,144 rows. | V |
| Retained count | 40,000,550 = 16 × 2,500,034 + 6; exactly 25.0% per head. The table holds 40,000,566 rows (16 fallbacks first). | V |
| Replacement semantics | Missing bucket → packed row `head`, one fallback per head shared by every missing context of that head. Unpacked mode → `table_rows − 16 + head`. | V |
| Per-head fallback | Cos 0.997 with our per-head mean over all rows; relative error 0.07, against an IQ4_NL requantization floor of 0.07–0.08. A replica of ggml's IQ4_NL quantizer matches ggml on 216/216 vectors, but requantizing our all/retained/dropped head means reproduces 0/64 fallback blocks. The averaging set, precision and quantization recipe are **not identified**. | V (negative) |
| Quant formats | Table IQ4_NL (72 B/row), as in our stock shard 2. Main shard UD-Q4_K_M. | V |
| Main decoder | Unsloth shard 1 @ 00b08184 (sha e726deb2…) vs ours (= Unsloth main, d37d1909…). Headers (KV and all 911 tensor infos) are identical. In 16 KiB start/mid/end windows of all 911 tensors, only **30 blk.40 tensors** (MTP/draft: 17 Q5_K, 11 F32, 2 BF16) differ. This is a bounded window check, not a full-shard hash. | V |
| Runtime modifications | `patch_runtime.py` (read statically) edits `src/models/qwen4exp.cpp` (loader acceptance, gather translation, helper struct) and `tools/perplexity/perplexity.cpp` (per-token KL dump, special-token parsing). Activation is by `QWEN4_PLE_ROW_MASK`. Its anchors occur exactly once in our f7c9e791 source (lines 209, 1376, 9). PLE25 pins llama.cpp 0a069810, an ancestor of ours, 146 commits behind. Nothing was patched or built. | V |
| Hazard | On our stock 160,003,584-row table, the loader would accept the mask in **unpacked** mode, and missing buckets would read converter padding rows (norm ≈ 0.14), not head means. | V |

PLE25 is an external artifact. It is **not authorized** as a replacement for our immutable experimental model and was not used as one. Its README claims (WikiText-2 PPL 9.54 → 10.55, BFCL screens, a table-off ablation) are not verified here.

## 10. PLE25 coverage of our addresses (§15)

`ple25_coverage.py`; `results/ple25_coverage.json`; figure `figures/ple25_coverage.png`. The published bitmap is used as-is; no mask is substituted. A uniform 25%-per-head mask would give 0.25 per lookup and 0.25¹⁶ ≈ 2e−10 for all 16 rows.

| population | lookups retained | bigram / trigram | distinct rows retained | positions with all 16 retained | ≥ 1 fallback |
|---|---:|---:|---:|---:|---:|
| assays: all | 0.278 | 0.289 / 0.267 | 0.252 | 0.020 | 0.980 |
| assays: content tokens | 0.266 | 0.274 / 0.258 | — | 0.004 | — |
| list_state / variable_tracing / kv_lookup | 0.336 / 0.454 / 0.261 | — | 0.251 / 0.330 / 0.254 | 0.068 / 0.170 / 0.006 | — |
| induction / bracket_closure | 0.247 / 0.280 | — | 0.248 / 0.254 | 0 / 0 | 1.0 / 1.0 |
| historical: all (scaffold / content) | 0.428 (0.760 / 0.410) | 0.526 / 0.330 | 0.299 | 0.113 | 0.887 |
| reference prose (WikiText-2 test) | 0.689 | 0.815 / 0.564 | 0.519 | 0.418 | 0.582 |
| reference Python / JavaScript | 0.339 / 0.287 | — | 0.302 / 0.287 | 0.043 / 0.014 | — |

- **Scaffolding [M].**
  - Assay system message 1.000, chat delimiters 0.878, empty think 0.863, instruction 0.403, answer cue 0.354.
  - Format markers 0.177. The bigram rows of `>>>` / `# ->` are almost all dropped (0.025).
- **Role spans [M, oracle labels]: no preference for computationally relevant spans.**
  - kv_lookup: effective binding 0.268, stale 0.268, similar-key 0.264, distractor 0.262, query 0.242.
  - list_state: binding statement 0.260, query-relevant statements 0.263, query-irrelevant 0.266.
  - variable_tracing: edited statement 0.435, downstream 0.374, unaffected 0.427, query 0.250. Digits and assignment syntax are well covered; dependency relevance is not.
  - Phase VI retrieval: target 0.693, collateral 0.690, other 0.712.
- **Minimal-pair contrast under PLE25 [M].** Per head, for lookups that differ between partners:

| family | both sides retained (intact) | one side falls back | both fall back to the same head mean (collapsed) | pairs with ≥ 1 collapsed head |
|---|---:|---:|---:|---:|
| list_state (binding axis) | 0.039 (0.033) | 0.341 | 0.620 (0.635) | 1.00 |
| variable_tracing (constant axis) | 0.477 (0.506) | 0.243 | 0.280 (0.261) | 1.00 |
| kv_lookup | 0.062 | 0.379 | 0.559 | 1.00 |
| induction / bracket | 0.061 / 0.074 | 0.379 / 0.385 | 0.560 / 0.541 | 1.00 / 0.75 |
| uniform 25% reference | 0.0625 | 0.375 | 0.5625 | — |

- Renaming: PLE25 coverage of renamed identifiers is not separately tabulated. Rename variants address rows that are mostly absent from the corpus (§6), and their retention follows the content rate.
- **Caveats.**
  - PLE25's ranking used an unpublished "domain-balanced hit count" plus 30,937 donor rows from 120 tool-schema prompts, so overlap between its calibration data and our corpora is unknown.
  - PLE25's own evaluation used WikiText-2 test, the source of our reference prose.

## 11. Simulated retention (§16)

`retention_sim.py`; `results/retention_sim.json`; figure `figures/retention.png`.

**Method.** Independent origins are split by SHA-256 parity into dev (ranking) and eval halves. Assays: 7.10 M dev / 6.45 M eval positions; historical 0.72 M / 0.62 M; reference 0.31 M / 0.27 M.

**Rankings.** All use dev lookups only, with a seeded hash tie-break:
- corpus-balanced frequency (sum over corpora of count/N), pooled globally, per head (proportional to head size) or order-balanced;
- uniform random (5 seeds);
- task-specific (the target's own dev half);
- cross-task (every other population only);
- the PLE25 bitmap.

**Budgets** are 1 / 5 / 10 / 25 / 50% of two bases:
- **full table**: the dev-ranked support is always kept, and unseen rows are filled uniformly at random by a seeded hash;
- **observed support**: a fraction of the pooled dev support per head (3,531,501 rows), with the same absolute budget for every ranking and unseen rows never kept.

This measures coverage, not behaviour.

Held-out lookup events retained [M]:

| target (eval half) | events on rows seen in own dev half | full 1% per-head | full 25% per-head | full 25% cross-task | full 25% random (5 seeds) | **PLE25** (25%) | all-16 retained, per-head 25% / PLE25 |
|---|---:|---:|---:|---:|---:|---:|---:|
| assays: all | 0.980 | 0.974 | 0.985 | 0.485 | 0.256 | 0.278 | 0.972 / 0.021 |
| assays: content only | 0.973 | 0.966 | 0.980 | 0.402 | 0.254 | 0.266 | 0.964 / 0.004 |
| list_state | 0.800 | — | 0.850 | 0.512 | 0.253 | 0.336 | 0.740 / 0.068 |
| kv_lookup | 0.998 | 0.997 | 0.999 | 0.502 | 0.256 | 0.262 | 0.996 / 0.007 |
| induction (control) | 0.081 | — | 0.312 | 0.252 | 0.249 | 0.246 | 0.012 / 0 |
| historical: all | 0.849 | 0.825 | 0.890 | 0.416 | 0.250 | 0.425 | 0.800 / 0.113 |
| historical: III math | 0.570 | — | 0.732 | 0.632 | 0.251 | 0.463 | 0.509 / 0.144 |
| reference: prose | 0.351 | 0.330 | 0.515 | 0.346 | 0.249 | **0.684** | 0.221 / 0.412 |
| reference: Python / JS | 0.388 / 0.579 | — | 0.562 / 0.702 | 0.400 / 0.414 | 0.25 | 0.324 / 0.287 | 0.276 / 0.029; 0.498 / 0.015 |

- **Observed-support basis**, 1% (35 k rows), assays: per-head 0.748, task-specific 0.846, cross-task 0.231, random 0.013. At 5% (177 k rows): 0.949 / 0.975 / 0.284 / 0.055. Held-out prose at 25%: per-head 0.292, task-specific 0.321, random 0.091.
- **Allocation scheme barely matters.** Global, per-head and order-balanced allocation agree within 0.01 almost everywhere. At these budgets coverage is set by *which corpus ranks the rows*, not by how the budget is split across heads.
- **Unseen rows.** Under the full-table basis, an eval row unseen in dev is kept with probability (budget − ranked support)/(unseen rows). This random fill is what lifts every curve at 25–50% (cross-task 0.31 → 0.65 for assays from 1% to 50%).

## 12. Static replacement diagnostics (§17)

`geometry.py`; `results/geometry.json`. Up to 3,000 positions per group; statistics over positions with ≥ 1 PLE25-missing head. **[H]**

Median static effect of replacing the PLE25-missing heads:

| group (mean missing heads) | arm | lookup e cos | value cos | value norm ratio | conv-input direction cos (s0–s3) |
|---|---|---:|---:|---:|---|
| list_state content (11.7) | **PLE25 fallback rows** | 0.519 | 0.569 | 0.549 | 0.60 / 0.59 / 0.59 / 0.59 |
| | hyp head mean | — | 0.569 | — | — |
| | hyp random same-head row | — | 0.320 | — | — |
| | hyp zero row | — | 0.521 | — | — |
| variable_tracing content (9.7) | PLE25 fallback | 0.529 | 0.630 | 0.540 | 0.66 / 0.66 / 0.65 / 0.65 |
| kv_lookup content (11.8) | PLE25 fallback | 0.517 | 0.576 | 0.541 | 0.61 / 0.60 / 0.60 / 0.60 |
| induction content (12.0) | PLE25 fallback | 0.510 | 0.548 | 0.549 | 0.57 / 0.57 / 0.56 / 0.56 |
| historical content (9.5) | PLE25 fallback | 0.576 | 0.651 | 0.608 | 0.67 / 0.67 / 0.67 / 0.66 |
| reference prose (5.0) | PLE25 fallback | 0.742 | 0.838 | 0.837 | 0.85 / 0.84 / 0.84 / 0.82 |

- The value cos falls smoothly with the number of fallback heads, from ≈ 0.93 at 3 to ≈ 0.56 at 12 and ≈ 0.30–0.40 at 15–16. It does not depend on content class.
- The conv input is RMS-normalized, so the replacement changes its *direction* only (cos ≈ value cos); its magnitude is restored.
- The direct gated term g_s·v would shrink with the value norm, but the gates are tiny (§8).
- The **head-mean control is a hypothetical control**, not a reproduction of Cyronius's method. That it matches the published fallback rows to three decimals reflects the fallback/mean agreement in §9.

## 13. Comparison groups and future native protocol (§18–§19)

`future_experiments.py`; `results/future_experiments.json`. **[P]**

**Groups.** Physical row lists with matched controls: same head, same log₂ event-count bin. There are no utility scores.
- 256 frequent rows shared by ≥ 4 categories.
- Rare single-category singletons, 32 per category.
- Minimal-pair rows changed at the edit (list_state binding, variable_tracing constant, kv_lookup value; a-side and b-side), each with a matched row addressed only in query-irrelevant statements. Match rates: 0.98 / 1.00 (list_state), 0.94 / 0.88 (tracing), 0.58 / 0.59 (kv).
- Rows stable across all 7 renderings of a list_state item: 400 items, mean 502 rows per item.
- 256 collision rows with matched single-context rows.

**Protocol (proposal only).** Requires coordinator authorization, GPU time and Astra's eventual Phase IX-Q qualified assays. Which assays qualify is not assumed.
- **Arms:**
  - original;
  - matched random-row replacement;
  - mean-row replacement, labelled hypothetical, with PLE25's fallback rows as a separate arm;
  - frequency-selective 25% retention ranked on independent dev origins;
  - statement-specific vs matched-irrelevant replacement;
  - selective restoration of statement-specific rows on top of frequency-selective pruning;
  - direct-gated-only vs conv-only Engram paths, after capturing `ple_gate-1` / `ple_conv_out-1`.
- **Metrics:** answer log-probability margin, accuracy, answer-token KL against the original, first divergence. Report per family and per axis, with origin-level bootstrap.
- **Controls:** induction and bracket positive controls; within-head address derangement.
- **Stop rules:** pre-registered thresholds on the dev half only.

## 14. LoGebo addendum (§20)

`logebo_check.py`; `results/logebo_check.json`. LoGebo/qwen4-steering-lab @ 20a13742 (MIT) was read statically only. Persona, steering and shutdown content was not examined.

**What they measured.** Unsloth UD-IQ2_XXS on Metal (llama.cpp aa16847+). Activations come from `cb_eval` copies of `l_last-L`. Per-stream "act_norm" is the norm of the *token-averaged* state, averaged over records. HC weights enter only as static tensor statistics; nothing reads 2σ(inject).

| quantity (s0, s1, s2, s3) | LoGebo | ours (UD-Q4_K_M; BF16 identical to 4 d.p.) | note |
|---|---|---|---|
| L0 attention inject row ℓ2 | 7.348, 7.134, 8.117, 0.363 | 7.352, 7.137, 8.118, **0.370** (Q8_0 tensor) | coordinator values reproduced; IQ2_XXS rounding |
| LM-head `output_hc_norm` RMS | 4.3319, 2.3193, 3.3214, 4.3357 | identical | **s0 and s3 differ by 0.1%**; "s3 1.87× larger" compares s3 with s1 only |
| MTP `hc_head_norm` RMS | 4.5438, 2.8967, 4.4735, 5.5141 | 4.5570, 2.8889, 4.4559, 5.5148 | LoGebo equals **Unsloth 00b08184 exactly** (4.5438, 2.8967, 4.4735, 5.5141, read from cached windows). The draft tensors were updated afterwards (cf. §9). |

- **Small static inject ≠ small effective write.**
  - The write weight is w = 2σ(W_inject·RMSNorm(x)·γ/4) (`qwen4exp.cpp:430-456`, no bias). At block 0 every stream holds the token embedding, so w is an exact token-only quantity [R].
  - Weighted by token frequency over our corpora (29,529 token types, 15.5 M events):
    - **streams 0–2** get w < 0.001 for 99.7% of events. 231 token types (0.32% of events, e.g. `<|im_end|>`) get w ≈ 2 in all three, so block 0's write is a per-token binary switch on those lanes.
    - **stream 3** gets a graded w of 0.03–1.40 (median 0.059).
  - The tiny stream-3 inject row therefore does not insulate stream 3. It is the lane with the least suppression; the large rows of streams 0–2 drive their logits to large magnitudes, mostly negative.
- **MTP is inactive in stock** (coordinator; LoGebo's runs pass no draft flags either). MTP norm values are irrelevant to stock generation and depend on the checkpoint revision.
- **No flat stream-3 plateau in our data.**
  - Over VII-O's 24,548 frames, per-token mean stream-3 norms rise from 8.89 (L23) to 13.30 (L34), +50%. Cartography I's per-stream RMS medians give 0.196 → 0.291 → 1.497 at L23 / L34 / L39.
  - LoGebo's flat [8.53, 9.54] over L14–35 comes from norms of token-averaged states on different prompts and a 2-bit checkpoint. Token-averaging conflates magnitude with direction consistency: stream 3 has a nearly fixed direction (cos 0.94 with its mean at L39, Cartography I), so it survives averaging while the other streams shrink.
  - The two measures are not comparable.
- **Static gain or margin ≠ causal necessity.** LoGebo's own control steers stream 3 along a random orthogonal direction at the same angle and sees no collapse (HumanEval 92%). The stream-3 effect is direction-specific and is not explained by stream 3's static read gain. Cartography I's exact final-readout decomposition gives margin shares s0 0.43, s3 0.34.
- No static measurement of LoGebo's was duplicated beyond the three checks above.

## 15. MRI export (§21)

`mri_export.py`; `export/engram_census_v1/` (bounded, versioned; `export/SCHEMA.md` documents the envelope).

**Envelope.** Each file is `{schema: "mri.engram_census/1", section, census_class, evidence_class, sources: [path, sha256], data}`. MRI evidence classes used:
- static_checkpoint_parameter: verified static facts;
- descriptive_statistic: distributions;
- reconstructed_computation: static reconstructions;
- exploratory_interpretation: hypothetical replacement diagnostics, with census_class marking them hypothetical;
- proposed_experiment;
- oracle_ground_truth: assay dependency labels.

**Sections:** corpora, addressing, table_head_stats, per_head_and_concentration, frequency_curves, scaffold_attribution, collisions, overlap_matrices, minimal_pairs, surface_forms, row_geometry, projected_values, replacement_diagnostics, ple25_verification, ple25_coverage, retention_simulation, logebo_static_check, future_experiments.

Lists are capped at 200 entries, with an explicit `_truncated` count. The MRI repository (9f38d360) was read for its evidence classes and was not modified. Proposed for coordination with Gemini: a dedicated `hypothetical_static_diagnostic` class, so these diagnostics need not be folded into exploratory_interpretation.

## 16. Implications for an event-addressed memory (§24)

These are constraints suggested by the static facts. They do not extrapolate from n-grams to semantic memory.
- **Keys.** The n-gram key is surface identity with a two-token reach. Renames, layout, channel and language move 14–67% of addresses, while answer-changing edits move ≤ 6%. A memory meant to be addressed by *events or contents* cannot inherit invariance from n-gram hashing; it needs keys invariant to renaming and format by construction.
- **Capacity.** Templated workloads occupy ≤ 1% of a 160 M-row table, and 9–43% of their observed rows cover 90% of lookups. Open text has a long tail: 35% of held-out prose lookups fall on rows unseen in a same-domain dev half.
- **Collisions.** These behave like uniform hashing and are negligible for templated workloads (≤ 0.6% of lookups on collided rows).
- **Read path.** Native gates are tiny, and the conv branch (taps t…t−9) carries most of the write (Cartography I). Static replacement changes the conv-input direction while normalization hides the magnitude change. A design should treat temporal smoothing and normalization as part of the memory's read semantics.

## 17. Erratum to Cartography I

REPORT.md §3.2 (Cartography I) said that stream 3's block-0 attention write weight is "pinned near 1, a plain residual add". That was inferred from its small inject-row norm (0.18 there, a per-input-block norm; the full row ℓ2 is 0.370). The exact token-only reconstruction in §14 shows a median of 0.059 for stream 3 and < 0.001 for streams 0–2 at 99.7% of events. The small row norm does not imply w ≈ 1, because the inject logit is a dot product with a normalized 8,192-wide input, not with a unit vector. The rest of Cartography I §3.2 (blocks 8–35, reconstructed from captured residuals) is unaffected.

## 18. Constraints honoured and resource accounting

- **Compute.** CPU only. No model inference and no GPU (`CUDA_VISIBLE_DEVICES=''` for the vocab-only tokenizer and for ggml's host-side quantize function).
- **Nothing modified or run that the directive forbids.** No checkpoint, runtime or row replacement. No causal intervention, assay qualification or validation-panel generation. No sealed Phase VIII subjects. No Phase IX-Q outcomes. No Kimi cardinality probes. No population-level recurrent-state probes on the sentinel paths.
- **Source repositories.** Vivisection, MRI, audit, computational-assays and models are untouched.
- **Downloaded content** (PLE25 `patch_runtime.py`, LoGebo) was read as text or AST only and never executed. Python reading downloads ran with `-I`.
- **Disclosure.** Earlier in this session, an exploration subagent read the *field names* of the first record of sealed files (`phase7/subjects/confirmation.jsonl`, the Phase VII-R stage-b/causal subject files and `phase8/subjects/replication.jsonl`) before they were recognized as sealed. No contents or outcomes were read, and those files are refused by path in the corpus builders.
- **External downloads** (cached in `engram_census/external/`, git-ignored):
  - PLE25 ranged reads and small files: 97.5 MB over 36 requests. That includes the 20 MB bitmap, 8 MiB table header, 16 fallback rows, 24 × 256 packed rows and the 32 MiB Unsloth shard-1 header.
  - 2,205 × 16 KiB Unsloth windows: 35.1 MB.
  - WikiText-2 zip: 4.6 MB.
  - LoGebo shallow clone: 30 MB.
  - About 137 MB on disk in total; the multi-GB table and shard were never downloaded whole.
- **Disk.** Derived data in `engram_census/data/`: 1.5 GB (rows, contexts, prefix keys, PLE25 kept masks; git-ignored). Results 7.1 MB, figures 0.3 MB.
- **Wall-clock** (64-core host, CPU only). Table stream 53 s. Access statistics ≈ 10 min in all. Minimal pairs 29 s. Surface forms 38 s. PLE25 verification 7 s; coverage 1.9 min. Retention 5.9 min. Geometry 2.8 min. LoGebo check 20 s. Comparison groups 61 s. Overlap 47 s. Corpus builds and enumeration: minutes each.

## 19. Reproduction

`bash engram_census/run_all.sh` runs every stage in dependency order. It is CPU-only and reuses the cached external files (`ple25_fetch.py` refetches only what is missing). Results embed provenance: script and implementation SHA-256, llama.cpp commit, checkpoint record, `gpu_used: false`, `model_inference_used: false`.
