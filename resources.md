# Resources Catalog — Does the ICL–Finetuning Gap Close with Scale?

## Summary
Resources gathered for the research project. **15 papers** downloaded (14 deep-read with
structured notes), **4 datasets** downloaded, **1 code repository** cloned. Full synthesis in
[`literature_review.md`](literature_review.md); per-resource detail in the directory READMEs.

---

## Papers (15)
Found via the paper-finder service (diligent mode), two queries; resolved to open-access PDFs
via the Semantic Scholar / arXiv APIs. Detailed notes in `literature_review.md`; index in
`papers/README.md`.

| Title (short) | Authors | Year | File | Bearing on hypothesis |
|---|---|---|---|---|
| Few-shot FT vs ICL: A Fair Comparison | Mosbach et al. | 2023 | `papers/mosbach2023_fewshot_ft_vs_icl_fair_comparison.pdf` | FT **overtakes** ICL at scale (125M–30B) — gap closes then reverses |
| ICL vs FT generalization: controlled study | Lampinen et al. (DeepMind) | 2025 | `papers/lampinen2025_icl_vs_finetuning_generalization_controlled.pdf` | ICL advantage **grows** with scale; augmented-FT helps at all sizes |
| FT vs ICL: Formal Language Perspective | Ghosh et al. | 2026 | `papers/ghosh2026_ft_vs_icl_formal_language.pdf` | FT size-invariant; ICL scale-/family-dependent, non-monotonic |
| Deeper Insights: ICL over FT | Yin et al. | 2024 | `papers/yin2024_deeper_insights_icl_over_finetuning.pdf` | On implicit-pattern tasks ICL gap **widens** (0.5B–7B) |
| ICL vs Supervised Learning behaviour | Wang et al. | 2023 | `papers/wang2023_icl_vs_supervised_learning_behaviour.pdf` | Gap **closes/reverses** in ICL's favor (774M–6.7B) |
| Model Scale for Compositional Generalization | Qiu et al. (MIT/Google) | 2022 | `papers/qiu2022_model_scale_compositional_generalization.pdf` | FT flat/neg, ICL positive but still below small FT (60M–540B) |
| Small vs Large LLMs: 100-sample break-even | Pecher et al. | 2024 | `papers/pecher2024_small_vs_large_break_even_100samples.pdf` | Gap driven by task traits, **not** general-model scale |
| Fine-Tuned In-Context Learners (ICL+FT) | Bornschein et al. (DeepMind) | 2025 | `papers/bornschein2025_finetuned_in_context_learners.pdf` | Hybrid ICL+FT dominates at all scales (2B–27B) |
| ICL Falls Short on Specification-Heavy Tasks | Peng et al. | 2023 | `papers/peng2023_icl_fall_short_specification_heavy.pdf` | FT scales; gap closes via **alignment**, not scale |
| Length Generalization in LLMs | Anil et al. (Google) | 2022 | `papers/anil2022_length_generalization_llms.pdf` | FT flat across 244M–128B; ICL+scratchpad scales |
| Emergent Abilities of LLMs | Wei et al. | 2022 | `papers/wei2022_emergent_abilities_llms.pdf` | Both emergent; FT can lower the emergence threshold |
| Are Emergent Abilities just ICL? | Lu et al. | 2023 | `papers/lu2023_emergent_abilities_just_icl.pdf` | Instruction-tuning ≈ implicit ICL across scale |
| Observational Scaling Laws | Ruan et al. | 2024 | `papers/ruan2024_observational_scaling_laws.pdf` | Cheap scale-trend methodology (FT = future work) |
| Predicting Emergent Capabilities by Finetuning | Snell, Levine et al. | 2024 | `papers/snell2024_predicting_emergent_capabilities_finetuning.pdf` | FT→ICL emergence offset **constant** across 3B–13B |
| Scaling Laws & ICL: Unified Theory | Mehta & Gupta | 2025 | `papers/scaling_laws_and_icl_unified_theory.pdf` | Theory: ICL power-laws in L, d, k, D (skim-only) |

---

## Datasets (4)
Standard text-classification benchmarks for measuring ICL and FT on identical tasks across a
model-size sweep. Data files excluded from git (`datasets/.gitignore`); re-download and per-
dataset detail in `datasets/README.md`. Each dir has a `samples.json`.

| Name | Source | Size | Task | Location |
|---|---|---|---|---|
| SST-2 | `nyu-mll/glue` (sst2) | 67k/872/1.8k | Binary sentiment | `datasets/sst2/` |
| RTE | `nyu-mll/glue` (rte) | 2.5k/277/3k | Binary NLI/entailment | `datasets/rte/` |
| AG News | `fancyzhx/ag_news` | 120k/7.6k | 4-class topic | `datasets/ag_news/` |
| SUBJ | `SetFit/subj` | 8k/2k | Binary subjectivity | `datasets/subj/` |

Mix of binary and multi-class is deliberate — Pecher et al. show task type (binary vs
multi-class, input length, pretraining leakage) drives the ICL–FT gap more than scale.

---

## Code Repositories (1 cloned)

| Name | URL | Purpose | Location |
|---|---|---|---|
| formallm | github.com/bishwamittra/formallm | Controlled FT-vs-ICL on formal languages (Ghosh 2026); synthetic, contamination-free benchmark generators | `code/formallm/` |

Reference implementations **not** cloned but documented in `code/README.md`: Mosbach's
`uds-lsv/llmft` (fair-comparison harness), Wang's `xdwang0726/ICL_LL`, Yin's
`MikaStars39/ICLvsFinetune`, Pecher's `kinit-sk/L3D-sensitivity-investigation`, Lu's
`UKPLab/on-emergence`, Ruan's `ryoungj/ObsScaling`. The primary experiment runs on HuggingFace
`transformers` + `datasets` (installed in `.venv`).

---

## Resource Gathering Notes

**Search strategy.** Two paper-finder (diligent) queries: (1) the direct ICL-vs-finetuning
comparison; (2) the scaling-laws / emergent-abilities literature. Ranked by relevance (kept
score-3 hits on-topic); resolved Semantic Scholar IDs to arXiv/open-access PDFs. Deep reading
parallelized via a 14-agent workflow producing structured notes (one mislabeled note for
Qiu 2022 was caught and re-read individually).

**Selection criteria.** Directness of the ICL-vs-FT-vs-scale comparison; controlled/fair
methodology; coverage of both "FT overtakes" and "ICL widens" regimes; recency + foundational
anchors (Wei 2022, Mosbach 2023). Quality over quantity.

**Challenges.** Semantic Scholar rate-limiting (429) required backoff retries. Two papers
(a unified-theory note and a learning-dynamics paper) lacked clean arXiv resolutions on first
pass; the theory paper downloaded on retry. HF `datasets` deprecated bare script loaders
(`glue`, `trec`) — switched to namespaced repos (`nyu-mll/glue`); TREC substituted by SUBJ.

**Gaps / workarounds.** No single resource does a clean **single-family, wide-scale,
matched-budget, multi-task** sweep — this is the experiment's opportunity (see below).

---

## Recommendations for Experiment Design

1. **Primary models:** the **Pythia** suite (`EleutherAI/pythia-70m … 6.9b`) — identical
   architecture and training data across sizes, so parameter count is the only varying factor
   (avoids the cross-family confound that weakens Qiu et al.). Optional 2nd family: Qwen-2.5
   (0.5B–7B) for robustness, since Ghosh shows ICL is family-dependent.
2. **Tasks:** the 4 downloaded datasets (SST-2, RTE, AG News, SUBJ). Add an OOD/challenge
   split (e.g., HANS for NLI) to probe the classification-vs-reasoning dichotomy that flips
   the sign of the scaling effect.
3. **Protocol:** fair comparison (Mosbach) — matched data budget k ∈ {16,32,64,128}/class;
   arms = ICL (k-shot), FT (on same k), optionally prompt-tuning and hybrid ICL+FT.
4. **Metrics:** accuracy/F1, mean ± std over ≥3 seeds. **Primary outcome = slope of
   `gap = acc_ICL − acc_FT` vs `log(params)`.** Slope→0 (gap→0) supports the hypothesis;
   the literature predicts the slope's **sign is task-dependent**.
5. **Code to reuse:** `code/formallm/` for a contamination-free secondary check;
   `transformers` `Trainer` for FT; HF model loading for the scale sweep.
6. **Cautions:** hold #examples and prompt format fixed across sizes; watch SST-2/AG News
   pretraining contamination (Pecher); ICL is context-capped (report at matched k).
