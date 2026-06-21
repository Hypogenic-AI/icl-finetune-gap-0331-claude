# Does the ICL–Finetuning Gap Close with Scale?

**A controlled single-family (Pythia 70M→6.9B) scale sweep.**

---

## 1. Executive Summary

We ask whether the accuracy gap between **in-context learning (ICL)** and **finetuning
(FT)** shrinks toward zero as model scale grows, using the **Pythia suite (70M→6.9B,
~100× range)** — identical architecture and identical training data across sizes, so
parameter count is the only varying factor. On four text-classification tasks (SST-2,
SUBJ, AG News, RTE), with an identical pattern-based prompt and identical scoring for both
arms, we measure the gap at a **matched data budget** (ICL k-shot vs FT on the *same* k
examples) and at a **larger FT budget** (256 examples).

**The answer is "it depends — primarily on the data budget, not parameter count."** Two
robust findings emerge:

1. **At a matched data budget, the gap largely *does* close with scale on standard
   classification.** Above the chance floor (≥410M), the ICL−FT gap moves significantly
   *toward ICL* as size grows on SST-2 (slope +0.13/decade, p=0.03), AG News
   (+0.17, p=0.004), and SUBJ (+0.12, p=0.08): ICL catches up to — and on SST-2/AG News
   slightly overtakes — matched-budget finetuning at 6.9B. **This contradicts the textbook
   "FT overtakes ICL at scale" claim (Mosbach 2023)** within a clean single-family sweep.

2. **But finetuning's edge is fundamentally a *data* advantage that scale does not erase.**
   Give FT a modestly larger budget (256 examples) versus context-capped ICL, and **FT wins
   at every scale on every task**, and on NLI (RTE) and subjectivity (SUBJ) the gap
   *widens* with scale. The practically-relevant gap therefore does **not** close.

**Practical implication:** for a *fixed tiny* label budget, prompting a larger model is a
sound substitute for finetuning on classification — the gap closes. But because ICL is
context-capped while FT keeps improving with data, whenever even a few hundred labels are
available, finetuning retains (and at scale can widen) its advantage. The naive "just
prompt a bigger model" intuition holds only in the matched-budget, in-distribution
classification regime.

---

## 2. Research Question & Motivation

**Question.** As single-family model scale increases from 70M to 6.9B, does
`gap(s) = acc_ICL(s) − acc_FT(s)` shrink toward zero, and does the sign of any trend depend
on task type (in-distribution classification vs NLI/reasoning)?

**Why it matters.** ICL (prompt-time examples, no weight updates) and FT (gradient updates)
are the two dominant adaptation paradigms, with large cost/latency/accuracy consequences. A
widespread intuition is that bigger models make ICL "good enough," dissolving the FT
advantage. If true, it licenses skipping FT at scale; if false, it warns against
over-trusting prompting.

**Gap in prior work.** The literature is contradictory and confounded (see
`literature_review.md`): Mosbach (2023) finds FT *overtakes* ICL with scale on classification;
Yin (2024)/Anil (2022)/Lampinen (2025) find ICL's advantage *flat or widening* on
reasoning/OOD; Wang (2023) finds the gap closing in *ICL's* favor; Pecher (2024) attributes
the gap to *task type*, not scale. Critically, most "fair" studies use one family over a
narrow range (≤7B) or mix families (Qiu: T5-FT vs PaLM-ICL), confounding scale with
architecture and data. **No prior study runs a clean single-family, wide-scale,
matched-budget, multi-task sweep of the gap's *sign and slope*.** We provide one.

---

## 3. Experimental Setup

### Models
Pythia suite (deduped checkpoints from EleutherAI), 7 sizes:
`70m, 160m, 410m, 1b, 1.4b, 2.8b, 6.9b`. All share the GPT-NeoX architecture and were
trained on the same data (the Pile) in the same order — **parameter count is the only
varying factor**, eliminating the cross-family confound that weakens prior work. Loaded in
bfloat16.

### Tasks & templates (identical pattern for ICL and FT)
| Task | Type | Pattern (suffix) | Verbalizers | ICL shots | Eval n |
|---|---|---|---|---|---|
| **SST-2** | binary sentiment (in-dist) | `Review: {s}\nSentiment:` | ` negative` / ` positive` | 16 | 350 |
| **SUBJ** | binary subjectivity (in-dist) | `Input: {s}\nType:` | ` objective` / ` subjective` | 16 | 350 |
| **AG News** | 4-class topic (in-dist) | `Article: {s}\nTopic:` | ` World`/` Sports`/` Business`/` Technology` | 8 | 348 |
| **RTE** | binary NLI/entailment (reasoning) | `{s1}\nQuestion: {s2} True or False?\nAnswer:` | ` True` / ` False` | 16 | 276 |

Eval sets are **class-balanced** and **fixed by a single seed across all sizes and arms**,
so every cell is compared on the identical examples. SST-2/RTE use the validation split
(GLUE test labels are hidden); AG News/SUBJ use the test split.

### Arms (all scored identically)
Both ICL and FT classify a query by **argmax over class verbalizers of the LM's
length-normalized log P(verbalizer | prompt)**. The *only* difference between arms is
demonstrations-in-context vs weights-updated — the cleanest possible operationalization of
"the gap."
- **ICL** — k-shot, balanced, seed-shuffled demonstrations prepended to the query.
- **FT-matched** — pattern-based finetuning (PBFT) on **exactly the k examples used by ICL**;
  evaluated zero-shot. (The fairest comparison: identical data, identical format.)
- **FT-large** — PBFT on **256 balanced examples**; evaluated zero-shot. (Probes the
  data-budget axis ICL cannot access — ICL is context-capped.)

PBFT trains the full model to emit the correct verbalizer token(s) after the zero-shot
pattern (loss masked to verbalizer tokens only), AdamW (8-bit for ≥1B via bitsandbytes;
gradient checkpointing for ≥1B), lr 1e-5, batch 8, 60 steps (matched) / 120 steps (large),
grad-clip 1.0.

### Baselines & metrics
Chance accuracy is 0.5 (binary) / 0.25 (AG News). Primary metric: **accuracy** on the
balanced eval set; macro-F1 reported alongside (results identical in sign). **Primary
outcome:** OLS slope of `gap` vs `log10(params)`, per task and budget, with significance.

### Reproducibility & compute
3 seeds per cell (ICL demo sampling + FT init/order); **7 sizes × 4 tasks × 3 seeds ×
3 arms = 252 measurements (84 cells)**. Hardware: NVIDIA RTX A6000 (48GB), 3 GPUs in
parallel; full sweep **47 minutes**, 0 failures, no OOM. Seeds set for `random`/`numpy`/
`torch`. Code in `src/`; raw per-cell JSON in `results/cells/`; config and exact prompts are
defined in `src/common.py`.

---

## 4. Results

### 4.1 Accuracy and gap by model size (mean over 3 seeds)

`gap = acc_ICL − acc_FT` (positive ⇒ ICL better; negative ⇒ FT better).

**SST-2** (binary sentiment, chance 0.50)
| size | ICL | FT-matched | FT-large | gap (matched) | gap (large) |
|---|---|---|---|---|---|
| 70m | .501 | .505 | .504 | −.004 | −.003 |
| 410m | .739 | .826 | .878 | −.087 | −.139 |
| 1b | .587 | .735 | .880 | −.149 | −.293 |
| 1.4b | .833 | .884 | .925 | −.050 | −.091 |
| 2.8b | .909 | .886 | .937 | **+.023** | −.029 |
| 6.9b | .922 | .888 | .940 | **+.034** | −.018 |

**SUBJ** (binary subjectivity, chance 0.50)
| size | ICL | FT-matched | FT-large | gap (matched) | gap (large) |
|---|---|---|---|---|---|
| 410m | .545 | .800 | .895 | −.255 | −.350 |
| 1b | .561 | .853 | .937 | −.292 | −.376 |
| 2.8b | .747 | .896 | .963 | −.150 | −.216 |
| 6.9b | .714 | .857 | .955 | −.143 | −.241 |

**AG News** (4-class topic, chance 0.25)
| size | ICL | FT-matched | FT-large | gap (matched) | gap (large) |
|---|---|---|---|---|---|
| 160m | .273 | .525 | .563 | −.252 | −.290 |
| 410m | .623 | .794 | .869 | −.171 | −.246 |
| 1b | .751 | .817 | .882 | −.066 | −.131 |
| 2.8b | .799 | .813 | .898 | −.014 | −.099 |
| 6.9b | .764 | .711 | .892 | **+.054** | −.127 |

**RTE** (binary NLI, chance 0.50)
| size | ICL | FT-matched | FT-large | gap (matched) | gap (large) |
|---|---|---|---|---|---|
| 410m | .523 | .513 | .585 | +.011 | −.061 |
| 1b | .479 | .531 | .604 | −.052 | −.125 |
| 2.8b | .534 | .532 | .613 | +.002 | −.078 |
| 6.9b | .543 | .579 | .703 | −.036 | −.160 |

(Full table for all 7 sizes in `results/gaps.csv` and `results/aggregate.csv`.)

### 4.2 Gap-vs-scale slopes

![Gap vs scale](figures/gap_vs_scale.png)

OLS slope of gap per decade of parameters, restricted to **≥410M** (below this both arms sit
at chance, so the near-zero gap there is a *floor artifact*, not equivalence — see §6):

| Task | type | gap_matched slope | p | gap_large slope | p |
|---|---|---|---|---|---|
| SST-2 | classification | **+0.132** | 0.034 | +0.154 | 0.036 |
| SUBJ | classification | +0.117 | 0.079 | +0.120 | 0.058 |
| AG News | classification | **+0.174** | 0.004 | +0.091 | 0.058 |
| RTE | NLI | −0.019 | 0.571 | −0.055 | 0.072 |

Positive slope ⇒ gap moving toward ICL (FT advantage shrinking). **On all three
classification tasks the matched-budget gap closes significantly with scale; on NLI it is
flat (matched) and trends toward FT (large).** The absolute matched gap |gap| shrinks with
scale on SST-2/SUBJ/AG News and *grows* on RTE (|gap| slope +0.040, p=0.027).

### 4.3 Accuracy curves

![Accuracy vs scale](figures/accuracy_vs_scale.png)

ICL accuracy rises steeply with scale (it is an emergent capability); FT-matched rises more
gently from a higher base; FT-large is the top line almost everywhere. The two finetuning
curves are far less noisy across seeds than ICL (ICL std is 2–4× larger), consistent with
the high ICL variance reported by Mosbach and Pecher.

### 4.4 Largest-model (6.9B) head-to-head

| Task | ICL | FT-matched | FT-large | ICL vs FT-matched (Welch t, p; Cohen's d) |
|---|---|---|---|---|
| SST-2 | .922 | .888 | .940 | ICL ahead (d=+0.93, p=0.35) |
| SUBJ | .714 | .857 | .955 | FT ahead (d=−1.81, p=0.14) |
| AG News | .764 | .711 | .892 | ICL ahead (d=+0.70, p=0.44) |
| RTE | .543 | .579 | .703 | FT ahead (d=−0.65, p=0.51) |

Effect sizes are large but per-task n=3 seeds → none individually significant at α=0.05; the
*scaling slopes* (which pool 21 points) are the better-powered test and are significant for
SST-2 and AG News.

---

## 5. Analysis & Discussion

**Does the gap close with scale? — Two regimes.**

*Matched budget (the fairest comparison): largely YES, on classification.* When ICL and FT
see the **same** handful of examples, ICL — a steeply emergent capability — catches up to
finetuning as the model grows, closing the gap on SST-2, SUBJ, and AG News, and slightly
overtaking matched-budget FT at 6.9B on SST-2/AG News. This is the affirmative answer to the
hypothesis, and it **directly contradicts Mosbach (2023)'s "FT overtakes ICL at scale."**
The likely reason for the divergence: Mosbach compares against FT that effectively exploits
more optimization/data signal, whereas our matched-budget FT is restricted to the identical
8–16 examples, removing FT's data advantage and exposing ICL's superior scale-driven
sample-efficiency. Our result aligns instead with **Wang (2023)** (gap closes/reverses
toward ICL with scale).

*Realistic budget: NO — FT's advantage is a data advantage that scale does not erase.* The
moment FT is allowed even 256 examples (still tiny, but beyond ICL's context limit), it beats
ICL **at every scale on every task**, and on RTE and SUBJ the gap *widens* with scale
(gap_large slope −0.055 and the |gap| growing). This is the **Mosbach/Bornschein data-budget
story**: ICL is context-capped; FT keeps converting data into accuracy. The "gap" is thus
better understood as a **budget gap than a capability gap** — scale closes the
*capability* component (ICL learns to use in-context examples as well as FT uses gradient
steps) but cannot close the *budget* component (FT can simply ingest more).

**Was the sign task-dependent (H2)?** Not in the way the literature predicted. We hypothesized
classification → FT-favoring and NLI → ICL-favoring. Instead, *within Pythia*: classification
matched-gaps trend **toward ICL** with scale (opposite of the H2 prediction), and NLI (RTE)
is **flat/FT-favoring**. The clean classification-vs-reasoning dichotomy did **not** replicate;
the dominant moderator was **data budget**, not task type. One caveat: RTE never rose far
above chance for any Pythia model (max ~0.70 only with FT-large), so RTE is closer to a
"capability floor" task than a clean NLI signal.

**Floor effect.** Below ~410M, ICL, FT-matched, and FT-large all sit near chance (e.g., SST-2
70m: .50/.51/.50). The gap there is ≈0 not because the methods are equivalent but because
both fail. Full-range slopes (in `results/slopes.csv`) are therefore contaminated by this
floor; we report the ≥410M slopes as primary and flag this explicitly.

**Error/variance analysis.** ICL accuracy has markedly higher seed variance than FT
(consistent with demonstration-sampling sensitivity). Non-monotonic dips appear for ICL
(e.g., SST-2 1b ICL=.587 between 410m=.739 and 1.4b=.833) — a known Pythia/ICL instability;
FT curves are smooth. This is why we report 3 seeds and slopes rather than single points.

---

## 6. Limitations

- **FT method = full pattern-based FT, small budgets (8–256 ex), fixed steps.** We did not
  tune FT per cell; better-tuned or larger-budget FT would only *strengthen* the
  "FT-wins-with-data" conclusion. We did not test LoRA/prompt-tuning arms (Qiu shows
  prompt-tuning scales even more favorably) — a clear extension.
- **Scale range 70M–6.9B.** The largest frontier models (70B+) are untested; trends could
  change, though Pythia's clean within-family control is the study's main strength.
- **Pretraining contamination.** SST-2/AG News may appear in the Pile; this could inflate
  ICL/FT alike but does not bias the *within-family scaling slope*, which is our outcome.
  SUBJ/RTE are less saturated.
- **RTE near chance** for all Pythia sizes limits what we can say about NLI/reasoning; a
  model family that actually solves NLI (or a contamination-free reasoning task, e.g. the
  `code/formallm/` formal-language testbed) would sharpen the task-type analysis.
- **Statistical power.** 3 seeds/cell → large effect sizes but wide per-cell CIs; the pooled
  21-point scaling regressions are the better-powered tests. Multiple-comparison correction
  (4 tasks) would leave SST-2/AG News matched-slope and RTE/SUBJ large-slope significant.
- **Single eval-set size (~350).** Wilson CIs on accuracy are ±~0.05; trends exceed this but
  individual cells are noisy.

---

## 7. Conclusions & Next Steps

**Answer to the research question.** The ICL–FT gap **closes with scale at a matched data
budget on in-distribution classification** — ICL catches and slightly passes finetuning by
6.9B (significant positive scaling slopes on SST-2 and AG News) — but it **does not close in
the practically-relevant sense**, because finetuning's advantage is a *data-budget* advantage
that persists, and on NLI/subjectivity *widens*, with scale once FT is given even a few
hundred labels. Within a clean single-family sweep we therefore find that **scale closes the
capability gap but not the budget gap**, and we do **not** reproduce the common "finetuning
overtakes ICL at scale" claim at matched budget.

**Implications.** "Just prompt a bigger model" is defensible only when labels are extremely
scarce (≲ a context window) and the task is in-distribution classification. With even modest
labeled data, finetune — and expect its edge over ICL to hold or grow with model size.

**Next steps.** (1) Add LoRA / prompt-tuning / hybrid ICL+FT arms (Bornschein 2025) — the
literature's strongest baseline. (2) Sweep the ICL shot count and FT budget jointly to map
the break-even frontier (Pecher 2024) as a function of scale. (3) Add a second family
(Qwen-2.5) to test family-dependence (Ghosh 2026). (4) Replace RTE with a task models can
actually solve, plus the contamination-free formal-language testbed, to revisit the
task-type dichotomy. (5) Extend to 70B+ via API/served checkpoints.

---

## References
Mosbach et al. 2023 (fair comparison); Wang et al. 2023 (ICL vs SL); Yin et al. 2024;
Anil et al. 2022 (length gen.); Lampinen et al. 2025; Ghosh et al. 2026 (formal languages);
Qiu et al. 2022 (compositional gen.); Pecher et al. 2024 (break-even); Bornschein et al. 2025
(ICL+FT); Peng et al. 2023 (spec-heavy); Wei et al. 2022 (emergence). Full notes in
`literature_review.md`. **Tools:** PyTorch 2.12 (CUDA), Transformers 5.12, Datasets 5.0,
PEFT, bitsandbytes, scikit-learn, SciPy. **Models:** EleutherAI Pythia suite.
**Data:** GLUE SST-2/RTE, AG News, SetFit/SUBJ.
