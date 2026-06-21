# Planning — Does the ICL–Finetuning Gap Close with Scale?

## Motivation & Novelty Assessment

### Why This Research Matters
Practitioners constantly choose between two ways to adapt a pretrained LM to a task:
**in-context learning (ICL)** — put examples in the prompt, no weight updates — and
**finetuning (FT)** — update weights on task data. The choice has large cost, latency,
and accuracy consequences. A widely-held intuition is that *as models get bigger, ICL
becomes "good enough" and the FT advantage disappears* (the gap closes). If true, it
justifies skipping FT for large models; if false, it warns against over-trusting prompting.
Resolving this directly informs adaptation strategy for anyone deploying LLMs.

### Gap in Existing Work
The literature (see `literature_review.md`) is **contradictory and confounded**:
- Mosbach (2023): FT *overtakes* ICL as scale grows (gap closes then reverses, FT-favoring).
- Yin (2024), Anil (2022), Lampinen (2025): on reasoning/implicit-pattern/OOD tasks the
  ICL advantage is flat or *widens* with scale.
- Wang (2023): gap closes/reverses in *ICL's* favor.
- Pecher (2024): the gap is governed by *task type*, not general-model scale.

Crucially, most "fair" studies use **one model family over a narrow size range** (often
≤7B) or **mix families** (Qiu: T5-FT vs PaLM-ICL), confounding scale with architecture and
training data. **No study cleanly runs a single-family, wide-scale, matched-budget,
multi-task sweep measuring the *sign and slope* of the ICL−FT gap vs scale.**

### Our Novel Contribution
A controlled scale sweep over the **Pythia suite (70M → 6.9B, ~100× range)** — identical
architecture and identical training data (the Pile) across all sizes, so **parameter count
is the only varying factor**. On a matched data budget and identical prompt format, we
measure the **ICL − FT accuracy gap** on four tasks chosen to span the task-type axis the
literature flags as decisive, and we estimate the **slope of gap vs log(params)**. This
directly adjudicates the conflicting Mosbach-vs-Yin/Wang claims under one clean protocol.

### Experiment Justification
- **E1 — Pythia scale sweep, matched budget (primary).** For each (size, task, seed) compare
  k-shot ICL vs pattern-based FT (PBFT) on the *same* k examples, identical prompt/verbalizer
  and identical scoring. Needed to estimate the gap-vs-scale slope cleanly. This is the core
  test of the hypothesis.
- **E2 — Task-type contrast.** Tasks span standard in-distribution classification (SST-2
  sentiment, AG News topic, SUBJ subjectivity) vs NLI/reasoning (RTE). Needed to test the
  literature's central claim that the *sign* of the slope depends on task type.
- **E3 — Data-budget arm (FT-large).** Re-run FT at a larger budget (256 ex) while ICL stays
  context-capped. Needed because Mosbach shows the gap's sign flips with #examples; isolates
  budget from scale.
- **E4 — Multi-seed variance.** ≥3 seeds (ICL demo sampling + FT init/order). Needed because
  ICL has notoriously high variance (Mosbach, Pecher); point estimates are unreliable.

---

## Research Question
As single-family model scale increases from 70M to 6.9B parameters, does the accuracy gap
between in-context learning and finetuning shrink toward zero — and does the *sign* of any
trend depend on task type (in-distribution classification vs NLI/reasoning)?

## Hypothesis Decomposition
- **H1 (gap-closes):** `gap(s) = acc_ICL(s) − acc_FT(s)` → 0 as size `s` grows; i.e. the
  slope of |gap| vs log(params) is negative.
- **H2 (sign is task-dependent):** the slope of `gap` vs log(params) is **negative
  (FT-favoring)** for in-distribution classification but **flat/positive (ICL-favoring)** for
  NLI/reasoning.
- **H3 (budget flips sign):** at a larger FT budget, FT pulls further ahead (gap more
  negative) independent of scale.

Independent variable: log model size (7 levels). Moderators: task type, data budget.
Dependent variable: accuracy (and the ICL−FT gap).

## Proposed Methodology

### Approach
Single model family (Pythia), one fair protocol. Both ICL and FT use **identical
pattern-based prompts and identical scoring**: a label is chosen by argmax over the LM's
length-normalized log-probability of each class verbalizer given the prompt. This makes ICL
and FT differ in exactly one thing — demonstrations-in-context vs weights-updated — which is
the cleanest possible operationalization of "the gap." FT = **pattern-based finetuning
(PBFT)**: train the causal LM to emit the verbalizer token(s) after the zero-shot pattern.

### Experimental Steps
1. **Data prep:** load 4 datasets; build balanced support sets (k/class) and a fixed,
   class-balanced evaluation subset per task (held-out val/test with real labels). Rationale:
   fixed eval set → comparable across all 84 cells; balanced → accuracy is interpretable.
2. **Templates & verbalizers:** one pattern per task (below). Rationale: hold prompt format
   constant across sizes and arms (Mosbach caution).
3. **ICL arm:** prepend k demonstrations (balanced, seed-shuffled) to the query; score.
4. **FT-matched arm:** full finetune (PBFT) on the same k examples; score zero-shot.
5. **FT-large arm:** full finetune (PBFT) on 256 examples; score zero-shot.
6. **Sweep:** 7 sizes × 4 tasks × 3 seeds × {ICL, FT-matched, FT-large}. Save per-cell
   accuracy/F1.
7. **Analysis:** per task, regress gap on log10(params); report slope, CI, and the
   classification-vs-NLI contrast.

### Models (Pythia, deduped)
`pythia-70m, 160m, 410m, 1b, 1.4b, 2.8b, 6.9b`. bf16. Full FT with AdamW; 6.9B uses 8-bit
AdamW / gradient checkpointing if needed (documented). Single A6000 per run.

### Tasks, templates, verbalizers
- **SST-2** (binary sentiment, in-dist): `Review: {s}\nSentiment:` → ` negative`/` positive`.
- **SUBJ** (binary subjectivity, in-dist): `Input: {s}\nType:` → ` objective`/` subjective`.
- **AG News** (4-class topic, in-dist): `Article: {s}\nTopic:` → ` World`/` Sports`/` Business`/` Technology`.
- **RTE** (binary NLI/entailment, reasoning): `{s1}\nQuestion: {s2} True or False?\nAnswer:` → ` True`(entailment)/` False`(not_entailment).

Multi-token verbalizers are scored by summed token log-prob, length-normalized.

### Budgets
- ICL shots (balanced): binary tasks 16-shot (8/class); AG News 8-shot (2/class) to fit the
  2048-token context. FT-matched uses the **same** examples. FT-large = 256 examples.

### Baselines
- **Majority-class** and **random** (lower bounds), computed analytically per task.
- ICL and FT are compared head-to-head (each is the other's baseline). FT-large probes the
  data-budget axis.

### Evaluation Metrics
- **Accuracy** (primary; balanced eval set) and **macro-F1** (robustness to imbalance).
- **Primary outcome:** OLS slope of `gap = acc_ICL − acc_FT` vs `log10(params)`, per task,
  with 95% CI. Slope ≈ 0 and gap ≈ 0 ⇒ H1; sign pattern across tasks ⇒ H2.

### Statistical Analysis Plan
- Mean ± std over 3 seeds per cell. Eval set n≈300–400 → Wilson CIs on accuracy.
- Slope via OLS on (log10 params, gap) with 7 points × 3 seeds; report slope, p-value, R².
- Welch t-test ICL vs FT at the largest size per task; Cohen's d effect size.
- Classification-vs-NLI contrast: compare slopes across task groups.
- Significance level α = 0.05; note multiple comparisons (4 tasks) → report raw + Holm note.

## Expected Outcomes
Per literature: for SST-2/SUBJ/AG News (in-dist classification) FT catches up/overtakes →
**negative** gap slope (gap closes then reverses, FT-favoring). For RTE (NLI) the gap is
flat or ICL-favoring → **non-negative** slope. Net: the gap does *not* uniformly close;
its sign is task-dependent. A clean null (slope ≈ 0 everywhere, gap ≈ 0) would support the
naive "gap closes with scale" hypothesis.

## Timeline and Milestones
- Plan + code: ~45 min. Data/EDA: ~15 min. Sweep (parallel over GPUs): ~60–90 min.
  Analysis + figures: ~30 min. Report: ~30 min. Buffer 25%.

## Potential Challenges
- **6.9B full-FT memory** → 8-bit AdamW + grad checkpointing; fall back to LoRA only if OOM
  (documented; would be noted as a method change for that point).
- **Context overflow** for ICL on AG News → cap shots, truncate inputs, document.
- **ICL variance** → 3 seeds, report std.
- **Pretraining contamination** of SST-2/AG News (Pecher) → acknowledge; RTE/SUBJ less
  saturated; trends across sizes still valid within-family.
- **Tokenizer verbalizer length** → length-normalized multi-token scoring.

## Success Criteria
- A complete gap-vs-scale curve for all 7 sizes × 4 tasks × 3 seeds, with slope estimates +
  CIs, figures, and a clear, statistically-supported answer to H1/H2/H3 — regardless of
  whether the hypothesis is confirmed or refuted. Negative/ambiguous results reported honestly.
