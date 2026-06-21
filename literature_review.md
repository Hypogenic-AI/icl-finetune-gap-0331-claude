# Literature Review — Does the ICL–Finetuning Gap Close with Scale?

**Research question.** In-context learning (ICL, few-shot prompting with no weight
updates) and finetuning (FT, gradient updates on task data) are the two dominant ways to
adapt a pretrained language model to a task. This review asks: **as model scale increases,
does the performance gap between ICL and FT shrink toward zero?**

**Headline answer from the literature.** *No, not monotonically — and not in a single
direction.* Scale clearly changes the ICL↔FT relationship, but **which method benefits, and
whether the gap narrows, widens, or reverses, depends primarily on the task type, the data
budget, and the model family — not on parameter count alone.** Three regimes recur:

1. **Standard in-distribution NLP classification:** FT *catches up to and overtakes* ICL as
   scale grows (the gap "closes" and then reverses in FT's favor). — *Mosbach 2023.*
2. **Reasoning / implicit-pattern / OOD-extrapolation tasks:** ICL's advantage is flat or
   *widens* with scale while FT stays flat (the gap does **not** close in FT's favor). —
   *Yin 2024, Anil 2022, Lampinen 2025, Qiu 2022.*
3. **Specification-heavy / knowledge-intensive tasks:** FT scales strongly, ICL does not;
   the gap is closed by *alignment/instruction-tuning coverage*, not by raw scale. —
   *Peng 2023.*

Below: research-area overview, per-paper notes, cross-cutting synthesis, and concrete
recommendations for our experiment.

---

## 1. Research Area Overview

The ICL-vs-FT comparison was historically confounded: early claims that "ICL generalizes
better OOD" compared models of *different sizes* with *different data budgets*. The modern
literature (post-2022) emphasizes **fair comparison** — same model, same examples, same
parameter count — and **scaling curves** that vary the model size while holding the protocol
fixed. Two adjacent literatures inform the question: (a) **scaling laws / emergent
abilities** (how few-shot/ICL capabilities appear with scale), and (b) **parameter-efficient
adaptation** (prompt tuning, LoRA, hybrid ICL+FT), which often scales more favorably than
either pure method. Our review covers all three.

---

## 2. Key Papers

### Tier A — Direct ICL-vs-FT comparisons across model scale

#### A1. Few-shot Fine-tuning vs. In-context Learning: A Fair Comparison and Evaluation
- **Authors / Year:** Mosbach, Pimentel, Ravfogel, Klakow, Elazar — 2023 (ACL Findings), arXiv:2305.16938.
- **Contribution:** The foundational fair-comparison study; controls model, #examples, and #parameters.
- **Methodology:** OPT **125M–30B** (+ Pythia replication); pattern-based FT (PBFT) and vanilla FT vs ICL with 16 demonstrations. In-domain + OOD (challenge) evaluation.
- **Datasets:** MNLI, RTE, and OOD challenge sets (e.g., HANS); GLUE-style NLI.
- **Metrics:** In-domain & OOD accuracy.
- **Scale finding (KEY):** Both improve with scale, but **FT catches up and overtakes ICL.** At 125M–350M, FT generalizes OOD poorly and ICL looks better; FT's OOD generalization improves rapidly with scale; by 6.7B, FT with 16 examples matches 30B ICL; at OPT-30B, **FT significantly outperforms ICL** in- and out-of-domain. FT also keeps improving with more data while ICL is context-length capped.
- **Code:** https://github.com/uds-lsv/llmft ✅ (clean fair-comparison harness — strong protocol reference).
- **Relevance:** The single most important methodological template for our experiment.

#### A2. On the Generalization of LMs from In-context Learning and Finetuning: a Controlled Study
- **Authors / Year:** Lampinen et al. (Google DeepMind) — 2025.
- **Contribution:** Controlled synthetic datasets that isolate task knowledge from pretraining; proposes **augmenting FT data with in-context reasoning traces** to fix FT's narrow generalization.
- **Methodology:** Expose models to controlled factual sets via ICL or FT; test reversals, syllogisms, deductions. Two-point scale comparison (Gemini 1.5 Flash-8B vs Flash).
- **Scale finding (KEY):** **The ICL advantage grows with scale.** For Flash-8B, full-dataset ICL can be *worse* than vanilla FT on some splits (small models are inefficient in-context learners); for the larger Flash, ICL shows its strong generalization advantage. Augmented-FT beats vanilla-FT at **both** sizes.
- **Code:** none found in paper.
- **Relevance:** Direct evidence the gap does *not* close in FT's favor; offers a concrete intervention (reasoning-trace-augmented FT) we could test.

#### A3. Fine-tuning vs. In-context Learning in LLMs: A Formal Language Learning Perspective
- **Authors / Year:** Ghosh, Das, Speicher, Wu, Khan, Garg, Gummadi, Terzi — 2026 (ACL), arXiv:2604.23267.
- **Contribution:** Contamination-free formal-language testbed with a discriminative proficiency test (model assigns higher prob to in-language than out-of-language strings).
- **Methodology:** "Zero-prompting" formal-language learning; matched data budgets; many families (Qwen, Pythia, Llama-2/3, Mistral) across sizes.
- **Scale finding (KEY):** **FT is essentially size-invariant** — converges to near-optimal AUC (>0.99) for *all* models. **ICL varies substantially with size and family** and is **non-monotonic**: larger can help ICL approach FT in some families (Qwen-2.5-7B, Mistral-7B), but within a family bigger isn't always better (Mistral-7B > Mistral-12B; Llama-2-7B > Llama-3.1-8B). Net: scale helps ICL *conditionally*; no clean monotonic gap-closing.
- **Code:** https://github.com/bishwamittra/formallm ✅ (cloned to `code/formallm/`).
- **Relevance:** Cleanest controlled testbed; shows FT side is flat and the *whole* scale story lives on the ICL side.

#### A4. Deeper Insights Without Updates: The Power of In-Context Learning Over Fine-Tuning
- **Authors / Year:** Yin et al. — 2024.
- **Contribution:** On **implicit-pattern** tasks, ICL beats FT despite FT using orders of magnitude more samples; "circuit shift" mechanistic account.
- **Methodology:** 4 custom implicit-pattern tasks (Expression Calculation, Code Reading, Relation Reasoning, Boolean Functions); Qwen1.5 **0.5B→1.8B→7B**, plus Yi-6B, Mistral-7B.
- **Scale finding (KEY):** "Larger model evokes stronger ICL ability (above-linear growth)" while "FT scaling is limited." On most tasks the **ICL–FT gap widens with scale** (e.g., Qwen1.5-7B Relation: FT 78.8% vs ICL 98.0%). Opposite direction to "gap closes." Caveat: special implicit-pattern/shortcut tasks; max 7B.
- **Code:** https://github.com/MikaStars39/ICLvsFinetune ✅
- **Relevance:** Strong counter-evidence; defines a task family where ICL wins more at scale.

#### A5. Investigating the Learning Behaviour of In-context Learning: A Comparison with Supervised Learning
- **Authors / Year:** Wang et al. — 2023.
- **Contribution:** Compares ICL vs supervised learning (SL/FT) on identical data under label perturbations (noise, imbalance).
- **Methodology:** GPT2-Large (774M), GPT2-XL (~1.5B), GPT-J (**6.7B**); 16 demos; classification under corrupted labels.
- **Scale finding (KEY):** **The gap narrows and reverses in ICL's favor as scale grows.** Small models: SL competitive/better; as size increases ICL "gradually attains comparable then superior performance," clearest at GPT-J. ICL is less sensitive to label noise across all sizes. Recommends ICL over SL once model ≥ GPT-J. Caveat: robustness/noisy-label framing.
- **Code:** https://github.com/xdwang0726/ICL_LL ✅
- **Relevance:** A clear example of the gap *closing* (then reversing) with scale — the affirmative case.

#### A6. Evaluating the Impact of Model Scale for Compositional Generalization in Semantic Parsing
- **Authors / Year:** Qiu, Shaw, Pasupat, Shi, Herzig, Pitler, Sha, Toutanova (MIT & Google) — 2022 (EMNLP), arXiv:2205.12253.
- **Contribution:** First systematic FT vs prompt-tuning vs ICL scaling-curve study for OOD compositional generalization.
- **Methodology:** T5 **60M–11B** (FT, prompt-tuning) and PaLM **8B/62B/540B** (ICL with retrieved exemplars); exact-match on OOD compositional splits.
- **Datasets:** COGS, CFQ (+MCD splits), GeoQuery (template/TMCD/length), SMCalFlow-CS.
- **Scale finding (KEY):** **FT: flat/negative scaling** (except CFQ). **ICL: positive scaling but even PaLM-540B trails much smaller FT models** → gap does **not** close over 60M–540B. **Prompt tuning scales more favorably than FT** and can beat it at equal size. Caveat: cross-family (T5 vs PaLM).
- **Code:** none found.
- **Relevance:** Shows scale alone is insufficient; parameter-efficient methods are the promising route.

#### A7. Comparing Specialised Small and General LLMs on Text Classification: 100 Labelled Samples to Break-Even
- **Authors / Year:** Pecher, Srba, Bielikova — 2024.
- **Contribution:** Finds the "break-even" #labels at which a small finetuned model matches a large ICL/prompted model.
- **Methodology:** FT/instruction-tuning (specialised) vs prompting/ICL (general); 8 models **~250M (Flan-T5) → 7B (Mistral/Zephyr) → 13B+ (LLaMA) + GPT-4o-mini**; 8 text-classification tasks.
- **Datasets:** SST-2, MRPC, CoLA, BoolQ (binary); multi-class tasks incl. AG News, TREC-style.
- **Scale finding (KEY):** **Contradicts gap-closing.** Larger general models are **not** consistently better/lower-variance for ICL; smallest Flan-T5 often matches/beats larger models on ICL (e.g., AG News, SST-2). Break-even #labels is **not** consistently smaller for larger general models. ICL-vs-FT gap is governed by **task characteristics** (binary vs multi-class, input length, pretraining leakage) far more than by general-model scale.
- **Code:** https://github.com/kinit-sk/L3D-sensitivity-investigation ✅
- **Relevance:** Cautions against attributing the gap to scale; motivates per-task analysis and variance reporting.

#### A8. Fine-Tuned In-Context Learners for Efficient Adaptation
- **Authors / Year:** Bornschein, Lyle, Li, Rannen-Triki, He, Pascanu (DeepMind) — 2025, arXiv:2512.19879.
- **Contribution:** **ICL+FT** — finetune on k-shot ICL sequences; unifies the two paradigms. Prequential HP selection (no held-out val set).
- **Methodology:** Gemma-2 **2B/9B/27B** (+ Qwen-3 0.6B/1.7B/4B/30B); ICL-Only vs FT-Only vs ICL+FT; sample-efficiency at 3–150 examples; BBH, Wei-2023 NLP suite, Parity-20, FLoRes.
- **Scale finding (KEY):** At every scale, FT-based methods become competitive/beat ICL-Only after 10–100 examples; **ICL+FT dominates at all scales**, and a smaller ICL+FT model beats an ICL-Only model 3× larger (2B ICL+FT > 27B ICL-Only on BBH). The hybrid advantage is **sustained, not shrinking, across 0.6B–30B.**
- **Code:** none found (builds on Gemma codebase + HF Transformers).
- **Relevance:** The hybrid is a strong third arm; suggests the "gap" framing is incomplete without ICL+FT.

### Tier B — Where the gap persists (failure modes)

#### B1. When does In-Context Learning Fall Short and Why? A Study on Specification-Heavy Tasks
- **Authors / Year:** Peng et al. (Tsinghua) — 2023.
- **Methodology:** ICL of GPT-4/ChatGPT/Davinci/FLAN-UL2/Alpaca/Vicuna vs FT scaling on FLAN-T5 (Small–XXL) + FLAN-UL2 **20B**; information-extraction tasks (NER, RE, ED: CoNLL2003, ACE2005, TACRED, DocRED, …).
- **Scale finding (KEY):** **FT scales strongly** (e.g., ACE2005-NER 67.7→89.3 F1; CoNLL2003 73.0→92.5); even GPT-4/ChatGPT ICL stays **far below half** of FT SoTA with **no** consistent scale-driven ICL gain. The gap is **not** a scale problem — it closes via **alignment/instruction-tuning coverage** of these task types, not parameter count.
- **Code:** supplementary only (none public). 
- **Relevance:** Defines a regime where scale does *not* close the gap; points to alignment as the lever.

#### B2. Exploring Length Generalization in Large Language Models
- **Authors / Year:** Anil et al. (Google) — 2022 (NeurIPS), arXiv:2207.04901.
- **Methodology:** LaMDA **244M, 422M, 1B, 64B, 128B**; FT vs few-shot ICL vs scratchpad/CoT on synthetic parity & Boolean variable-assignment (OOD length).
- **Scale finding (KEY):** **FT does not improve length generalization with scale** (flat across 244M–128B); **few-shot in-context scratchpad is the only technique that scales** with size. ICL's advantage **widens** with scale on this OOD skill. Caveat: synthetic algorithmic tasks.
- **Code:** none found.
- **Relevance:** A clean case where scale favors ICL, not FT.

### Tier C — Scaling / emergence context

#### C1. Emergent Abilities of Large Language Models
- **Wei et al. — 2022 (TMLR), arXiv:2206.07682.** Frames both ICL and FT-augmented techniques (instruction tuning, scratchpad, CoT) as *emergent*: useless or harmful below a critical scale, helpful above it. Instruction-FT *hurts* ≤8B and only beats few-shot baseline ~68–100B; CoT only helps >100B. **Finetuning can lower the emergence threshold** (Sanh et al. 11B; InstructGPT 1.3B), so FT can retain an advantage at smaller scales where ICL hasn't emerged. *No code (this paper).*

#### C2. Are Emergent Abilities in LLMs just In-Context Learning?
- **Lu et al. — 2023.** Argues instruction-tuning is functionally ≈ implicit ICL, holding **across scale**: a 770M instruction-tuned Flan-T5 solves essentially the same task set as a 6.7B model using explicit ICL, overlapping with >200× larger GPT-3 models. Abilities scale **smoothly**, not discontinuously. Implies the ICL-vs-instruction-tuning gap is small at *all* scales. **Code:** https://github.com/UKPLab/on-emergence ✅

#### C3. Observational Scaling Laws and the Predictability of LM Performance
- **Ruan, Liu, Hashimoto — 2024 (NeurIPS), arXiv:2405.10938.** Builds scaling laws from ~100 public models via PCA on benchmark scores; predicts how capabilities scale **without training**. Explicitly **does not** evaluate finetuning (named as future work); focuses on few-shot/prompting (CoT scales more than self-consistency). **Code:** https://github.com/ryoungj/ObsScaling ✅ — *methodology* for analyzing scale trends cheaply.

#### C4. Predicting Emergent Capabilities by Finetuning
- **Snell, Levine et al. — 2024, arXiv:2411.16035.** Defines scale as *pretraining loss*; OpenLLaMA **3B/7B/13B** checkpoints. Finetuning shifts the *emergence point* to weaker models than few-shot; the **shift magnitude is roughly constant across sizes** (a stable offset, not closing with scale) and grows with more FT data. FT maintains a persistent earlier-emergence advantage over ICL in-range. *No dedicated repo.*

---

## 3. Cross-Cutting Synthesis

**Common methodologies.**
- *Fair comparison* (match model, #examples, #parameters) — Mosbach, Ghosh, Wang, Bornschein.
- *Scaling curves* across a model family at fixed protocol — Qiu, Yin, Anil, Peng, Snell.
- *Controlled/synthetic, contamination-free tasks* — Lampinen, Ghosh, Anil, Yin.
- *Observational scaling* (no training) — Ruan.

**What determines whether the gap closes with scale?**
| Factor | Effect |
|---|---|
| **Task type** | In-distribution classification → FT overtakes ICL at scale (Mosbach). Reasoning/implicit-pattern/OOD → ICL advantage flat/widens (Yin, Anil, Lampinen, Qiu). Spec-heavy/IE → FT wins, scale doesn't help ICL (Peng). |
| **Data budget** | ICL is context-capped; FT keeps improving with more data and overtakes given enough (Mosbach, Bornschein). The gap's sign flips with #examples. |
| **Model family** | ICL is highly family-dependent and non-monotonic; FT is comparatively size-invariant (Ghosh, Pecher). |
| **Alignment / instruction-tuning** | Closes the gap on spec-heavy tasks more than scale does (Peng); blurs ICL vs FT (Lu, Wei). |
| **Adaptation method** | Prompt-tuning (Qiu) and hybrid ICL+FT (Bornschein) scale more favorably than either pure method. |

**Standard baselines** used across this literature: vanilla FT, pattern-based FT (PBFT),
k-shot ICL (with/without retrieval), prompt tuning, instruction tuning, and zero-shot.
Hybrid ICL+FT is the emerging strong baseline.

**Evaluation metrics:** accuracy / F1 (in-domain **and** OOD challenge sets); exact-match
for parsing; AUC / discriminative proficiency for formal languages; **variance across seeds
and demonstration samples is essential** (ICL has high variance — Mosbach, Pecher).

**Datasets common in the literature:** GLUE/SuperGLUE (SST-2, RTE, MNLI, MRPC, CoLA, BoolQ),
AG News, HANS (OOD NLI), compositional-parsing sets (COGS, CFQ, GeoQuery), BIG-Bench-Hard,
synthetic formal-language / parity tasks, IE benchmarks (CoNLL2003, TACRED).

**Gaps & opportunities.**
1. Most "fair" scale studies use **one model family** and a **narrow size range** (often
   ≤7B). A **single-family, wide scale sweep with identical training data** (e.g., the
   **Pythia** suite, 70M–12B) measuring ICL and FT on the *same* tasks is still under-done.
2. The **sign** of the scaling effect is task-dependent but there is **no unified taxonomy**
   predicting it a priori. A controlled multi-task sweep could map *which task properties*
   drive gap-closing vs gap-widening.
3. **Cross-family confounds** (e.g., Qiu's T5-FT vs PaLM-ICL) weaken many conclusions;
   same-checkpoint comparisons are cleaner.
4. **Hybrid ICL+FT** and reasoning-trace-augmented FT are rarely included as baselines.

---

## 4. Recommendations for Our Experiment

**Hypothesis to test:** the ICL–FT accuracy gap shrinks toward zero as model parameters
increase — tested cleanly within a single model family.

- **Recommended model sweep:** the **Pythia** suite (`EleutherAI/pythia-70m, 160m, 410m, 1b,
  1.4b, 2.8b, 6.9b`) — identical architecture and training data across sizes, so scale is the
  only varying factor (avoids the cross-family confound that weakens Qiu et al.). Optionally
  add Qwen-2.5 (0.5B–7B) as a second family for robustness (Ghosh shows family-dependence).
- **Recommended tasks (already downloaded, `datasets/`):** SST-2 (binary sentiment), RTE
  (binary NLI), AG News (4-class topic), SUBJ (binary subjectivity). This mixes binary vs
  multi-class — a factor Pecher shows matters. Consider adding an **OOD/challenge** split
  (e.g., HANS for NLI) to probe the reasoning-vs-classification dichotomy that drives the
  sign of the effect.
- **Recommended protocol (fair comparison, per Mosbach):** for each (model size, task),
  subsample a **matched data budget** (e.g., k = 16/32/64/128 examples per class). Run:
  (1) **ICL** = k-shot prompting; (2) **FT** = finetune on the same k examples;
  (3) optional **prompt-tuning** and **ICL+FT** hybrid arms. Evaluate on the held-out
  validation/test split.
- **Recommended metrics:** accuracy (and F1 for class imbalance), reported as **mean ± std
  over ≥3 seeds** (ICL demonstration sampling and FT init both have high variance).
  Plot accuracy **and the ICL−FT gap** as a function of model size (log-x scale).
- **Primary outcome:** the slope of `gap = acc_ICL − acc_FT` vs `log(params)`. Slope → 0
  (and gap → 0) supports the hypothesis; the literature predicts the slope's **sign will
  depend on task** (negative/FT-favoring for in-distribution classification; flat or
  ICL-favoring for reasoning/OOD).
- **Methodological cautions:** (a) hold #examples and prompt format fixed across sizes;
  (b) watch for **pretraining contamination** of SST-2/AG News (Pecher) — a contamination-free
  formal-language or synthetic task (à la Ghosh/Lampinen, code in `code/formallm/`) is a
  valuable secondary check; (c) ICL is context-length-capped — report at matched k, and note
  when FT's data-scaling would let it pull ahead.

**Bottom line for the writer/experimenter:** the cleanest novel contribution is a
**single-family (Pythia) wide scale sweep, matched-budget, multi-task** measurement of the
ICL−FT gap, explicitly testing whether the *sign and slope* of the gap-vs-scale curve flips
between in-distribution classification and reasoning/OOD tasks — directly adjudicating the
conflicting claims of Mosbach (FT overtakes) vs Yin/Anil/Wang (ICL widens/closes).
