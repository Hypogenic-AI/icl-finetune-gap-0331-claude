# Downloaded Papers

15 papers gathered for **"Does the ICL-finetuning gap close with scale?"**, found via the
paper-finder service (diligent mode) over two queries: the direct ICL-vs-finetuning
comparison, and the scaling-laws / emergent-abilities literature. Detailed structured notes
for each are in `../literature_review.md`.

Tiers: **[CORE]** = directly compares ICL and finetuning, often across model sizes;
**[SCALE]** = scaling laws / emergent abilities context; **[SUPPORT]** = failure-mode and
mechanism studies.

1. **[CORE] Few-shot Fine-tuning vs. In-context Learning: A Fair Comparison and Evaluation** — `mosbach2023_fewshot_ft_vs_icl_fair_comparison.pdf`
   - Mosbach, Pimentel, Ravfogel, Klakow, Elazar — 2023 (ACL Findings), arXiv:2305.16938, 202 citations
   - Controls model, #examples, and #parameters (**125M–30B**, OPT). Finds FT and ICL
     generalize *similarly* out-of-domain; both depend on model size and #examples. The
     foundational fair-comparison protocol. Code: github.com/uds-lsv/llmft.

2. **[CORE] On the generalization of language models from in-context learning and finetuning: a controlled study** — `lampinen2025_icl_vs_finetuning_generalization_controlled.pdf`
   - Lampinen et al. (DeepMind) — 2025, 47 citations
   - Synthetic datasets isolating knowledge from pretraining. In data-matched settings ICL
     generalizes *more flexibly* than FT (e.g. reversals/deductions). Proposes adding
     in-context reasoning traces to finetuning data to close the gap.

3. **[CORE] Fine-tuning vs. In-context Learning in LLMs: A Formal Language Learning Perspective** — `ghosh2026_ft_vs_icl_formal_language.pdf`
   - Ghosh et al. — 2026 (ACL), arXiv:2604.23267
   - Controlled formal-language testbed. FT > ICL in-distribution; equal out-of-distribution.
     **ICL varies substantially with model size/family; FT does not.** Code: github.com/bishwamittra/formallm (cloned in `code/`).

4. **[CORE] Deeper Insights Without Updates: The Power of In-Context Learning Over Fine-Tuning** — `yin2024_deeper_insights_icl_over_finetuning.pdf`
   - Yin et al. — 2024, 20 citations
   - On tasks with *implicit patterns*, ICL beats FT across **0.5B–7B**, despite FT using far
     more samples. Proposes "circuit shift" mechanistic explanation.

5. **[CORE] Evaluating the Impact of Model Scale for Compositional Generalization in Semantic Parsing** — `qiu2022_model_scale_compositional_generalization.pdf`
   - Qiu et al. (Google) — 2022 (EMNLP), 60 citations
   - Scaling curves for FT (≤11B) vs ICL (≤540B) vs prompt-tuning on OOD compositional
     generalization. **FT: flat/negative scaling; ICL: positive scaling but still below
     smaller FT models; prompt-tuning best.** Directly about scale curves.

6. **[CORE] Investigating the Learning Behaviour of In-context Learning: A Comparison with Supervised Learning** — `wang2023_icl_vs_supervised_learning_behaviour.pdf`
   - Wang et al. — 2023, 14 citations
   - Same models/examples via ICL vs supervised learning under label perturbations.
     **ICL gradually attains comparable performance to SL as model size increases** — a
     direct statement of gap-closing with scale.

7. **[CORE] Comparing Specialised Small and General LLMs on Text Classification: 100 Labelled Samples to Break-Even** — `pecher2024_small_vs_large_break_even_100samples.pdf`
   - Pecher, Srba, Bielikova — 2024, 27 citations
   - Break-even points (how many labels for a small finetuned model to match a large
     ICL/prompted model) across 8 models, 8 tasks. Larger models not consistently better;
     variance matters.

8. **[CORE] Fine-Tuned In-Context Learners for Efficient Adaptation** — `bornschein2025_finetuned_in_context_learners.pdf`
   - Bornschein, Lyle, Li, Rannen-Triki, He, Pascanu (DeepMind) — 2025, 3 citations
   - Unifies the two: finetune on data augmented with in-context examples (k-shot structure).
     Matches/exceeds both FT and ICL. Uses prequential evaluation for low-data HP selection.

9. **[SCALE] Emergent Abilities of Large Language Models** — `wei2022_emergent_abilities_llms.pdf`
   - Wei et al. — 2022 (TMLR), arXiv:2206.07682, 3600+ citations
   - Foundational: many few-shot (ICL) abilities appear discontinuously with scale. Frames
     why the ICL side of the gap may improve sharply with size.

10. **[SCALE] Are Emergent Abilities in Large Language Models just In-Context Learning?** — `lu2023_emergent_abilities_just_icl.pdf`
    - Lu et al. — 2023, 157 citations
    - Argues many "emergent" abilities are explained by ICL + instruction tuning rather than
      a new capability — a critical counterpoint when attributing scale gains.

11. **[SCALE] Observational Scaling Laws and the Predictability of Language Model Performance** — `ruan2024_observational_scaling_laws.pdf`
    - Ruan, Liu, Hashimoto — 2024 (NeurIPS), arXiv:2405.10938, 125 citations
    - Builds scaling laws from ~100 public models without training; lets one predict how
      capabilities (incl. ICL) scale. Methodology for analyzing scale trends.

12. **[SCALE] Predicting Emergent Capabilities by Finetuning** — `snell2024_predicting_emergent_capabilities_finetuning.pdf`
    - Snell, Levine et al. — 2024, arXiv:2411.16035, 12 citations
    - Finetuning shifts the point of emergence; uses FT to forecast few-shot (ICL) emergence
      — links the FT and ICL sides directly across scale.

13. **[SUPPORT] When does In-context Learning Fall Short and Why? A Study on Specification-Heavy Tasks** — `peng2023_icl_fall_short_specification_heavy.pdf`
    - Peng et al. — 2023, 47 citations
    - ICL underperforms on complex-specification tasks (often <½ of SOTA); finetuning/
      instruction-tuning recovers it. Maps where the gap *persists*.

14. **[SUPPORT] Exploring Length Generalization in Large Language Models** — `anil2022_length_generalization_llms.pdf`
    - Anil et al. — 2022 (NeurIPS), arXiv:2207.04901, 244 citations
    - Naive finetuning fails length generalization *independent of scale*; ICL + scratchpad
      improves it dramatically. A regime where scale alone doesn't fix FT.

15. **[THEORY] Scaling Laws and In-Context Learning: A Unified Theoretical Framework** — `scaling_laws_and_icl_unified_theory.pdf`
    - Mehta & Gupta — 2025 (8 pp.)
    - Theoretical framework linking ICL emergence to scaling laws: ICL performance follows
      power laws in depth L, width d, context length k, and data D; argues transformers
      implement gradient-based meta-learning in the forward pass with effective LR
      η_eff = Θ(1/√(Ld)); predicts sharp phase transitions at critical scales. Provides a
      theoretical lens on *why* the ICL side of the gap scales with model size (skim-only;
      not deep-read in the workflow pass).
