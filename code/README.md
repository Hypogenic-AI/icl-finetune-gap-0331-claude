# Cloned Code Repositories

## formallm — Fine-tuning vs. In-context Learning: A Formal Language Learning Perspective
- **URL**: https://github.com/bishwamittra/formallm
- **Paper**: Ghosh et al., "Fine-tuning vs. in-context learning in large language models:
  A formal language learning perspective", ACL 2026 (arXiv:2604.23267).
  PDF: `papers/ghosh2026_ft_vs_icl_formal_language.pdf`
- **Location**: `code/formallm/`
- **Why relevant**: This is the most directly relevant released codebase. It compares
  finetuning (FT) and in-context learning (ICL) on **formal-language learning** tasks — a
  controlled, contamination-free testbed with precise language boundaries. Crucially, the
  paper reports that **ICL performance differs substantially across models of varying sizes
  and families**, while FT is more stable — directly bearing on "does the gap close with
  scale?". It provides a discriminative test of language proficiency (does the model assign
  higher probability to in-language than out-of-language strings).
- **Directory structure** (from README):
  - `grammar_learning/training` — training/finetuning scripts
  - `grammar_learning/benchmark` — scripts to generate formal-language benchmarks
  - `grammar_learning/read_output` — result processing and plotting
  - `grammar_learning/data` — formal-language benchmark data
- **Install**: Python 3.10; `pip install -r grammar_learning/requirements310.txt`
  (do this in the project `.venv`, not the shared neurico env).
- **How we can use it**: As a reference implementation for a controlled FT-vs-ICL
  comparison and as a source of synthetic, contamination-free benchmark generators. The
  formal-language benchmarks are an attractive *secondary* experiment because they isolate
  learning from pretraining knowledge.
- **Notes / blockers**: Training across multiple model sizes needs GPU. For our experiment,
  the simpler classification-benchmark route (see `datasets/`) is the primary path; formallm
  is a strong template for a controlled follow-up.

---

## Reference implementations NOT cloned (no extra repos needed, but documented)

Several core papers release code; we did not clone them (no GPU-heavy reruns planned and the
HF `transformers` + `datasets` stack covers our primary experiment), but they are worth
knowing about:

- **Mosbach et al. 2023** (Few-shot FT vs ICL: A Fair Comparison): code at
  https://github.com/uds-lsv/llmft — a clean fair-comparison harness for FT vs ICL across
  model sizes (OPT 125M–30B). Excellent protocol reference for matched data budgets.
- **Lampinen et al. 2025** (ICL vs FT generalization, a controlled study, DeepMind):
  introduces synthetic datasets isolating knowledge from pretraining; proposes augmenting
  finetuning data with in-context reasoning traces.
- **Standard tooling for our primary experiment**: HuggingFace `transformers` (model loading
  + `Trainer` for finetuning) and `datasets` (already installed in `.venv`). The Pythia
  model suite (`EleutherAI/pythia-{70m,160m,410m,1b,1.4b,2.8b,6.9b}`) is the recommended
  scale-sweep backbone — identical architecture/training data across sizes.
