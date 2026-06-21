# Datasets

Datasets for studying **"Does the ICL-finetuning gap close with scale?"**

These are standard text-classification benchmarks commonly used in ICL-vs-finetuning
comparisons (e.g., Mosbach et al. 2023, Wang et al. 2023, Pecher et al. 2024). They are
small, well-understood, and let us measure both in-context learning (few-shot prompting)
and finetuning accuracy across a model-size sweep on the **same** tasks.

Data files are **NOT committed to git** (see `.gitignore`). Re-download with the commands
below. Each dataset directory contains a `samples.json` with the first 5 examples for
reference, and is saved via HuggingFace `save_to_disk` format.

## How everything was downloaded

```python
import os
os.environ["HF_DATASETS_CACHE"] = os.path.abspath("datasets/.hf_cache")
from datasets import load_dataset

load_dataset("nyu-mll/glue", "sst2").save_to_disk("datasets/sst2")
load_dataset("nyu-mll/glue", "rte").save_to_disk("datasets/rte")
load_dataset("fancyzhx/ag_news").save_to_disk("datasets/ag_news")
load_dataset("SetFit/subj").save_to_disk("datasets/subj")
```

Load any of them back with:

```python
from datasets import load_from_disk
ds = load_from_disk("datasets/sst2")
print(ds["train"][0])
```

---

## Dataset 1: SST-2 (Stanford Sentiment Treebank, binary)
- **Source**: `nyu-mll/glue`, config `sst2`
- **Task**: Binary sentiment classification (negative / positive)
- **Splits**: train 67,349 · validation 872 · test 1,821 (test labels are hidden = -1; use validation for eval)
- **Fields**: `sentence` (str), `label` (0=negative, 1=positive), `idx`
- **Why**: Canonical binary sentiment task; used in nearly every ICL-vs-FT study.

## Dataset 2: RTE (Recognizing Textual Entailment, binary)
- **Source**: `nyu-mll/glue`, config `rte`
- **Task**: Binary entailment (entailment / not_entailment)
- **Splits**: train 2,490 · validation 277 · test 3,000 (test labels hidden; use validation)
- **Fields**: `sentence1`, `sentence2`, `label` (0=entailment, 1=not_entailment), `idx`
- **Why**: A small, harder NLI task where finetuning historically struggles in the low-data
  regime — a good place to see whether ICL closes the gap at scale.

## Dataset 3: AG News (topic, 4-class)
- **Source**: `fancyzhx/ag_news`
- **Task**: News topic classification (World / Sports / Business / Sci-Tech)
- **Splits**: train 120,000 · test 7,600
- **Fields**: `text` (str), `label` (0-3)
- **Why**: Multi-class topic task; tests whether scale trends hold beyond binary tasks.
  Subsample the train split for low-data ICL/FT comparisons.

## Dataset 4: SUBJ (Subjectivity, binary)
- **Source**: `SetFit/subj`
- **Task**: Subjective vs. objective sentence classification
- **Splits**: train 8,000 · test 2,000
- **Fields**: `text` (str), `label` (0/1), `label_text`
- **Why**: A second binary task with a different surface form, for checking robustness of
  any scale trend across tasks.

---

## Notes for the experiment runner
- For ICL vs FT comparisons, **subsample** the large train splits (e.g. 16/32/64/128
  examples per class) so both methods see matched data budgets — this is the standard
  fair-comparison protocol (Mosbach et al. 2023).
- Use `validation` splits for SST-2 and RTE since GLUE test labels are hidden.
- Report mean ± std over multiple seeds (demonstration sampling has high variance for ICL).
- A TREC (6-class question) download was attempted but the HF loader for `trec` now
  requires a deprecated dataset script; SUBJ was added as a substitute. If a 6-class task
  is wanted, `dbpedia_14` or `SetFit/TREC-QC` are script-free alternatives.
