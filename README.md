# Does the ICL–Finetuning Gap Close with Scale?

A controlled, single-family scale sweep (**Pythia 70M→6.9B**, identical architecture & training
data) measuring the accuracy gap between **in-context learning (ICL)** and **finetuning (FT)**
on four text-classification tasks (SST-2, SUBJ, AG News, RTE), at a matched data budget and a
larger FT budget. 84 cells × 3 arms × 3 seeds; ~47 min on 3× RTX A6000.

## Key findings

- **At a matched data budget, the gap closes with scale on classification.** Above the chance
  floor (≥410M), the ICL−FT gap moves significantly *toward ICL* with size on SST-2
  (+0.13/decade, p=0.03), AG News (+0.17, p=0.004), SUBJ (+0.12, p=0.08). ICL catches up to —
  and on SST-2/AG News slightly overtakes — matched-budget finetuning by 6.9B.
- **This contradicts the textbook "FT overtakes ICL at scale" (Mosbach 2023)** within a clean
  single-family sweep; it matches Wang (2023) (gap closes toward ICL).
- **But FT's advantage is a *data* advantage scale cannot erase.** Give FT 256 examples (vs
  context-capped ICL) and **FT wins at every scale on every task**; on RTE and SUBJ the gap
  *widens* with scale.
- **The task-type dichotomy (classification vs NLI) did not drive the sign — data budget did.**
- **Floor effect:** below ~410M all arms are at chance, so the near-zero gap there is not
  genuine equivalence (slopes reported for ≥410M).

**Bottom line:** scale closes the *capability* gap (ICL learns to use in-context examples as
well as FT uses gradient steps) but not the *budget* gap (FT can ingest more data). Prompt a
bigger model only when labels are extremely scarce and the task is in-distribution
classification; otherwise finetune.

## Reproduce

```bash
source .venv/bin/activate                      # uv-managed env (see pyproject.toml)
# 1. run the full sweep across GPUs (resumable; each cell writes results/cells/*.json)
python src/run_sweep.py --gpus 0,1,3 --seeds 0,1,2
# 2. aggregate, run stats, generate figures
python src/analyze.py
# single cell:
python src/run_cell.py --model EleutherAI/pythia-410m --task sst2 --seed 0 --gpu 0
```

## File structure

```
planning.md                 Phase 0/1: motivation, novelty, full experimental plan
REPORT.md                   Full research report (primary deliverable)
literature_review.md        Pre-gathered literature synthesis
resources.md                Pre-gathered datasets/papers/code catalog
src/
  common.py                 tasks, templates/verbalizers, data loading, verbalizer scoring
  run_cell.py               one (model,task,seed): ICL + FT-matched + FT-large arms
  run_sweep.py              GPU scheduler over all cells (resumable)
  analyze.py                aggregation, slope stats, significance tests, figures
results/
  cells/*.json              raw per-cell results (84 files)
  aggregate.csv  gaps.csv  slopes.csv  summary.json
figures/
  gap_vs_scale.png          ICL−FT gap vs params, per task (matched & large budget)
  accuracy_vs_scale.png     ICL / FT-matched / FT-large accuracy vs params
datasets/                   SST-2, RTE, AG News, SUBJ (pre-downloaded)
```

See **REPORT.md** for full methodology, tables, statistics, and discussion.
