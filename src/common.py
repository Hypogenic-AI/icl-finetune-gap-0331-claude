"""
Common utilities for the ICL-vs-Finetuning scale-sweep experiment.

Provides:
  - TASKS: task specs (dataset, template, verbalizers, eval split).
  - load_task(): returns balanced support pool + fixed balanced eval set.
  - score_choices(): length-normalized log-prob scoring of class verbalizers for a
    batch of prompts under a causal LM (used identically for ICL and FT evaluation).
  - set_seed(): reproducibility.

Both ICL and pattern-based finetuning (PBFT) are evaluated with the SAME scorer:
a query is classified by argmax over class verbalizers of the LM's length-normalized
log P(verbalizer | prompt). The ONLY difference between the two arms is whether
demonstrations are in the prompt (ICL) or the weights were updated (FT).
"""
import os
import random
import numpy as np
import torch
from datasets import load_from_disk

DATA_ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "datasets")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Task definitions: each task maps a raw example -> input text, and defines a
# pattern (suffix appended after input) plus class verbalizers (incl. leading space).
# ---------------------------------------------------------------------------

def _sst2_text(ex):
    return f"Review: {ex['sentence'].strip()}\nSentiment:"

def _subj_text(ex):
    return f"Input: {ex['text'].strip()}\nType:"

def _agnews_text(ex):
    t = ex["text"].replace("\\", " ").strip()
    return f"Article: {t}\nTopic:"

def _rte_text(ex):
    return f"{ex['sentence1'].strip()}\nQuestion: {ex['sentence2'].strip()} True or False?\nAnswer:"


TASKS = {
    "sst2": {
        "dir": "sst2",
        "eval_split": "validation",      # GLUE test labels are hidden
        "text_fn": _sst2_text,
        "verbalizers": [" negative", " positive"],   # index = label id
        "n_shot": 16,                    # balanced ICL shots (8/class)
        "kind": "classification",
    },
    "subj": {
        "dir": "subj",
        "eval_split": "test",
        "text_fn": _subj_text,
        "verbalizers": [" objective", " subjective"],  # 0=objective, 1=subjective
        "n_shot": 16,
        "kind": "classification",
    },
    "ag_news": {
        "dir": "ag_news",
        "eval_split": "test",
        "text_fn": _agnews_text,
        "verbalizers": [" World", " Sports", " Business", " Technology"],
        "n_shot": 8,                     # 2/class; AG News inputs are longer
        "kind": "classification",
    },
    "rte": {
        "dir": "rte",
        "eval_split": "validation",
        "text_fn": _rte_text,
        # label 0 = entailment -> True ; label 1 = not_entailment -> False
        "verbalizers": [" True", " False"],
        "n_shot": 16,
        "kind": "nli",
    },
}


def load_task(task_name, eval_size=350, support_size=256, seed=0):
    """Load a task: return (support_pool, eval_examples, spec).

    support_pool: list of (text, label) drawn balanced from TRAIN, up to support_size/class.
    eval_examples: list of (text, label) drawn class-balanced from the eval split, fixed by seed.
    Each example's text is the formatted *prompt* (pattern applied, no verbalizer).
    """
    spec = TASKS[task_name]
    ds = load_from_disk(os.path.join(DATA_ROOT, spec["dir"]))
    text_fn = spec["text_fn"]
    n_classes = len(spec["verbalizers"])

    rng = random.Random(seed)

    # ---- support pool from train (balanced per class) ----
    train = ds["train"]
    by_class = {c: [] for c in range(n_classes)}
    idxs = list(range(len(train)))
    rng.shuffle(idxs)
    per_class_cap = support_size  # we keep a big balanced pool; samplers subsample
    for i in idxs:
        ex = train[i]
        lab = int(ex["label"])
        if lab < 0 or lab >= n_classes:
            continue
        if len(by_class[lab]) < per_class_cap:
            by_class[lab].append((text_fn(ex), lab))
        if all(len(v) >= per_class_cap for v in by_class.values()):
            break
    support_pool = {c: by_class[c] for c in range(n_classes)}

    # ---- fixed balanced eval set from eval split ----
    ev = ds[spec["eval_split"]]
    eclass = {c: [] for c in range(n_classes)}
    eidx = list(range(len(ev)))
    rng.shuffle(eidx)
    per_eval = max(1, eval_size // n_classes)
    for i in eidx:
        ex = ev[i]
        lab = int(ex["label"])
        if lab < 0 or lab >= n_classes:
            continue
        if len(eclass[lab]) < per_eval:
            eclass[lab].append((text_fn(ex), lab))
        if all(len(v) >= per_eval for v in eclass.values()):
            break
    eval_examples = []
    for c in range(n_classes):
        eval_examples.extend(eclass[c])
    rng.shuffle(eval_examples)
    return support_pool, eval_examples, spec


def sample_support(support_pool, n_shot, n_classes, seed):
    """Sample a balanced support set of ~n_shot examples (n_shot//n_classes per class)."""
    rng = random.Random(seed)
    per = max(1, n_shot // n_classes)
    shots = []
    for c in range(n_classes):
        pool = support_pool[c][:]
        rng.shuffle(pool)
        shots.extend(pool[:per])
    rng.shuffle(shots)
    return shots


# ---------------------------------------------------------------------------
# Scoring: length-normalized log P(verbalizer | prompt) for each class.
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_choices(model, tokenizer, prompts, verbalizers, device,
                  max_seq_len=2048, micro_batch=16):
    """For each prompt, return predicted class = argmax_c logprob(verbalizer_c | prompt),
    length-normalized over verbalizer tokens.

    prompts: list[str]
    verbalizers: list[str] (length C)
    returns: np.array of predicted class indices, shape (len(prompts),)
    """
    C = len(verbalizers)
    verb_ids = [tokenizer(v, add_special_tokens=False)["input_ids"] for v in verbalizers]

    # Build all (prompt, choice) sequences
    seqs = []        # token id lists
    meta = []        # (prompt_idx, choice_idx, n_verb_tokens, prompt_len)
    for pi, p in enumerate(prompts):
        p_ids = tokenizer(p, add_special_tokens=False)["input_ids"]
        # truncate from the LEFT (keep the query end / pattern) if too long
        for ci in range(C):
            v_ids = verb_ids[ci]
            full = p_ids + v_ids
            if len(full) > max_seq_len:
                keep = max_seq_len - len(v_ids)
                full = p_ids[-keep:] + v_ids
                p_len = keep
            else:
                p_len = len(p_ids)
            seqs.append(full)
            meta.append((pi, ci, len(v_ids), p_len))

    scores = np.full((len(prompts), C), -1e30, dtype=np.float64)

    # sort by length for efficient padding
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    pad_id = tokenizer.pad_token_id
    for start in range(0, len(order), micro_batch):
        batch_idx = order[start:start + micro_batch]
        maxlen = max(len(seqs[i]) for i in batch_idx)
        input_ids = torch.full((len(batch_idx), maxlen), pad_id, dtype=torch.long)
        attn = torch.zeros((len(batch_idx), maxlen), dtype=torch.long)
        for r, i in enumerate(batch_idx):
            L = len(seqs[i])
            input_ids[r, :L] = torch.tensor(seqs[i], dtype=torch.long)
            attn[r, :L] = 1
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        logits = model(input_ids=input_ids, attention_mask=attn).logits  # (B,T,V)
        logprobs = torch.log_softmax(logits.float(), dim=-1)
        for r, i in enumerate(batch_idx):
            pi, ci, nverb, plen = meta[i]
            # logit at position t predicts token t+1; verbalizer tokens occupy [plen, plen+nverb)
            total = 0.0
            for j in range(nverb):
                pos = plen + j - 1
                tok = seqs[i][plen + j]
                total += logprobs[r, pos, tok].item()
            scores[pi, ci] = total / nverb  # length-normalized
    return scores.argmax(axis=1)


def build_icl_prompt(shots, query_prompt, verbalizers):
    """Concatenate demonstrations (prompt+verbalizer) then the query prompt."""
    parts = []
    for (text, lab) in shots:
        parts.append(text + verbalizers[lab])
    parts.append(query_prompt)
    return "\n\n".join(parts)
