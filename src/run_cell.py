"""
Run a single experiment cell: one (model, task, seed).

Produces three arms, all scored identically (length-normalized verbalizer log-prob):
  - icl        : k-shot in-context learning (no weight update)
  - ft_matched : pattern-based finetuning on the SAME k examples used by ICL
  - ft_large   : pattern-based finetuning on a larger budget (default 256 examples)

Writes results/cells/{model}__{task}__seed{seed}.json (idempotent: skips if present).

Usage:
  python src/run_cell.py --model EleutherAI/pythia-410m --task sst2 --seed 0 --gpu 0
"""
import argparse, json, os, time, gc, traceback
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import (TASKS, load_task, sample_support, score_choices,
                    build_icl_prompt, set_seed)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results", "cells")
os.makedirs(RESULTS_DIR, exist_ok=True)


def load_model(model_name, device):
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    model.to(device)
    model.eval()
    return model, tok


def evaluate(model, tok, eval_examples, verbalizers, device, shots=None):
    """Score the eval set; if shots given, prepend them (ICL). Returns (acc, macro_f1, preds)."""
    if shots:
        prompts = [build_icl_prompt(shots, q, verbalizers) for (q, _) in eval_examples]
    else:
        prompts = [q for (q, _) in eval_examples]
    gold = [lab for (_, lab) in eval_examples]
    preds = score_choices(model, tok, prompts, verbalizers, device)
    acc = accuracy_score(gold, preds)
    f1 = f1_score(gold, preds, average="macro")
    return float(acc), float(f1), preds.tolist()


def finetune(model, tok, train_examples, verbalizers, device, steps, lr, bs, big):
    """Pattern-based finetuning: train LM to emit the correct verbalizer after the prompt.
    Loss only on verbalizer tokens (prompt tokens masked with -100)."""
    if big:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.train()

    # build tokenized (input_ids, labels) once
    examples = []
    for (prompt, lab) in train_examples:
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        v_ids = tok(verbalizers[lab], add_special_tokens=False)["input_ids"]
        input_ids = p_ids + v_ids
        labels = [-100] * len(p_ids) + v_ids[:]
        if len(input_ids) > 2048:
            keep = 2048 - len(v_ids)
            input_ids = p_ids[-keep:] + v_ids
            labels = [-100] * keep + v_ids[:]
        examples.append((input_ids, labels))

    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(model.parameters(), lr=lr)
    except Exception:
        opt = torch.optim.AdamW(model.parameters(), lr=lr)

    pad_id = tok.pad_token_id
    rng = np.random.RandomState(0)
    n = len(examples)
    for step in range(steps):
        sel = rng.choice(n, size=min(bs, n), replace=False)
        maxlen = max(len(examples[i][0]) for i in sel)
        input_ids = torch.full((len(sel), maxlen), pad_id, dtype=torch.long)
        labels = torch.full((len(sel), maxlen), -100, dtype=torch.long)
        attn = torch.zeros((len(sel), maxlen), dtype=torch.long)
        for r, i in enumerate(sel):
            ii, ll = examples[i]
            input_ids[r, :len(ii)] = torch.tensor(ii)
            labels[r, :len(ll)] = torch.tensor(ll)
            attn[r, :len(ii)] = 1
        input_ids, labels, attn = input_ids.to(device), labels.to(device), attn.to(device)
        out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
    model.eval()
    model.config.use_cache = True
    return float(loss.item())


def run(model_name, task, seed, gpu, ft_steps_matched=60, ft_steps_large=120,
        ft_lr=1e-5, ft_bs=8, large_budget=256):
    short = model_name.split("/")[-1]
    out_path = os.path.join(RESULTS_DIR, f"{short}__{task}__seed{seed}.json")
    if os.path.exists(out_path):
        print(f"[skip] {out_path} exists")
        return
    device = f"cuda:{gpu}"
    set_seed(seed)
    spec = TASKS[task]
    verbalizers = spec["verbalizers"]
    n_classes = len(verbalizers)
    n_shot = spec["n_shot"]
    big = any(s in short for s in ["2.8b", "6.9b", "1.4b", "1b"])  # use mem-savers for >=1B

    # data (eval set fixed by base seed for comparability across sizes & arms)
    support_pool, eval_examples, _ = load_task(task, eval_size=350,
                                               support_size=large_budget // n_classes + 4, seed=1234)
    shots = sample_support(support_pool, n_shot, n_classes, seed=seed)
    # matched FT set == the ICL shots ; large FT set == larger balanced sample
    ft_matched_set = shots
    ft_large_set = sample_support(support_pool, large_budget, n_classes, seed=seed)

    result = {"model": model_name, "short": short, "task": task, "seed": seed,
              "n_classes": n_classes, "n_shot_icl": len(shots),
              "n_ft_matched": len(ft_matched_set), "n_ft_large": len(ft_large_set),
              "eval_n": len(eval_examples), "kind": spec["kind"], "arms": {}}
    t0 = time.time()

    # ---- ICL ----
    model, tok = load_model(model_name, device)
    acc, f1, _ = evaluate(model, tok, eval_examples, verbalizers, device, shots=shots)
    result["arms"]["icl"] = {"acc": acc, "macro_f1": f1}
    print(f"[{short}/{task}/s{seed}] ICL acc={acc:.4f}")
    del model; gc.collect(); torch.cuda.empty_cache()

    # ---- FT matched ----
    model, tok = load_model(model_name, device)
    loss_m = finetune(model, tok, ft_matched_set, verbalizers, device,
                      steps=ft_steps_matched, lr=ft_lr, bs=ft_bs, big=big)
    acc, f1, _ = evaluate(model, tok, eval_examples, verbalizers, device, shots=None)
    result["arms"]["ft_matched"] = {"acc": acc, "macro_f1": f1, "final_loss": loss_m}
    print(f"[{short}/{task}/s{seed}] FT-matched acc={acc:.4f} loss={loss_m:.3f}")
    del model; gc.collect(); torch.cuda.empty_cache()

    # ---- FT large ----
    model, tok = load_model(model_name, device)
    loss_l = finetune(model, tok, ft_large_set, verbalizers, device,
                      steps=ft_steps_large, lr=ft_lr, bs=ft_bs, big=big)
    acc, f1, _ = evaluate(model, tok, eval_examples, verbalizers, device, shots=None)
    result["arms"]["ft_large"] = {"acc": acc, "macro_f1": f1, "final_loss": loss_l}
    print(f"[{short}/{task}/s{seed}] FT-large acc={acc:.4f} loss={loss_l:.3f}")
    del model; gc.collect(); torch.cuda.empty_cache()

    result["runtime_sec"] = round(time.time() - t0, 1)
    result["gap_matched"] = result["arms"]["icl"]["acc"] - result["arms"]["ft_matched"]["acc"]
    result["gap_large"] = result["arms"]["icl"]["acc"] - result["arms"]["ft_large"]["acc"]
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[done] {out_path} ({result['runtime_sec']}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()
    try:
        run(args.model, args.task, args.seed, args.gpu)
    except Exception as e:
        print(f"[ERROR] {args.model}/{args.task}/seed{args.seed}: {e}")
        traceback.print_exc()
