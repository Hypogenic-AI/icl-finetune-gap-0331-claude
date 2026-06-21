"""
Scheduler for the full ICL-vs-FT scale sweep.

Distributes (model x task x seed) cells across available GPUs (one cell per GPU at a
time, ordered small->large so big models start early). Each cell is an independent
subprocess (run_cell.py) that writes its own JSON and skips if already done -> the
sweep is resumable and crash-tolerant.

Usage: python src/run_sweep.py --gpus 0,1,3 --seeds 0,1,2
"""
import argparse, os, subprocess, time
from collections import deque

MODELS = [  # ordered small -> large; size in params for scheduling
    ("EleutherAI/pythia-70m", 70e6),
    ("EleutherAI/pythia-160m", 160e6),
    ("EleutherAI/pythia-410m", 410e6),
    ("EleutherAI/pythia-1b", 1e9),
    ("EleutherAI/pythia-1.4b", 1.4e9),
    ("EleutherAI/pythia-2.8b", 2.8e9),
    ("EleutherAI/pythia-6.9b", 6.9e9),
]
TASKS = ["sst2", "subj", "ag_news", "rte"]
SRC = os.path.dirname(os.path.abspath(__file__))
CELLS = os.path.join(os.path.dirname(SRC), "results", "cells")


def cell_done(model, task, seed):
    short = model.split("/")[-1]
    return os.path.exists(os.path.join(CELLS, f"{short}__{task}__seed{seed}.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="0,1,3")
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    gpus = [int(g) for g in args.gpus.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]

    # build job list, big models first so they overlap with many small ones
    jobs = deque()
    for model, _ in sorted(MODELS, key=lambda x: -x[1]):
        for task in TASKS:
            for seed in seeds:
                if not cell_done(model, task, seed):
                    jobs.append((model, task, seed))
    total = len(jobs)
    print(f"Total pending cells: {total}")

    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false")
    running = {}  # gpu -> (proc, job)
    done = 0
    t0 = time.time()
    while jobs or running:
        # launch on free gpus
        for g in gpus:
            if g not in running and jobs:
                model, task, seed = jobs.popleft()
                logf = open(os.path.join(os.path.dirname(SRC), "logs",
                            f"cell_{model.split('/')[-1]}_{task}_s{seed}.log"), "w")
                proc = subprocess.Popen(
                    ["python", os.path.join(SRC, "run_cell.py"),
                     "--model", model, "--task", task, "--seed", str(seed), "--gpu", str(g)],
                    stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=SRC)
                running[g] = (proc, (model, task, seed), logf)
        # poll
        time.sleep(3)
        for g in list(running):
            proc, job, logf = running[g]
            if proc.poll() is not None:
                logf.close()
                done += 1
                el = time.time() - t0
                print(f"[{done}/{total}] gpu{g} done {job[0].split('/')[-1]}/{job[1]}/s{job[2]} "
                      f"rc={proc.returncode} elapsed={el:.0f}s")
                del running[g]
    print(f"Sweep complete in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
