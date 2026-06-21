"""
Aggregate cell results, compute statistics, and produce figures + tables.

Outputs:
  results/aggregate.csv         : per (model,task,arm) mean/std accuracy & f1 over seeds
  results/slopes.csv            : OLS slope of gap vs log10(params) per task & budget
  results/summary.json          : machine-readable summary for the report
  figures/*.png                 : gap-vs-scale and accuracy-vs-scale plots
"""
import json, os, glob
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = os.path.join(ROOT, "results", "cells")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

PARAMS = {  # non-embedding-agnostic nominal param counts
    "pythia-70m": 70e6, "pythia-160m": 160e6, "pythia-410m": 410e6,
    "pythia-1b": 1e9, "pythia-1.4b": 1.4e9, "pythia-2.8b": 2.8e9, "pythia-6.9b": 6.9e9,
}
ORDER = ["pythia-70m", "pythia-160m", "pythia-410m", "pythia-1b",
         "pythia-1.4b", "pythia-2.8b", "pythia-6.9b"]
TASK_KIND = {"sst2": "classification", "subj": "classification",
             "ag_news": "classification", "rte": "nli"}


def load_all():
    rows = []
    for fp in glob.glob(os.path.join(CELLS, "*.json")):
        d = json.load(open(fp))
        for arm, m in d["arms"].items():
            rows.append({
                "short": d["short"], "task": d["task"], "seed": d["seed"],
                "arm": arm, "acc": m["acc"], "macro_f1": m["macro_f1"],
                "params": PARAMS.get(d["short"], np.nan), "kind": d["kind"],
            })
    return pd.DataFrame(rows)


def aggregate(df):
    g = df.groupby(["short", "task", "arm"]).agg(
        acc_mean=("acc", "mean"), acc_std=("acc", "std"),
        f1_mean=("macro_f1", "mean"), n=("acc", "size"),
        params=("params", "first"), kind=("kind", "first")).reset_index()
    g["log10p"] = np.log10(g["params"])
    return g


def gap_table(df):
    """Per (task, seed, size) compute gap = acc_icl - acc_ft for each FT budget."""
    rows = []
    piv = df.pivot_table(index=["short", "task", "seed", "params", "kind"],
                         columns="arm", values="acc").reset_index()
    for _, r in piv.iterrows():
        if not np.isnan(r.get("icl", np.nan)):
            rows.append({"short": r["short"], "task": r["task"], "seed": r["seed"],
                         "params": r["params"], "kind": r["kind"], "log10p": np.log10(r["params"]),
                         "gap_matched": r["icl"] - r.get("ft_matched", np.nan),
                         "gap_large": r["icl"] - r.get("ft_large", np.nan),
                         "acc_icl": r["icl"], "acc_ft_matched": r.get("ft_matched", np.nan),
                         "acc_ft_large": r.get("ft_large", np.nan)})
    return pd.DataFrame(rows)


def slope_stats(gaps, col):
    """OLS slope of gap col vs log10(params), per task."""
    out = []
    for task, sub in gaps.groupby("task"):
        sub = sub.dropna(subset=[col])
        if len(sub) < 3:
            continue
        x, y = sub["log10p"].values, sub[col].values
        lr = stats.linregress(x, y)
        # gap at largest size (mean over seeds)
        big = sub[sub["params"] == sub["params"].max()][col]
        out.append({"task": task, "kind": TASK_KIND[task], "metric": col,
                    "slope": lr.slope, "intercept": lr.intercept, "r2": lr.rvalue**2,
                    "p_value": lr.pvalue, "stderr": lr.stderr,
                    "gap_at_largest_mean": float(big.mean()), "gap_at_largest_std": float(big.std()),
                    "n_points": len(sub)})
    return pd.DataFrame(out)


def plot_accuracy(agg):
    tasks = ORDER_TASKS = ["sst2", "subj", "ag_news", "rte"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharex=True)
    colors = {"icl": "#1f77b4", "ft_matched": "#ff7f0e", "ft_large": "#2ca02c"}
    labels = {"icl": "ICL (k-shot)", "ft_matched": "FT matched-budget", "ft_large": "FT large-budget"}
    for ax, task in zip(axes, tasks):
        sub = agg[agg["task"] == task]
        has_data = False
        for arm in ["icl", "ft_matched", "ft_large"]:
            s = sub[sub["arm"] == arm].set_index("short").reindex(ORDER).dropna(subset=["acc_mean"])
            if len(s):
                has_data = True
            ax.errorbar(s["params"], s["acc_mean"], yerr=s["acc_std"].fillna(0),
                        marker="o", capsize=3, color=colors[arm], label=labels[arm])
        if has_data:
            ax.set_xscale("log")
        ax.set_title(f"{task}  ({TASK_KIND[task]})")
        ax.set_xlabel("parameters"); ax.grid(alpha=0.3)
        ax.axhline(0.5 if task != "ag_news" else 0.25, ls="--", c="gray", lw=1, label="chance")
    axes[0].set_ylabel("accuracy"); axes[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "accuracy_vs_scale.png"), dpi=130)
    plt.close()


def plot_gap(gaps):
    tasks = ["sst2", "subj", "ag_news", "rte"]
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
    for ax, task in zip(axes, tasks):
        sub = gaps[gaps["task"] == task]
        ax.set_title(f"{task} ({TASK_KIND[task]})")
        ax.set_xlabel("parameters"); ax.grid(alpha=0.3); ax.axhline(0, c="black", lw=1)
        if len(sub) == 0:
            continue
        agg = sub.groupby("params").agg(m_mean=("gap_matched", "mean"), m_std=("gap_matched", "std"),
                                        l_mean=("gap_large", "mean"), l_std=("gap_large", "std")).reset_index()
        ax.errorbar(agg["params"], agg["m_mean"], yerr=agg["m_std"].fillna(0),
                    marker="o", capsize=3, color="#ff7f0e", label="gap (ICL - FT matched)")
        ax.errorbar(agg["params"], agg["l_mean"], yerr=agg["l_std"].fillna(0),
                    marker="s", capsize=3, color="#2ca02c", label="gap (ICL - FT large)")
        # regression line for matched
        s = sub.dropna(subset=["gap_matched"])
        if s["log10p"].nunique() >= 3:
            lr = stats.linregress(s["log10p"], s["gap_matched"])
            xs = np.linspace(s["log10p"].min(), s["log10p"].max(), 50)
            ax.plot(10**xs, lr.intercept + lr.slope * xs, ls=":", c="#ff7f0e",
                    label=f"slope={lr.slope:.3f} (p={lr.pvalue:.2g})")
        ax.set_xscale("log")
    axes[0].set_ylabel("ICL - FT accuracy gap"); axes[0].legend(fontsize=8)
    plt.suptitle("Does the ICL-FT gap close with scale?  (gap>0: ICL better; gap<0: FT better)", y=1.02)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "gap_vs_scale.png"), dpi=130, bbox_inches="tight")
    plt.close()


def main():
    df = load_all()
    print(f"Loaded {len(df)} arm-rows from {df[['short','task','seed']].drop_duplicates().shape[0]} cells")
    agg = aggregate(df)
    agg.to_csv(os.path.join(ROOT, "results", "aggregate.csv"), index=False)
    gaps = gap_table(df)
    gaps.to_csv(os.path.join(ROOT, "results", "gaps.csv"), index=False)

    slopes = pd.concat([slope_stats(gaps, "gap_matched"), slope_stats(gaps, "gap_large")],
                       ignore_index=True)
    slopes.to_csv(os.path.join(ROOT, "results", "slopes.csv"), index=False)

    plot_accuracy(agg)
    plot_gap(gaps)

    # significance at largest model: ICL vs FT-matched, per task (Welch t over seeds)
    sig = []
    for task in ["sst2", "subj", "ag_news", "rte"]:
        sub = df[(df.task == task) & (df.short == "pythia-6.9b")]
        icl = sub[sub.arm == "icl"]["acc"].values
        ftm = sub[sub.arm == "ft_matched"]["acc"].values
        ftl = sub[sub.arm == "ft_large"]["acc"].values
        rec = {"task": task}
        if len(icl) and len(ftm):
            t, p = stats.ttest_ind(icl, ftm, equal_var=False)
            pooled = np.sqrt((icl.var(ddof=1) + ftm.var(ddof=1)) / 2) if len(icl) > 1 else np.nan
            rec.update({"icl_mean": icl.mean(), "ft_matched_mean": ftm.mean(),
                        "ft_large_mean": ftl.mean() if len(ftl) else np.nan,
                        "t_icl_vs_ftm": float(t), "p_icl_vs_ftm": float(p),
                        "cohens_d": float((icl.mean()-ftm.mean())/pooled) if pooled and pooled > 0 else np.nan})
        sig.append(rec)
    sig_df = pd.DataFrame(sig)

    summary = {"slopes": slopes.to_dict(orient="records"),
               "largest_model_significance": sig_df.to_dict(orient="records"),
               "n_cells": int(df[['short','task','seed']].drop_duplicates().shape[0])}
    json.dump(summary, open(os.path.join(ROOT, "results", "summary.json"), "w"), indent=2)

    print("\n=== SLOPES (gap vs log10 params) ===")
    print(slopes.to_string(index=False))
    print("\n=== LARGEST MODEL (6.9b) ICL vs FT-matched ===")
    print(sig_df.to_string(index=False))


if __name__ == "__main__":
    main()
