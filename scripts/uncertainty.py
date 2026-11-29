import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from scripts.fairness import ens, val_threshold

PARTS = {"oct3d": "cnn3d", "rnflt": "single_rnflt", "tab": "single_tab"}
SIGNALS = ["entropy", "margin", "seed_sd", "modality_sd"]


def add_signals(model, split, t):
    d = ens(model, split)
    p = d["prob"].clip(1e-6, 1 - 1e-6)
    d["entropy"] = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    d["margin"] = -(d["prob"] - t).abs()
    d["seed_sd"] = d["prob_std"]
    for b, m in PARTS.items():
        d = d.merge(ens(m, split)[["filename", "prob"]].rename(columns={"prob": b}), on="filename")
    d["modality_sd"] = d[list(PARTS)].std(axis=1)
    d["wrong"] = ((d["prob"] >= t).astype(int) != d["label"]).astype(int)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="late_oct3d+rnflt+tab")
    a = ap.parse_args()
    t = val_threshold(ens(a.model, "val"))
    v, d = add_signals(a.model, "val", t), add_signals(a.model, "test", t)
    print(f"{a.model}  threshold {t:.3f}  test errors {d['wrong'].sum()}/{len(d)}\n")

    print("1. How well each signal flags wrong predictions (AUROC; 0.5 = useless)")
    print("   signal        val     test")
    for s in SIGNALS:
        print(f"   {s:12s}  {roc_auc_score(v['wrong'], v[s]):.3f}   {roc_auc_score(d['wrong'], d[s]):.3f}")
    best = max(SIGNALS, key=lambda s: roc_auc_score(v["wrong"], v[s]))
    print(f"   best on val: {best} (chosen on val, reported on test)\n")

    print(f"2. Abstain on the most uncertain cases by {best} (test)")
    covs = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
    rows = []
    x = d.sort_values(best)
    for c in covs:
        k = x.iloc[: int(round(c * len(x)))]
        deferred = x.iloc[len(k):]
        rows.append({"coverage": c, "accuracy": 1 - k["wrong"].mean(),
                     "AUROC": roc_auc_score(k["label"], k["prob"]),
                     **{f"kept_{r}": (k["race"] == r).mean() for r in ["asian", "black", "white"]},
                     "black_deferred_rate": (deferred["race"] == "black").sum() / max((x["race"] == "black").sum(), 1)})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("   black_deferred_rate = share of Black patients sent to a clinician;"
          " compare with 1 - coverage to see if abstention falls unevenly on them\n")

    print("3. Signal quality by race (AUROC of the best signal for flagging errors)")
    for r in ["asian", "black", "white"]:
        y = d[d["race"] == r]
        print(f"   {r:6s} errors {y['wrong'].sum():3d}/{len(y)}  AUROC {roc_auc_score(y['wrong'], y[best]):.3f}")

    os.makedirs("results/figures", exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    grid = np.linspace(0.3, 1, 50)
    for s in SIGNALS:
        xs = d.sort_values(s)
        ax.plot(grid, [xs.iloc[: int(c * len(xs))]["wrong"].mean() for c in grid], label=s)
    ax.set_xlabel("coverage (fraction of patients the model decides)")
    ax.set_ylabel("error rate on kept patients")
    ax.legend(); ax.set_title(f"Risk-coverage, {a.model}, test")
    fig.tight_layout(); fig.savefig("results/figures/risk_coverage_test.png", dpi=150)
    d.to_csv(f"results/uncertainty_{a.model}_test.csv", index=False)


if __name__ == "__main__":
    main()