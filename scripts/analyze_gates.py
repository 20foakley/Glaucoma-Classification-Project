import argparse
import glob
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="gmu_rnflt+tab or gmu_rnflt+tab_pd15")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--preds", default="results/preds")
    args = ap.parse_args()

    paths = sorted(glob.glob(f"{args.preds}/{args.model}_seed*_{args.split}.csv"))
    if not paths:
        raise SystemExit("no prediction files exist for this model and split")
    frames = [pd.read_csv(p) for p in paths]
    cols = frames[0].columns
    gate_cols = [c for c in cols if c.startswith(("gate_", "xgate_"))]
    if not gate_cols:
        raise SystemExit("this model has no gate columns (use a gmu or xattn model)")
    loo_branches = [c[len("prob_no_"):] for c in cols if c.startswith("prob_no_")]

    allf = pd.concat(frames, ignore_index=True)
    extra = []
    for b in loo_branches:
        allf[f"contrib_{b}"] = np.abs(logit(allf["prob"]) - logit(allf[f"prob_no_{b}"]))
        extra.append(f"contrib_{b}")
    if loo_branches:
        allf["gap"] = np.max([np.abs(allf["prob"] - allf[f"prob_no_{b}"]) for b in loo_branches], axis=0)
        extra.append("gap")

    agg = {"prob": ["mean", "std"], "label": "first", "race": "first",
           "md": "first", "zero_frac": "first"}
    agg.update({c: "mean" for c in gate_cols + extra})
    d = allf.groupby("filename").agg(agg)
    d.columns = ["prob", "prob_std", "label", "race", "md", "zero_frac", *gate_cols, *extra]
    d = d.reset_index()

    p = d["prob"].clip(1e-6, 1 - 1e-6)
    d["entropy"] = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    d["wrong"] = ((d["prob"] > 0.5).astype(int) != d["label"]).astype(int)

    gmu_cols = [c for c in gate_cols if c.startswith("gate_")]
    if len(gmu_cols) > 1:
        w = d[gmu_cols].clip(lower=1e-6).values
        d["gate_entropy"] = -(w * np.log(w)).sum(axis=1)
    if loo_branches:
        total = d[[f"contrib_{b}" for b in loo_branches]].sum(axis=1) + 1e-8
        for b in loo_branches:
            d[f"share_{b}"] = d[f"contrib_{b}"] / total
    d["quality_q"] = pd.qcut(d["zero_frac"].rank(method="first"), 4,
                             labels=["Q1 cleanest", "Q2", "Q3", "Q4 most missing"],
                             retbins=False)

    show = gate_cols[:1] if len(gmu_cols) == 2 else gate_cols
    g0 = show[0]

    print(f"{args.model}  split={args.split}  seeds={len(frames)}  patients={len(d)}\n")
    print("1. Spearman correlation (rho, p-value) of each gate with (all patients, seed-averaged):")
    targets = ["entropy", "prob_std", "zero_frac", "md"]
    for g in show:
        for col in targets:
            rho, pv = spearmanr(d[g], d[col])
            print(f"  {g:14s} vs {col:10s} rho {rho:+.3f}  p {pv:.3g}")
    print("  (md: more negative = worse vision loss; analysis variable only)")
    print("  The gate tracks the label, so these mix label and within-label effects; see 1b.\n")

    print("1a. Per-seed Spearman, gate vs entropy (each seed's own prediction):")
    rs = []
    for f in frames:
        pp = f["prob"].clip(1e-6, 1 - 1e-6)
        rs.append(spearmanr(f[g0], -(pp * np.log(pp) + (1 - pp) * np.log(1 - pp)))[0])
    print(f"    {g0}: {np.round(rs, 3)}  mean {np.mean(rs):+.3f} ± {np.std(rs):.3f}")
    print(f"    mean {g0} per seed: {np.round([f[g0].mean() for f in frames], 3)}\n")

    print("1b. Within each label (removes the label effect):")
    for lab in [0, 1]:
        x = d[d["label"] == lab]
        for col in ["entropy", "md", "zero_frac"]:
            rho, pv = spearmanr(x[g0], x[col])
            print(f"    label {lab} (n={len(x)})  {g0} vs {col:9s} rho {rho:+.3f}  p {pv:.3g}")
    print()

    if "gate_entropy" in d:
        print("1c. When the model is unsure, does the gate split its weight more evenly?")
        print(f"    (gate_entropy: 0 = all weight on one branch, {np.log(len(gmu_cols)):.2f} = even split)")
        print(f"    mean gate_entropy {d['gate_entropy'].mean():.3f}")
        for col in ["entropy", "prob_std"]:
            rho, pv = spearmanr(d["gate_entropy"], d[col])
            print(f"    gate_entropy vs {col:10s} rho {rho:+.3f}  p {pv:.3g}")
        print()

    if loo_branches:
        print("2. Sanity check: gates vs leave-one-out contribution (prob_no_<branch>)")
        print("   For GMU with a linear head, share = gate by construction, so agreement checks the"
              " code; it is NOT evidence that the gates are faithful (see ablate_inputs.py).")
        for b in loo_branches:
            g = f"gate_{b}" if f"gate_{b}" in d else f"xgate_{b}"
            rho, pv = spearmanr(d[g], d[f"contrib_{b}"])
            print(f"  {g:14s} vs contrib_{b:6s} rho {rho:+.3f}  p {pv:.3g}")
        if len(gmu_cols) > 1:
            print("  Same scale (gate vs share of the total contribution, both 0..1):")
            for b in loo_branches:
                g, s = d[f"gate_{b}"], d[f"share_{b}"]
                rho, pv = spearmanr(g, s)
                print(f"  gate_{b:9s} vs share_{b:6s} rho {rho:+.3f}  p {pv:.3g}  "
                      f"mean gate {g.mean():.3f}  mean share {s.mean():.3f}  "
                      f"mean |gate - share| {(g - s).abs().mean():.3f}")
            print("  (rho = do they rank patients the same way; mean |gate - share| = do the"
                  " values themselves match)")
        print()

    if d["wrong"].nunique() == 2:
        print("3. How well does each uncertainty signal flag wrong predictions? (AUROC, 0.5 = useless)")
        for s in ["entropy", "prob_std", "gate_entropy", "gap"]:
            if s in d:
                print(f"  {s:12s} {roc_auc_score(d['wrong'], d[s]):.3f}")
        print()

    d["severity"] = pd.cut(d["md"], [-np.inf, -12, -6, np.inf], labels=["severe", "moderate", "mild"])
    for by in ["label", "race", "quality_q", "wrong"]:
        print(f"mean {g0} by {by}:")
        print(d.groupby(by, observed=True)[g0].agg(["mean", "count"]).round(3).to_string(), "\n")

    print(f"mean {g0} by race x label (removes the label effect):")
    print(d.pivot_table(index="race", columns="label", values=g0, aggfunc="mean").round(3).to_string(), "\n")
    print(f"mean {g0} by quality x label:")
    print(d.pivot_table(index="quality_q", columns="label", values=g0, aggfunc="mean",
                        observed=True).round(3).to_string(), "\n")
    print(f"glaucoma eyes only: mean {g0} by severity")
    print(d[d["label"] == 1].groupby("severity", observed=True)[g0].agg(["mean", "count"])
          .round(3).to_string(), "\n")

    os.makedirs("results", exist_ok=True)
    out = f"results/gates_{args.model}_{args.split}.csv"
    d.to_csv(out, index=False)
    print("per-patient table:", out)


if __name__ == "__main__":
    main()
