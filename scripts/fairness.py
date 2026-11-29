import argparse, glob

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from src.eval.bootstrap import auc_ci, paired_diff
from src.eval.metrics import ece

RACES = ["asian", "black", "white"]


def ens(model, split, preds="results/preds"):
    fs = [pd.read_csv(p) for p in sorted(glob.glob(f"{preds}/{model}_seed*_{split}.csv"))]
    if not fs:
        raise SystemExit(f"no predictions for {model} {split}")
    return pd.concat(fs).groupby("filename", as_index=False).agg(
        prob=("prob", "mean"), prob_std=("prob", "std"), label=("label", "first"),
        race=("race", "first"), md=("md", "first"), zero_frac=("zero_frac", "first"))


def val_threshold(v):
    """Youden's J on val: the threshold that maximises TPR - FPR."""
    fpr, tpr, thr = roc_curve(v["label"], v["prob"])
    return thr[np.argmax(tpr - fpr)]


def rates(x, t):
    pred, y = (x["prob"] >= t).astype(int), x["label"]
    tp = ((pred == 1) & (y == 1)).sum(); fn = ((pred == 0) & (y == 1)).sum()
    fp = ((pred == 1) & (y == 0)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return {"TPR": tp / (tp + fn), "FNR": fn / (tp + fn), "FPR": fp / (fp + tn),
            "PPV": tp / max(tp + fp, 1), "flagged": pred.mean()}


def gap_ci(d, grp, n=2000, seed=0):
    """AUROC(group) - AUROC(everyone else), bootstrapped within each group."""
    rng = np.random.default_rng(seed)
    a, b = d[d["race"] == grp], d[d["race"] != grp]
    auc = lambda x: roc_auc_score(x["label"], x["prob"])
    obs, out = auc(a) - auc(b), []
    for _ in range(n):
        sa = a.iloc[rng.integers(0, len(a), len(a))]
        sb = b.iloc[rng.integers(0, len(b), len(b))]
        if sa["label"].nunique() == 2 and sb["label"].nunique() == 2:
            out.append(auc(sa) - auc(sb))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return obs, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="late_oct3d+rnflt+tab")
    ap.add_argument("--refs", nargs="+", default=["late_rnflt+tab", "cnn3d"])
    ap.add_argument("--split", default="test")
    ap.add_argument("--parts", nargs="+", default=["cnn3d", "single_rnflt", "single_tab"],
                    help="the single-input models the fused model averages (section 6)")
    a = ap.parse_args()

    d = ens(a.model, a.split)
    t = val_threshold(ens(a.model, "val"))
    d["severity"] = pd.cut(d["md"], [-np.inf, -12, -6, np.inf], labels=["severe", "moderate", "mild"])
    print(f"{a.model}  split={a.split}  n={len(d)}  threshold (Youden on val) = {t:.3f}\n")

    print("1. Discrimination and calibration by race")
    rows = []
    for r in RACES:
        x = d[d["race"] == r]
        auc, lo, hi = auc_ci(x)
        rows.append({"race": r, "n": len(x), "glaucoma_rate": x["label"].mean(),
                     "AUROC": auc, "lo": lo, "hi": hi, "ECE": ece(x["label"].values, x["prob"].values),
                     "mean_prob": x["prob"].mean(), **rates(x, t)})
    tab = pd.DataFrame(rows).set_index("race")
    print(tab.round(3).to_string(), "\n")
    print("   mean_prob vs glaucoma_rate: above = over-predicts glaucoma for that group")
    print("   FNR = missed glaucoma (the clinically worse error); FPR = false alarms\n")

    print("2. AUROC gap, each group vs everyone else (95% CI; 0 inside = no clear gap)")
    for r in RACES:
        g, lo, hi = gap_ci(d, r)
        print(f"   {r:6s} {g:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    eo = tab[["TPR", "FPR"]]
    print(f"   equalized-odds gaps: TPR max-min {eo['TPR'].max() - eo['TPR'].min():.3f}, "
          f"FPR max-min {eo['FPR'].max() - eo['FPR'].min():.3f}\n")

    print("3. Is the gap explained by severity or scan quality?")
    g = d[d["label"] == 1]
    print("   severity mix of glaucoma eyes by race:")
    print(pd.crosstab(g["race"], g["severity"], normalize="index").round(3).to_string())
    print("\n   AUROC per race, healthy eyes vs glaucoma eyes of one severity only:")
    sev_rows = {}
    for r in RACES:
        h = d[(d["race"] == r) & (d["label"] == 0)]
        sev_rows[r] = {}
        for s in ["mild", "moderate", "severe"]:
            p = d[(d["race"] == r) & (d["label"] == 1) & (d["severity"] == s)]
            x = pd.concat([h, p])
            sev_rows[r][s] = roc_auc_score(x["label"], x["prob"]) if len(p) >= 5 else np.nan
    print(pd.DataFrame(sev_rows).T[["mild", "moderate", "severe"]].round(3).to_string())
    print("   glaucoma eyes per cell:")
    print(pd.crosstab(g["race"], g["severity"]).to_string())
    print("   (if Black is lower even at the same severity, severity mix is not the explanation)")
    print("\n   scan quality (zero_frac) by race:")
    print(d.groupby("race")["zero_frac"].agg(["mean", "median"]).round(3).to_string(), "\n")

    print("4. Calibration table by race (predicted vs observed, 5 equal-width bins)")
    d["bin"] = pd.cut(d["prob"], [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    print(d.pivot_table(index="bin", columns="race", values=["prob", "label"], aggfunc="mean",
                        observed=True).round(2).to_string(), "\n")

    print(f"5. Does {a.model} help any group? Paired AUROC difference vs each reference")
    for ref in a.refs:
        e = ens(ref, a.split)
        for r in ["all"] + RACES:
            x = d if r == "all" else d[d["race"] == r]
            y = e if r == "all" else e[e["race"] == r]
            diff, lo, hi, p = paired_diff(x, y)
            print(f"   vs {ref:15s} {r:6s} {diff:+.3f} [{lo:+.3f}, {hi:+.3f}]  p {p:.3f}")
        print()

    print("6. Is the gap in every input? AUROC by race for each single-input model")
    auc_tab, healthy = {}, {}
    for m in a.parts + [a.model]:
        e = d[["filename", "race", "label"]] if m == a.model else ens(m, a.split)
        e = e.merge(d[["filename", "prob"]], on="filename") if m == a.model else e
        auc_tab[m] = {r: roc_auc_score(x["label"], x["prob"]) for r, x in e.groupby("race")}
        healthy[m] = e[e["label"] == 0].groupby("race")["prob"].mean()
    print(pd.DataFrame(auc_tab).round(3).to_string())
    print("\n   mean predicted probability for healthy eyes (higher = more glaucoma-like):")
    print(pd.DataFrame(healthy).round(3).to_string())
    print("   (if every input is lower for the same group, fusing them cannot close the gap)\n")

    d.drop(columns="bin").to_csv(f"results/fairness_{a.model}_{a.split}.csv", index=False)


if __name__ == "__main__":
    main()