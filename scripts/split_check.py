import argparse

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATS = ["vcdr", "cdr_area", "hcdr", "rim_px", "rnfl_mean", "rnfl_p10",
         "ring_mean", "ring_sup", "ring_inf", "ring_horiz", "si_asym", "age"]

def load(root):
    m = pd.read_csv(f"{root}/meta.csv")
    for name in ["structural_features", "rnflt_features", "quality"]:
        m = m.merge(pd.read_csv(f"{root}/{name}.csv"), on="filename", how="left")
    return m

def make_model(kind, seed=0):
    if kind == "logreg":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(max_iter=2000))
    return make_pipeline(SimpleImputer(strategy="median"),
                         HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05,
                                                        max_iter=300, random_state=seed))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/processed")
    ap.add_argument("--model", default="logreg", choices=["logreg", "gboost"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    m = load(args.root)

    print("1. What is in each split")
    desc = m.groupby("split").agg(n=("label", "size"), glaucoma_rate=("label", "mean"),
                                  age=("age", "mean"), md=("md", "mean"),
                                  zero_frac_mean=("zero_frac", "mean"),
                                  zero_frac_median=("zero_frac", "median"))
    print(desc.round(3).to_string(), "\n")
    print("patients by race:")
    print(pd.crosstab(m["split"], m["race"]).to_string(), "\n")
    print("glaucoma rate by race:")
    print(m.pivot_table(index="split", columns="race", values="label", aggfunc="mean").round(3).to_string())
    print("(md is more negative = worse vision loss; a split with worse md has more severe, "
          "usually easier, glaucoma cases)\n")
    g = m[m["label"] == 1]
    sev = pd.cut(g["md"], [-np.inf, -12, -6, np.inf], labels=["severe (md<-12)", "moderate", "mild (md>-6)"])
    print("glaucoma eyes by severity (share within split):")
    print(pd.crosstab(g["split"], sev, normalize="index").round(3).to_string(), "\n")
    print("mean md, healthy (0) vs glaucoma (1):")
    print(m.pivot_table(index="split", columns="label", values="md", aggfunc="mean").round(2).to_string(), "\n")

    tr, va, te = (m[m["split"] == s] for s in ["train", "val", "test"])
    model = make_model(args.model).fit(tr[FEATS], tr["label"])
    val_auc = roc_auc_score(va["label"], model.predict_proba(va[FEATS])[:, 1])
    test_auc = roc_auc_score(te["label"], model.predict_proba(te[FEATS])[:, 1])
    print(f"2. Official split ({args.model}, trained on train)")
    print(f"   val AUROC {val_auc:.3f}   test AUROC {test_auc:.3f}   gap {test_auc - val_auc:+.3f}\n")

    pool = pd.concat([tr, va], ignore_index=True)
    strata = pool["label"].astype(str) + "_" + pool["race"].astype(str)

    cv = RepeatedStratifiedKFold(n_splits=args.folds, n_repeats=args.repeats, random_state=0)
    fold_auc, fold_test_auc = [], []

    for k, (i_tr, i_ho) in enumerate(cv.split(pool, strata)):
        f = make_model(args.model, seed=k).fit(pool.iloc[i_tr][FEATS], pool.iloc[i_tr]["label"])
        ho = pool.iloc[i_ho]
        fold_auc.append(roc_auc_score(ho["label"], f.predict_proba(ho[FEATS])[:, 1]))
        fold_test_auc.append(roc_auc_score(te["label"], f.predict_proba(te[FEATS])[:, 1]))

    fa, ft = np.array(fold_auc), np.array(fold_test_auc)
    lo, hi = np.percentile(fa, [5, 95])

    print(f"3. Repeated {args.folds}-fold CV on train + val ({len(pool)} patients, {len(fa)} folds,"
          f" about {len(pool) // args.folds} held out each time)")

    print(f"   held-out AUROC: mean {fa.mean():.3f}  std {fa.std():.3f}  "
          f"range [{fa.min():.3f}, {fa.max():.3f}]  middle 90% [{lo:.3f}, {hi:.3f}]")

    print(f"   same fold models on the fixed test set: mean {ft.mean():.3f}  std {ft.std():.3f}")

    n_ho = len(pool) / args.folds          # patients per held-out fold: the size fa.std() was measured at

    for name, auc, n in [("val", val_auc, len(va)), ("test", test_auc, len(te))]:
        half = 1.645 * fa.std() * np.sqrt(n_ho / n)
        lo_n, hi_n = fa.mean() - half, fa.mean() + half
        verdict = "inside" if lo_n <= auc <= hi_n else "OUTSIDE"
        print(f"   official {name} AUROC {auc:.3f} is {verdict} the expected 90% band for "
              f"{n} patients [{lo_n:.3f}, {hi_n:.3f}]")

    print("   inside = the gap is ordinary split-to-split noise; OUTSIDE = that split really "
          "differs (check part 1: glaucoma rate, md, race mix, zero_frac)")


if __name__ == "__main__":
    main()