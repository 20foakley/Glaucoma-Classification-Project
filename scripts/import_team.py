"""Import teammates' results so plot_results.py can show them next to ours.

Reads from the teammates' branches (run `git fetch` first):
  origin/mlp-cnn-fusion  Freddy: tab MLP / XGBoost (with and without age), frozen RNFLT CNN + tab MLP
                         embedding fusion. Per-eye predictions and per-race AUROC with 95% CI.
  origin/cnn             Veda: 2D RNFLT ResNet-18, 5-seed ensemble. Only summary numbers are committed
                         (no per-eye predictions), so it has no per-race CI and no calibration / ROC curve.

Writes:
  results/team_results.csv                      one row per model, columns as in summary_ref_*.csv
  results/preds/team_*_seed0_{val,test}.csv     per-eye predictions in our format (single fits = seed0)

All teammate models were scored on the same official split; the script checks the test eyes and
labels match ours.
"""
import io, json, subprocess
import pandas as pd

FREDDY, VEDA = "origin/mlp-cnn-fusion", "origin/cnn"
RACES = {"Asian": "asian", "Black": "black", "White": "white"}
VEDA_RACES = {"Asian": "asian", "Black or African American": "black", "White or Caucasian": "white"}

# id, name, family, owner, results file, model name in that file, predictions file
FREDDY_MODELS = [
    ("team_tab_mlp", "Single: Tab MLP", "Single modality",
     "mlp_xgboost_results.csv", "MLP | RNFLT + age", "mlp_xgboost_predictions.csv"),
    ("team_tab_xgb", "Single: Tab XGBoost", "Single modality",
     "mlp_xgboost_results.csv", "XGBoost | RNFLT + age", "mlp_xgboost_predictions.csv"),
    ("team_tab_mlp_noage", "Single: Tab MLP, no age", "Single modality",
     "mlp_xgboost_results.csv", "MLP | RNFLT only (no age)", "mlp_xgboost_predictions.csv"),
    ("team_tab_xgb_noage", "Single: Tab XGBoost, no age", "Single modality",
     "mlp_xgboost_results.csv", "XGBoost | RNFLT only (no age)", "mlp_xgboost_predictions.csv"),
    ("team_concat", "Concat: RNFLT + Tab", "Learned fusion",
     "mlp_cnn_fusion_results.csv", "Frozen ResNet-18 + tabular MLP embedding fusion",
     "mlp_cnn_fusion_predictions.csv"),
]


def show(ref, path):
    return subprocess.check_output(["git", "show", f"{ref}:{path}"]).decode()


def main():
    ours = pd.read_csv("results/preds/cnn3d_seed0_test.csv")
    extra = pd.concat(pd.read_csv(f"results/preds/cnn3d_seed0_{sp}.csv") for sp in ["val", "test"])
    extra = extra[["filename", "md", "zero_frac"]]
    rows = []
    for mid, name, fam, res_f, res_m, pred_f in FREDDY_MODELS:
        res = pd.read_csv(io.StringIO(show(FREDDY, res_f)))
        res = res[(res.model == res_m) & (res.split == "Test")].set_index("race")
        r = dict(model=mid, name=name, family=fam, owner="Freddy", n_seeds=1,
                 ens_test_auc=res.AUROC["Overall"], ci_lo=res.AUROC_CI_95_Lower["Overall"],
                 ci_hi=res.AUROC_CI_95_Upper["Overall"], ens_test_ece=res.ECE_10_bins["Overall"])
        for race, key in RACES.items():
            r[f"auc_{key}"] = res.AUROC[race]
            r[f"{key}_lo"], r[f"{key}_hi"] = res.AUROC_CI_95_Lower[race], res.AUROC_CI_95_Upper[race]
        r["source"] = f"{FREDDY}:{res_f} ({res_m})"
        rows.append(r)

        p = pd.read_csv(io.StringIO(show(FREDDY, pred_f)))
        if "model" in p:
            p = p[p.model == res_m]
        for split, ours_split in [("Test", "test"), ("Validation", "val")]:
            d = p[p.split == split].rename(columns={"probability": "prob"})
            d = d[["filename", "prob", "label", "race"]].merge(extra, on="filename", how="left")
            if ours_split == "test":
                chk = d.merge(ours[["filename", "label"]], on="filename", suffixes=("", "_ours"))
                assert len(chk) == len(ours) == len(d), f"{mid}: test eyes differ from ours"
                assert (chk.label == chk.label_ours).all(), f"{mid}: test labels differ from ours"
            d.to_csv(f"results/preds/{mid}_seed0_{ours_split}.csv", index=False)

    ens = json.loads(show(VEDA, "results/runs_full_test/ensemble_test.json"))["ensemble"]
    r = dict(model="team_rnflt_cnn", name="Single: RNFLT CNN", family="Single modality", owner="Veda",
             n_seeds=5, ens_test_auc=ens["auroc"], ci_lo=0.820, ci_hi=0.872, ens_test_ece=ens["ece"])
    for race, key in VEDA_RACES.items():
        r[f"auc_{key}"], r[f"{key}_lo"], r[f"{key}_hi"] = ens[f"auroc_{race}"], None, None
    r["source"] = f"{VEDA}:results/runs_full_test/ensemble_test.json (AUROC, ECE) and README (overall CI)"
    rows.append(r)

    pd.DataFrame(rows).to_csv("results/team_results.csv", index=False)
    print(pd.DataFrame(rows)[["model", "owner", "ens_test_auc", "auc_asian", "auc_black", "auc_white"]])


if __name__ == "__main__":
    main()
