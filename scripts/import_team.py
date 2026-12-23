import io, json, subprocess
import numpy as np
import pandas as pd
from src.eval.bootstrap import auc_ci
from src.eval.metrics import ece

FREDDY, VEDA = "origin/mlp-cnn-fusion", "origin/cnn"
VEDA_PREDS = "data/external/cnn2d"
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
            d = p.loc[p["split"] == split].rename(columns={"probability": "prob"})
            d = d[["filename", "prob", "label", "race"]].merge(extra, on="filename", how="left")
            if ours_split == "test":
                chk = d.merge(ours[["filename", "label"]], on="filename", suffixes=("", "_ours"))
                assert len(chk) == len(ours) == len(d), f"{mid}: test eyes differ from ours"
                assert (chk.label == chk.label_ours).all(), f"{mid}: test labels differ from ours"
            d.to_csv(f"results/preds/{mid}_seed0_{ours_split}.csv", index=False)

    meta = pd.read_csv("data/processed/meta.csv")
    meta = meta.merge(extra.loc[:, ["filename", "zero_frac"]], on="filename", how="left")
    for split in ["val", "test"]:
        m = meta.loc[meta["split"] == split].sort_values("filename").reset_index(drop=True)
        for s in range(5):
            probs = np.load(f"{VEDA_PREDS}/{split}/resnet18_seed{s}_probs.npy")
            assert len(probs) == len(m), (split, s, len(probs), len(m))
            m.assign(prob=probs)[["filename", "prob", "label", "race", "md", "zero_frac"]].to_csv(
                f"results/preds/team_rnflt_cnn_seed{s}_{split}.csv", index=False)
    e = pd.concat(pd.read_csv(f"results/preds/team_rnflt_cnn_seed{s}_test.csv") for s in range(5))
    e = e.groupby("filename").agg(prob=("prob", "mean"), label=("label", "first"),
                                  race=("race", "first")).reset_index()
    ens = json.loads(show(VEDA, "results/runs_full_test/ensemble_test.json"))["ensemble"]
    auc, lo, hi = auc_ci(e)
    assert abs(auc - ens["auroc"]) < 1e-6, "RNFLT CNN predictions do not reproduce Veda's AUROC"
    r = dict(model="team_rnflt_cnn", name="Single: RNFLT CNN", family="Single modality", owner="Veda",
             n_seeds=5, ens_test_auc=auc, ci_lo=lo, ci_hi=hi, ens_test_ece=ece(e.label, e.prob))
    for race, key in VEDA_RACES.items():
        r[f"auc_{key}"], r[f"{key}_lo"], r[f"{key}_hi"] = auc_ci(e[e.race == key])
    r["source"] = f"{VEDA_PREDS} (5-seed probabilities from Veda, checked against {VEDA}:ensemble_test.json)"
    rows.append(r)

    pd.DataFrame(rows).to_csv("results/team_results.csv", index=False)
    print(pd.DataFrame(rows)[["model", "owner", "ens_test_auc", "auc_asian", "auc_black", "auc_white"]])


if __name__ == "__main__":
    main()
