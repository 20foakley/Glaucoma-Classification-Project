# Glaucoma-Classification-Project (GRAFT)

Glaucoma detection on the **Harvard-GF** dataset with **attention fusion**, **uncertainty / calibration**, and **fairness** analysis.

The goal is not only to classify glaucoma vs. no glaucoma, but also to answer:

1. **Trust** – when the model combines several inputs (RNFLT map, OCT, tabular features), which one does it rely on for each patient?
2. **Uncertainty** – how sure is the model, and is that confidence honest (calibration, ECE)?
3. **Fairness** – does it work equally well for Asian, Black, and White patients?

---

## Dataset: Harvard-GF

- 3,300 patients, one eye each, one `.npz` file per patient.
- Official split (from `ReadMe/data_summary.csv`, column `use`): **train 2,100 / val 300 / test 900**.
- Glaucoma rate ≈ 52% / 59% / 54% (train / val / test), so classes are roughly balanced.
- No fundus photos. Each file contains:

| Key | Shape | Meaning |
|---|---|---|
| `oct_bscans` | (200, 200, 200) uint8 | 3D OCT volume. **B-scans = axis 0, depth = axis 1** |
| `rnflt` | (200, 200) float | RNFL thickness map (µm) |
| `md` | scalar | Visual field mean deviation |
| `tds` | (52,) | Visual field total deviation values |
| `glaucoma` | scalar | Label (1 = glaucoma) |
| `race`, `male`, `hispanic`, `language`, `maritalstatus`, `age` | scalar | Demographics |

Download (requires a Hugging Face account and accepting the dataset terms):

```bash
hf auth login
hf download harvardairobotics/Harvard-GF --repo-type dataset --local-dir data/raw/harvard_gf
```

Then unzip `dataset.zip` inside `data/raw/harvard_gf/` so the files sit in `Dataset/Training/`, `Dataset/Validation/`, `Dataset/Test/`.

---

## Rules every model must follow

| Rule | Why |
|---|---|
| **Never use `md` or `tds` as model inputs.** | The glaucoma label was defined from the visual field test, so these leak the answer. Use them only for analysis (e.g. mild / moderate / severe groups). |
| **Never use `race` as a model input.** | It is a shortcut (Black patients have a higher glaucoma rate). Use it only for per-group fairness metrics. |
| **Use the official split. Touch `test` once, at the end.** | Avoid leakage and overfitting to the test set. |
| **Compute normalization stats from training data only.** | Avoid leakage and overfitting to the test set. |
| **Report AUROC, ECE, and AUROC per race.** | So all models are comparable. Use AUROC (not AUPRC) across races, because glaucoma prevalence differs between groups. |
| **Train 5 seeds per model (deep ensemble).** | Ensemble disagreement is our uncertainty estimate. |

---

## Pipeline

Run from the repo root. Scripts that import `src` need `PYTHONPATH=.` (or use `python -m scripts.<name>`).

| Step | Command | Output |
|---|---|---|
| 1. Inspect raw files | `python scripts/inspect_data.py` | Keys, shapes, dtypes, CSV summary |
| 2. Visualize OCT axes | `python scripts/view_oct.py` | `results/oct_axes.png`, `results/oct_mean_projections.png` |
| 3. Preprocess (≈40 s) | `python scripts/preprocess.py` | `data/processed/` arrays + `meta.csv` |
| 4. Check RNFLT values | `python scripts/check_rnflt.py` | Percentiles, `results/rnflt_negative_codes.png` |
| 5. Cup-to-disc ratio | `python scripts/compute_cdr.py` | `structural_features.csv` |
| 6. RNFL features | `python scripts/compute_rnflt_features.py` | `rnflt_features.csv` |
| 7. Scan quality | `python scripts/compute_quality.py` | `quality.csv` |
| 8. Test dataset class | `python -m scripts.test_dataset` | Shape checks |
| 9. Feature baselines | `PYTHONPATH=. python scripts/baseline_features.py` | Val metrics, `results/preds/logreg_{all12,no_age}_seed0_val.csv` |
| 10. Train one model, one seed | `PYTHONPATH=. python scripts/train_fusion.py --fusion single --branches rnflt --seed 0` | `results/preds/single_rnflt_seed0_{val,test}.csv`, `results/checkpoints/single_rnflt_seed0.pt` |
| 11. Late fusion | `python scripts/late_fusion.py --inputs single_rnflt single_tab --name late_rnflt+tab` | `results/preds/late_rnflt+tab_seed{k}_{val,test}.csv` |
| 12. Results table | `PYTHONPATH=. python scripts/summarize.py --ref single_tab --out results/summary_ref_tab.csv` | One row per model: AUROC with 95% CI, ECE, per-race AUROC, paired test vs `--ref` |
| 13. Import 3D OCT CNN predictions | `python scripts/import_cnn_3d.py` | `results/preds/cnn3d_seed{k}_{val,test}.csv` |
| 14. Split check | `PYTHONPATH=. python scripts/split_check.py --model logreg` | Split description, severity mix, repeated CV noise band (`results/split_check_*.txt`) |
| 15. Gate analysis | `PYTHONPATH=. python scripts/analyze_gates.py --model gmu_rnflt+tab --split val` | Gates vs uncertainty, severity, scan quality, race, within label (`results/gates_*.txt`) |
| 16. Input ablation | `PYTHONPATH=. python scripts/ablate_inputs.py --model gmu_rnflt+tab --split val` | Reliance on each input vs the gates (`results/ablate_*.txt`) |

Steps 5–7 must run before `GFDataset` can be used.

### Fusion pipeline (steps 10–12)

Every model is trained with `train_fusion.py`, so models with different inputs and fusion heads use the same data, split, recipe, output format and evaluation.

| File | What it does |
|---|---|
| `src/models/branch_encoders.py` | One encoder per input: ResNet-18 from scratch for `rnflt` (1 channel), MLP for `tab` (12 features) |
| `src/models/fusion.py` | `FusionModel`: the encoders plus a fusion head: `single`, `concat` (project each branch to 128, concatenate, MLP) or `gmu` (gated multimodal unit: a softmax gate weights each branch's 128-d projection; gates saved as `gate_<branch>`). `--p_drop` randomly drops a branch during training (modality dropout) |
| `scripts/train_fusion.py` | Trains encoders and head end to end for one seed; writes val/test predictions and a checkpoint |
| `scripts/late_fusion.py` | Averages the probabilities of already trained models, seed by seed |
| `scripts/summarize.py` | Seed mean ± SD, seed-ensemble AUROC with 95% bootstrap CI, ECE, per-race AUROC, paired bootstrap test against `--ref` |

Training recipe (same for every model, from the 2D RNFLT CNN): AdamW, lr 3e-4, weight decay 1e-4, cosine schedule stepped per epoch, batch 32, 15 epochs, **last epoch kept** (val is only monitored, it never picks the model), random shifts of up to 8 px for images (no flips or rotations). `--early_stop` keeps the best-val epoch instead.

Run 5 seeds of each model, then late fusion and the summary:

```bash
for s in 0 1 2 3 4; do
  PYTHONPATH=. python scripts/train_fusion.py --fusion single --branches rnflt --seed $s
  PYTHONPATH=. python scripts/train_fusion.py --fusion single --branches tab   --seed $s
  PYTHONPATH=. python scripts/train_fusion.py --fusion concat --branches rnflt tab --seed $s
  PYTHONPATH=. python scripts/train_fusion.py --fusion gmu    --branches rnflt tab --seed $s
done
python scripts/late_fusion.py --inputs single_rnflt single_tab --name late_rnflt+tab
PYTHONPATH=. python scripts/summarize.py --ref late_rnflt+tab   --out results/summary_ref_late.csv
PYTHONPATH=. python scripts/summarize.py --ref concat_rnflt+tab --out results/summary_ref_concat.csv
PYTHONPATH=. python scripts/summarize.py --ref single_tab       --out results/summary_ref_tab.csv
PYTHONPATH=. python scripts/summarize.py --ref single_rnflt     --out results/summary_ref_rnflt.csv
```

Each summary file has the same rows; only the paired-test columns (`diff_vs_ref`, `p_vs_ref`) change with `--ref`. Each run takes about 1–2 minutes.

Modality-dropout GMU (`gmu_rnflt+tab_pd15`): add `--p_drop 0.15` to the GMU line. Its prediction files also contain `prob_no_<branch>`.

### 3D OCT CNN (step 13)

The 3D CNN (r3d_18 on 64×64×64 OCT volumes, 5 seeds, same recipe with batch 8) is trained on the `cnn` branch with `train3d.py` / `predict3d.py`. Its per-patient probabilities are not in git; put them in `data/external/cnn3d/{val,test}/r3d_18_seed{k}_probs.npy`, then convert and fuse:

```bash
python scripts/import_cnn_3d.py
python scripts/late_fusion.py --inputs cnn3d single_tab              --name late_oct3d+tab
python scripts/late_fusion.py --inputs cnn3d single_rnflt            --name late_oct3d+rnflt
python scripts/late_fusion.py --inputs cnn3d single_rnflt single_tab --name late_oct3d+rnflt+tab
PYTHONPATH=. python scripts/summarize.py --ref late_rnflt+tab --out results/summary_ref_late.csv
PYTHONPATH=. python scripts/summarize.py --ref cnn3d          --out results/summary_ref_cnn3d.csv
```

Check: `cnn3d` should get ensemble test AUROC 0.853, matching the `cnn` branch.

### Gate analysis and input ablation (steps 15–16)

`analyze_gates.py` reads the GMU prediction files: gate weights by label, race, severity and scan quality (also within each label, since the gate tracks the label), per-seed correlations, and which uncertainty signal flags wrong predictions.

`ablate_inputs.py` tests whether the gates are faithful. It loads each checkpoint and scores every patient with one input replaced by its training-set mean (the mean RNFLT map, or the mean tabular vector); the model runs again, so the gate is recomputed. The **effect** of an input is |logit(full) − logit(without it)| and its **share** is that effect over the sum for all inputs. Comparing gate with share is a real test, unlike the `prob_no_<branch>` leave-one-out check from `--p_drop`, where share equals the gate by construction (the GMU head is linear after the gate). It also runs on concat (shares only).

```bash
for m in gmu_rnflt+tab gmu_rnflt+tab_pd15; do
  PYTHONPATH=. python scripts/analyze_gates.py --model $m --split val | tee results/gates_${m}_val.txt
done
for m in gmu_rnflt+tab gmu_rnflt+tab_pd15 concat_rnflt+tab; do
  PYTHONPATH=. python scripts/ablate_inputs.py --model $m --split val | tee results/ablate_${m}_val.txt
done
```

Develop on val; run `--split test` once at the end. The per-patient tables (`results/gates_*.csv`, `results/ablate_*.csv`) are git-ignored.

### Processed files (`data/processed/`)

| File | Shape | Content |
|---|---|---|
| `rnflt.npy` | (3300, 200, 200) float32 | RNFLT maps (raw values, cleaned at load time) |
| `oct_slices.npy` | (3300, 16, 200, 200) uint8 | 16 evenly spaced B-scans per patient |
| `oct_enface.npy` | (3300, 200, 200) float32 | En-face image (OCT averaged over depth) |
| `tds.npy` | (3300, 52) float32 | Visual field values (**analysis only**) |
| `meta.csv` | 3300 rows | Demographics, `md`, `label`, `split` (`train` / `val` / `test`) |
| `structural_features.csv` | 3300 rows | `cup_px`, `disc_px`, `cdr_area`, `vcdr` |
| `rnflt_features.csv` | 3300 rows | `hcdr`, `rim_px`, RNFL mean/p10, ring thickness (mean, sup, inf, horiz), `si_asym` |
| `quality.csv` | 3300 rows | `zero_frac`: share of missing RNFLT pixels (**analysis only**) |
| `rnflt_stats.json`, `tab_stats.json` | — | Normalization stats from train, created on first `GFDataset` use. Delete them if features change. |

RNFLT pixel values: `> 0` thickness (µm), `0` missing, `-1` disc rim, `-2` cup.

Rows are in the same order in every file.

## Using `GFDataset`

```python
from src.data.dataset import GFDataset, train_augment

train_ds = GFDataset("train", modalities=("rnflt", "tab"),
                     mask_channels="rim_cup", transform=train_augment)
val_ds   = GFDataset("val",   modalities=("rnflt", "tab"), mask_channels="rim_cup")
```

| Option | Values |
|---|---|
| `modalities` | any of `rnflt` (C×200×200), `oct` (16×200×200), `enface` (1×200×200), `tab` (12) |
| `mask_channels` | `none` (C=1), `rim_cup` (C=3), `rim_cup_valid` (C=4) |
| `transform` | `train_augment` for the train split only |

Each item also returns `label`, `race`, `md`, `zero_frac`, `filename`; `race` and `md` are for analysis, never model input.

## Results (val, n = 300)

| Model | AUROC | ECE | AUROC Asian / Black / White |
|---|---|---|---|
| Rule: vCDR | 0.685 | – | – |
| Rule: RNFL ring mean | 0.731 | – | – |
| Rule: RNFL inferior ring | 0.765 | – | – |
| Logistic regression (12 features) | 0.781 | 0.087 | 0.809 / 0.776 / 0.790 |
| Logistic regression (no age) | 0.784 | 0.098 | 0.790 / 0.773 / 0.801 |

Val AUROC is noisy (±≈0.05).

## Results (test, n = 900)

From `results/summary_ref_*.csv`. Deep models: 5 seeds each. "Ensemble" averages the 5 seeds' probabilities; CIs are 95% percentile bootstrap (2000 resamples).

| Model | Ensemble AUROC [95% CI] | ECE | Test AUROC, seed mean ± SD | Val AUROC, seed mean |
|---|---|---|---|---|
| Logistic regression (12 features) | 0.821 [0.794, 0.848] | 0.063 | – | 0.781 |
| Logistic regression (no age) | 0.808 [0.779, 0.836] | 0.070 | – | 0.784 |
| `single_rnflt` (ResNet-18 on RNFLT) | 0.842 [0.815, 0.867] | 0.069 | 0.835 ± 0.005 | 0.826 |
| `single_tab` (MLP on 12 features) | 0.844 [0.818, 0.868] | 0.074 | 0.842 ± 0.003 | 0.808 |
| `concat_rnflt+tab` (concatenation, end to end) | 0.855 [0.830, 0.879] | 0.058 | 0.850 ± 0.001 | 0.835 |
| `gmu_rnflt+tab` (GMU, end to end) | 0.860 [0.836, 0.885] | 0.032 | 0.851 ± 0.003 | 0.837 |
| `gmu_rnflt+tab_pd15` (GMU + modality dropout 0.15) | 0.859 [0.835, 0.884] | 0.039 | 0.853 ± 0.005 | 0.842 |
| `late_rnflt+tab` (average of the 2D RNFLT and tabular models) | 0.864 [0.840, 0.887] | 0.042 | 0.861 ± 0.002 | 0.843 |
| `cnn3d` (3D OCT CNN, r3d_18, `cnn` branch) | 0.853 [0.829, 0.876] | **0.028** | 0.850 ± 0.005 | 0.861 |
| `late_oct3d+rnflt` (3D + 2D, images only) | 0.864 [0.840, 0.886] | 0.036 | 0.860 ± 0.003 | 0.865 |
| `late_oct3d+tab` (3D + tabular) | 0.867 [0.844, 0.889] | 0.070 | 0.865 ± 0.003 | 0.857 |
| **`late_oct3d+rnflt+tab`** (3D + 2D + tabular) | **0.872 [0.848, 0.894]** | 0.050 | **0.869 ± 0.003** | **0.866** |

Paired bootstrap tests (same 900 patients):

| Comparison | AUROC difference [95% CI] | p |
|---|---|---|
| late fusion − `single_tab` | +0.020 [+0.004, +0.036] | 0.016 |
| late fusion − `single_rnflt` | +0.022 [+0.013, +0.032] | < 0.001 |
| GMU − `single_tab` | +0.016 [−0.003, +0.035] | 0.093 |
| GMU − `single_rnflt` | +0.018 [+0.005, +0.032] | 0.002 |
| concat − `single_tab` | +0.011 [−0.008, +0.031] | 0.29 |
| concat − `single_rnflt` | +0.013 [+0.002, +0.025] | 0.024 |
| GMU − concat | +0.005 [−0.003, +0.013] | 0.22 |
| GMU − late fusion | −0.004 [−0.014, +0.006] | 0.45 |
| concat − late fusion | −0.009 [−0.018, 0.000] | 0.061 |
| 3D + 2D + tab − late fusion (2D + tab) | +0.008 [+0.002, +0.014] | 0.011 |
| 3D + tab − late fusion (2D + tab) | +0.003 [−0.011, +0.017] | 0.67 |
| 3D + 2D − late fusion (2D + tab) | 0.000 [−0.009, +0.008] | 0.98 |
| 3D + 2D + tab − `cnn3d` | +0.019 [+0.007, +0.031] | 0.003 |
| 3D + tab − `cnn3d` | +0.014 [+0.004, +0.023] | 0.006 |
| 3D + 2D − `cnn3d` | +0.011 [−0.002, +0.023] | 0.099 |
| `cnn3d` − late fusion (2D + tab) | −0.011 [−0.029, +0.006] | 0.21 |
| `single_tab` − `single_rnflt` | +0.002 [−0.022, +0.028] | 0.87 |
| logistic regression (12) − `single_tab` | −0.023 [−0.037, −0.010] | 0.002 |

AUROC by race (ensemble, test):

| Model | Asian | Black | White |
|---|---|---|---|
| `single_rnflt` | 0.866 | 0.787 | 0.852 |
| `single_tab` | 0.880 | 0.790 | 0.868 |
| `concat_rnflt+tab` | 0.885 [0.848, 0.922] | 0.795 [0.744, 0.843] | 0.875 [0.836, 0.910] |
| `gmu_rnflt+tab` | 0.888 [0.849, 0.926] | 0.804 [0.755, 0.851] | 0.871 [0.830, 0.906] |
| `gmu_rnflt+tab_pd15` | 0.891 [0.854, 0.927] | 0.810 [0.762, 0.856] | 0.862 [0.819, 0.898] |
| `late_rnflt+tab` | 0.892 [0.854, 0.926] | 0.803 [0.753, 0.849] | 0.885 [0.847, 0.918] |
| `cnn3d` | 0.873 [0.833, 0.910] | 0.804 [0.753, 0.851] | 0.872 [0.828, 0.908] |
| `late_oct3d+rnflt` | 0.888 [0.848, 0.925] | 0.807 [0.757, 0.853] | 0.882 [0.843, 0.915] |
| `late_oct3d+tab` | 0.894 [0.857, 0.928] | 0.809 [0.760, 0.854] | 0.893 [0.852, 0.926] |
| `late_oct3d+rnflt+tab` | 0.899 [0.861, 0.932] | 0.812 [0.763, 0.858] | 0.894 [0.856, 0.926] |

GMU gate weights (test, 5 seeds pooled):

| Group | mean `gate_rnflt` (`gate_tab` = 1 − this) |
|---|---|
| All patients | 0.45–0.59 per seed |
| Glaucoma / healthy | 0.73 / 0.30 |
| Asian / Black / White | 0.50 / 0.60 / 0.49 |

### Gates vs actual reliance (val, n = 300, 5 seeds)

From `results/ablate_*_val.txt` and `results/gates_*_val.txt`. "Without X": input X replaced by its training-set mean. Test has not been run yet.

| | GMU | GMU + modality dropout | Concat |
|---|---|---|---|
| Val AUROC, full model | 0.837 | 0.842 | 0.835 |
| without RNFLT | **0.717** | 0.796 | 0.800 |
| without tabular | 0.823 | 0.833 | 0.807 |
| Actual RNFLT share of the effect | 0.82 | 0.77 | 0.64 |
| Mean `gate_rnflt` | 0.56 | 0.73 | – |
| Spearman(gate, share), per-seed mean ± SD | 0.45 ± 0.20 | 0.41 ± 0.13 | – |
| … healthy eyes only | **0.07** ± 0.19 | 0.32 ± 0.21 | – |
| … glaucoma eyes only | 0.67 ± 0.15 | 0.59 ± 0.08 | – |
| Mean \|gate − share\| | 0.33 | 0.19 | – |
| Mean `gate_rnflt` after RNFLT is removed | 0.56 → 0.77 (more weight on the removed input) | 0.73 → 0.54 (weight moves away) | – |

Mean `gate_rnflt` vs actual RNFLT share, by race (plain GMU, val):

| | Healthy: gate | Healthy: share | Glaucoma: gate | Glaucoma: share |
|---|---|---|---|---|
| Asian | 0.29 | 0.83 | 0.70 | 0.84 |
| Black | **0.43** | 0.83 | 0.75 | 0.85 |
| White | 0.29 | 0.76 | 0.73 | 0.79 |

Uncertainty (plain GMU, val): prediction entropy flags wrong predictions with AUROC 0.75, gate entropy 0.70, seed disagreement 0.69. Within glaucoma eyes the gate tracks prediction confidence (Spearman with entropy −0.83); within healthy eyes it does not (+0.13).

The ablation replaces an input with an average the model never saw in training, so "effect" partly measures the model's reaction to an unusual input; the comparison between models and between gate and share is still like for like.

Takeaways:

- **Best model: late fusion of all three inputs** (3D OCT + 2D RNFLT + tabular), 0.872, a small but significant gain over 2D + tabular (+0.008, p = 0.011). Val agrees (0.866, the highest), so the choice does not rest on test.
- The 3D CNN can replace the 2D CNN: 3D + tab ≈ 2D + tab (p = 0.67). Adding the tabular features to the 3D CNN helps significantly (+0.014, p = 0.006); adding the 2D map to it does not quite (p = 0.099).
- Every fusion model significantly beats RNFLT alone; of the 2D models, only late fusion also significantly beats tabular alone.
- The learned fusion heads (GMU, concat) do not beat simply averaging separately trained models; GMU vs concat is not significant, and modality dropout does not change GMU's accuracy.
- Calibration: the 3D CNN alone is best (ECE 0.028); averaging it with the tabular model raises ECE (3D + tab 0.070).
- **GMU gates are not faithful explanations.** They are close to all-or-nothing and follow the predicted class (RNFLT for glaucoma-looking eyes, tabular for healthy-looking ones), but input ablation shows the plain GMU relies on RNFLT for about 80% of its decision in every group. For healthy eyes the gate (≈0.29) and the actual reliance (≈0.83) are unrelated (Spearman 0.07), and removing RNFLT moves the gate *towards* RNFLT.
- The higher `gate_rnflt` for healthy Black eyes (0.43 vs 0.29) does not correspond to any difference in actual reliance (share 0.83 for both), so it should not be read as the model treating Black patients differently.
- **Modality dropout** does not change accuracy but makes the model more robust to a missing RNFLT input (val AUROC 0.796 vs 0.717 without RNFLT) and brings the gates closer to actual reliance (mean gap 0.19 vs 0.33; the gate now moves away from a removed input). Agreement is still only moderate (Spearman ≈ 0.4).
- Concat uses the two inputs more evenly (RNFLT share 0.64); removing either costs about 0.03 val AUROC.
- The `prob_no_<branch>` leave-one-out agreement (Spearman 0.99) is built into the GMU's linear head and is not evidence of faithfulness.
- Every model is weakest for Black patients (≈0.80–0.81 vs ≈0.87–0.90), and fusion does not close that gap.
- The official test set is easier than held-out CV folds for both logistic regression and gradient boosting (`results/split_check_*.txt`), so absolute test AUROCs are likely a few points optimistic; model comparisons are paired on the same patients and unaffected.

## Repository layout

```
GRAFT-Glaucoma/
├── data/            # NOT in git: raw download + processed arrays
│   ├── raw/harvard_gf/
│   └── processed/
├── scripts/         # one-off scripts (inspect, preprocess, checks)
├── src/
│   ├── data/dataset.py   # GFDataset: shared PyTorch Dataset
│   ├── eval/metrics.py   # AUROC, AUPRC, ECE, per-race AUROC
│   ├── models/           # CNN, MLP, fusion models
│   └── utils/            # calibration, fairness helpers
├── configs/         # experiment configs (YAML)
├── notebooks/       # exploration (clear outputs before committing)
├── results/         # figures, summary_ref_*.csv, *.txt analysis summaries; preds/, checkpoints/,
│                    #   gates_*.csv and ablate_*.csv are per-patient and git-ignored
├── weights/         # NOT in git: pretrained weights (e.g. RETFound)
└── requirements.txt
```

---
