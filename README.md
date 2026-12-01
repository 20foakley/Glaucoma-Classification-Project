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
| 17. Fairness | `PYTHONPATH=. python scripts/fairness.py` | Per-race AUROC, calibration, error rates at a val threshold, severity-matched AUROC, per-race paired tests (`results/fairness_*.txt`) |
| 18. Uncertainty | `PYTHONPATH=. python scripts/uncertainty.py` | Which signal flags wrong predictions, accuracy when abstaining, who gets deferred (`results/uncertainty_*.txt`) |
| 19. Figures | `PYTHONPATH=. python scripts/plot_results.py` | Report (PDF + PNG) and slide (PNG) versions of every figure in `results/figs/{report,slides}/` |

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

### Repeated random-split evaluation

To compare late fusion of the RNFLT 2D CNN and tabular model with the
end-to-end GMU fusion model across fresh partitions, run:

```bash
python -m scripts.evaluate_random_splits
```

The sweep creates five reproducible splits (seeds 42–46), stratified by race and
glaucoma label, with 2,100/300/900 train/validation/test patients per split.
For every split and model seed (0–4), it trains the RNFLT CNN, tabular model,
and `gmu_rnflt+tab` model; `late_rnflt+tab` averages the predictions from the
first two. Validation and test predictions use the same fixed patient partition
for each split seed. Preprocessing statistics are fit using that split's
training data only, and the split manifest is saved.

Outputs are written under `results/random_split_sweep_2d/`:

- `random_split_fusion_metrics.csv`: AUROC, stratified 95% bootstrap CI, ECE,
  and sample counts by model, split seed, model seed, validation/test, and race.
- `random_split_fusion_val_test_gaps.csv`: per-run test-minus-validation AUROC
  and a patient-bootstrap interval and p-value for that gap; p-values are
  Holm-adjusted within each model/race across runs.
- `random_split_fusion_split_summary.csv`: metrics averaged across model seeds
  for each split.
- `random_split_fusion_race_gaps.csv`: descriptive validation/test AUROC range
  between the highest- and lowest-performing race for each split.
- `random_split_fusion_summary.csv`: validation/test AUROC and test-minus-val
  gap means, with between-split standard deviations.
- `figures/`: five presentation figures saved as PNG and PDF, including AUROC
  and calibration by race, race AUROC profiles/ranges, and validation–test
  AUROC gaps.

The validation–test bootstrap resamples the two cohorts independently; its
two-sided p-value uses the null-centered bootstrap gap distribution and is
exploratory. The Holm correction controls multiple comparisons within each
model/race group. Random splits reuse some patients across different split
seeds, so split/model-seed runs are not independent replications. Race AUROC
ranges are descriptive and are not themselves a test of statistical
significance. Interpret these summaries alongside sample counts and confidence
intervals; do not treat them as clinical or causal conclusions.

Pass `--split-seeds` or `--model-seeds` to change the repeated seeds, and
`--epochs` to change training duration. The runner prepares missing CSV feature
tables from `data_summary.csv` and the existing row-aligned RNFLT maps. The
seed-42 split is checked against the existing `random_split.csv` manifest.
For a Colab GPU workflow, see [evaluation/random_split_fusion_colab.ipynb](./evaluation/random_split_fusion_colab.ipynb).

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

The same loops with `--split test` (and `_test.txt` file names) give the final numbers below. The per-patient tables (`results/gates_*.csv`, `results/ablate_*.csv`) are git-ignored.

### Fairness and uncertainty (steps 17–18)

Both run on the best model, `late_oct3d+rnflt+tab`, using the prediction files only (no training). Any decision threshold is chosen on **val** (Youden's J) and then applied to test.

`fairness.py` reports, per race: AUROC with CI, ECE, mean predicted probability vs the glaucoma rate, TPR / FNR / FPR / PPV at the val threshold, a within-group bootstrap CI for each group's AUROC gap vs everyone else, AUROC at matched severity (healthy eyes vs glaucoma eyes of one severity), scan quality, a calibration table, paired tests per race against `--refs` (default `late_rnflt+tab cnn3d`), and AUROC by race for each single-input model the fusion averages (`--parts`, default `cnn3d single_rnflt single_tab`).

`uncertainty.py` compares four signals for flagging wrong predictions: prediction **entropy**, **margin** (distance to the val threshold), **seed_sd** (disagreement across the 5 seeds) and **modality_sd** (disagreement between the 3D, RNFLT and tabular models). The best signal is picked on val and reported on test, together with accuracy and AUROC when the model abstains on the most uncertain cases, and the share of each race deferred.

```bash
PYTHONPATH=. python scripts/fairness.py    | tee results/fairness_late_oct3d+rnflt+tab_test.txt
PYTHONPATH=. python scripts/uncertainty.py | tee results/uncertainty_late_oct3d+rnflt+tab_test.txt
```

`uncertainty.py` imports helpers from `scripts/fairness.py`, so it also needs `PYTHONPATH=.`. The per-patient tables (`results/fairness_*.csv`, `results/uncertainty_*.csv`) are git-ignored.

### Figures (step 19)

`plot_results.py` draws every figure twice, in `results/figs/report/` (5.5 in wide to match the NeurIPS text width, PDF + PNG, for the LaTeX report) and `results/figs/slides/` (larger fonts, PNG, for the deck). `--style report` or `--style slides` draws only one set. It reads `results/summary_ref_cnn3d.csv`, the test prediction files, and the per-patient `results/ablate_*_test.csv` tables, so run steps 12 and 16 (on test) first.

| File | Shows |
|---|---|
| `auroc_ci` | Test AUROC with 95% CI for every model, coloured by family |
| `auroc_by_race` | AUROC with CI per race for every model |
| `roc` | ROC curves of the headline models |
| `calibration` | Reliability diagrams with ECE for six models |
| `gate_vs_reliance` | GMU gate vs measured RNFLT reliance (ablation), healthy vs glaucoma, with and without modality dropout |
| `fairness` | Best model: TPR and FPR by race at the val threshold, and AUROC by race at matched severity |
| `risk_coverage` | Best model: error rate vs coverage for four uncertainty signals, and per race when abstaining by entropy (each race ranked separately) |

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

### Gates vs actual reliance (val n = 300 / test n = 900, 5 seeds)

From `results/ablate_*_{val,test}.txt` and `results/gates_*_{val,test}.txt`. "Without X": input X replaced by its training-set mean. AUROCs here are per-seed means. Every val finding repeats on test.

| | GMU (val / test) | GMU + modality dropout (val / test) | Concat (val / test) |
|---|---|---|---|
| AUROC, full model | 0.837 / 0.851 | 0.842 / 0.853 | 0.835 / 0.850 |
| without RNFLT | **0.717 / 0.746** | 0.796 / 0.824 | 0.800 / 0.827 |
| without tabular | 0.823 / 0.837 | 0.833 / 0.845 | 0.807 / 0.819 |
| Actual RNFLT share of the effect | 0.82 / 0.84 | 0.77 / 0.80 | 0.64 / 0.69 |
| Mean `gate_rnflt` | 0.56 / 0.53 | 0.73 / 0.71 | – |
| Spearman(gate, share), per-seed mean | 0.45 / 0.42 | 0.41 / 0.36 | – |
| … healthy eyes only | **0.07 / 0.04** | 0.32 / 0.30 | – |
| … glaucoma eyes only | 0.67 / 0.66 | 0.59 / 0.54 | – |
| Mean \|gate − share\| | 0.33 / 0.36 | 0.19 / 0.20 | – |
| Mean `gate_rnflt` after RNFLT is removed | 0.56 → 0.77 / 0.53 → 0.77 (more weight on the removed input) | 0.73 → 0.54 / 0.71 → 0.54 (weight moves away) | – |

Mean `gate_rnflt` vs actual RNFLT share, by race (plain GMU):

| | Healthy: gate (val / test) | Healthy: share | Glaucoma: gate | Glaucoma: share |
|---|---|---|---|---|
| Asian | 0.29 / 0.26 | 0.83 / 0.85 | 0.70 / 0.75 | 0.84 / 0.88 |
| Black | **0.43 / 0.39** | 0.83 / 0.83 | 0.75 / 0.73 | 0.85 / 0.87 |
| White | 0.29 / 0.28 | 0.76 / 0.81 | 0.73 / 0.69 | 0.79 / 0.82 |

The plain GMU's gate also differs between seeds (mean `gate_rnflt` 0.45–0.59 on test), and it rises with severity among glaucoma eyes (mild 0.66, moderate 0.72, severe 0.88, test). The scans with the most missing RNFLT pixels get the *highest* RNFLT gate and share (glaucoma eyes, worst quality quartile: gate 0.85, share 0.89, test), the opposite of what a reliability gate should do.

Uncertainty (plain GMU): prediction entropy flags wrong predictions with AUROC 0.75 (val) / 0.75 (test), seed disagreement 0.69 / 0.75, gate entropy 0.70 / 0.72. Within glaucoma eyes the gate tracks prediction confidence (Spearman with entropy −0.83 val, −0.84 test); within healthy eyes only weakly (+0.13 / +0.17).

### Fairness (best model `late_oct3d+rnflt+tab`, test)

From `results/fairness_late_oct3d+rnflt+tab_test.txt`. Test has 300 patients per race. Threshold 0.469 (Youden's J on val).

| | Glaucoma rate | AUROC [95% CI] | ECE | Mean predicted prob | TPR | FNR (missed) | FPR (false alarm) |
|---|---|---|---|---|---|---|---|
| Asian | 0.48 | 0.899 [0.861, 0.932] | 0.090 | 0.52 | 0.81 | 0.19 | 0.15 |
| Black | 0.63 | **0.812** [0.763, 0.858] | 0.053 | 0.60 | 0.80 | 0.21 | **0.30** |
| White | 0.52 | 0.894 [0.856, 0.926] | 0.106 | 0.53 | 0.80 | 0.20 | 0.19 |

AUROC gap vs everyone else (bootstrap within each group): Black −0.084 [−0.139, −0.033], Asian +0.042 [−0.007, +0.087], White +0.034 [−0.012, +0.077]. TPR differs by at most 0.011 between groups; FPR by 0.146.

AUROC at matched severity (healthy eyes vs glaucoma eyes of one severity, same race):

| | Mild | Moderate | Severe | Glaucoma eyes (mild / moderate / severe) |
|---|---|---|---|---|
| Asian | 0.863 | 0.878 | 0.990 | 64 / 45 / 35 |
| Black | **0.738** | **0.827** | 0.952 | 91 / 56 / 43 |
| White | 0.854 | 0.924 | 0.953 | 79 / 45 / 31 |

The severity mix is similar across races (44–51% mild), and so is scan quality (median `zero_frac` 0.024–0.025).

AUROC by race for each input of the late fusion, and the mean predicted probability for healthy eyes:

| | 3D OCT | RNFLT | Tabular | Fused | Healthy eyes: 3D / RNFLT / tabular prob |
|---|---|---|---|---|---|
| Asian | 0.873 | 0.866 | 0.880 | 0.899 | 0.32 / 0.28 / 0.39 |
| Black | 0.804 | 0.787 | 0.790 | 0.812 | **0.39 / 0.41** / 0.42 |
| White | 0.872 | 0.852 | 0.868 | 0.894 | 0.29 / 0.29 / 0.42 |

Does the best model help each group? (paired, test)

| | All | Asian | Black | White |
|---|---|---|---|---|
| vs `late_rnflt+tab` | +0.008 (p 0.011) | +0.007 (p 0.22) | +0.010 (p 0.11) | +0.009 (p 0.10) |
| vs `cnn3d` | +0.019 (p 0.003) | +0.026 (p 0.007) | +0.009 (p 0.45) | +0.022 (p 0.041) |

### Uncertainty (best model `late_oct3d+rnflt+tab`, test)

From `results/uncertainty_late_oct3d+rnflt+tab_test.txt`. 182 of 900 test predictions are wrong at the val threshold.

| Signal (AUROC for flagging wrong predictions) | Val | Test |
|---|---|---|
| Prediction entropy | **0.718** | **0.742** |
| Margin to the threshold | 0.701 | 0.738 |
| Disagreement between modalities (`modality_sd`) | 0.683 | 0.640 |
| Disagreement between seeds (`seed_sd`) | 0.573 | 0.661 |

Abstaining on the most uncertain cases by entropy:

| Coverage | Accuracy | AUROC | Share of Black patients deferred |
|---|---|---|---|
| 100% | 0.798 | 0.872 | 0.00 |
| 90% | 0.817 | 0.886 | 0.10 |
| 80% | 0.842 | 0.903 | 0.21 |
| 70% | 0.871 | 0.919 | 0.31 |
| 50% | 0.920 | 0.949 | 0.49 |

Entropy flags errors less well for Black patients (AUROC 0.683, 72 errors) than for Asian (0.771, 52 errors) or White patients (0.785, 58 errors). Curves for all four signals and per race: `results/figs/report/risk_coverage.pdf`.

The ablation replaces an input with an average the model never saw in training, so "effect" partly measures the model's reaction to an unusual input; the comparison between models and between gate and share is still like for like.

Takeaways:

- **Best model: late fusion of all three inputs** (3D OCT + 2D RNFLT + tabular), 0.872, a small but significant gain over 2D + tabular (+0.008, p = 0.011). Val agrees (0.866, the highest), so the choice does not rest on test.
- The 3D CNN can replace the 2D CNN: 3D + tab ≈ 2D + tab (p = 0.67). Adding the tabular features to the 3D CNN helps significantly (+0.014, p = 0.006); adding the 2D map to it does not quite (p = 0.099).
- Every fusion model significantly beats RNFLT alone; of the 2D models, only late fusion also significantly beats tabular alone.
- The learned fusion heads (GMU, concat) do not beat simply averaging separately trained models; GMU vs concat is not significant, and modality dropout does not change GMU's accuracy.
- Calibration: the 3D CNN alone is best (ECE 0.028); averaging it with the tabular model raises ECE (3D + tab 0.070).
- **GMU gates are not faithful explanations** (val and test agree). They are close to all-or-nothing and follow the predicted class (RNFLT for glaucoma-looking eyes, tabular for healthy-looking ones), but input ablation shows the plain GMU relies on RNFLT for about 80% of its decision in every group. For healthy eyes the gate (≈0.28) and the actual reliance (≈0.83) are unrelated (Spearman 0.07 val, 0.04 test), and removing RNFLT moves the gate *towards* RNFLT.
- The higher `gate_rnflt` for healthy Black eyes (0.43 vs 0.29) does not correspond to any difference in actual reliance (share 0.83 for both), so it should not be read as the model treating Black patients differently.
- **Modality dropout** does not change accuracy but makes the model more robust to a missing RNFLT input (val AUROC 0.796 vs 0.717 without RNFLT) and brings the gates closer to actual reliance (mean gap 0.19 vs 0.33; the gate now moves away from a removed input). Agreement is still only moderate (Spearman ≈ 0.4).
- Concat uses the two inputs more evenly (RNFLT share 0.64); removing either costs about 0.03 val AUROC.
- The `prob_no_<branch>` leave-one-out agreement (Spearman 0.99) is built into the GMU's linear head and is not evidence of faithfulness.
- **Every model is weakest for Black patients** (≈0.80–0.81 vs ≈0.87–0.90), and fusion does not close that gap. For the best model the gap is significant (−0.084 [−0.139, −0.033]).
- **The gap is false alarms, not missed glaucoma.** At the val threshold the best model catches glaucoma equally well in every group (TPR 0.80–0.81) but flags 30% of healthy Black eyes vs 15–19% of others. Equal opportunity holds; equalized odds does not.
- **Severity mix and scan quality do not explain the gap.** Both are similar across races, and Black is still lower at matched mild (0.74 vs 0.85–0.86) and moderate (0.83 vs 0.88–0.92) severity; only severe glaucoma is detected equally well.
- **Each input shows the same gap on its own** (3D OCT 0.80, RNFLT 0.79, tabular 0.79 for Black patients), and the imaging models give healthy Black eyes higher glaucoma probabilities. Because every input fails on the same patients, no way of fusing them can fix it. Adding 2D + tabular to the 3D CNN helps Asian (+0.026) and White (+0.022) patients significantly but not Black patients (+0.009, p = 0.45).
- **Uncertainty: plain prediction entropy is the best error signal** (test AUROC 0.74). Disagreement between modalities (0.64) and between seeds (0.66) are weaker. Abstaining on the 20% most uncertain cases raises accuracy from 0.80 to 0.84 and AUROC from 0.872 to 0.903.
- **Abstention does not help the group that needs it.** Black patients are deferred only in proportion (21% at 80% coverage) despite having the most errors, because their errors are confident: entropy flags them worse (0.68 vs 0.77–0.79).
- The official test set is easier than held-out CV folds for both logistic regression and gradient boosting (`results/split_check_*.txt`), so absolute test AUROCs are likely a few points optimistic; model comparisons are paired on the same patients and unaffected.

## Final model

**Late fusion of three separately trained models**, each with 5 seeds: the 3D OCT CNN (r3d_18 on 64³ volumes), the 2D RNFLT CNN (ResNet-18) and the tabular MLP (12 features). For each patient we average their predicted probabilities. Test AUROC 0.872 [0.848, 0.894], val 0.866; both are the highest of every model we trained. It was chosen on val, and test agrees.

## Summary

| Tried | Result | Kept? |
|---|---|---|
| Late fusion (average the probabilities) | Best at every step: 2D + tab 0.864, then 3D + 2D + tab 0.872 | ✓ final model |
| Concat fusion (learned, end to end) | 0.855, below late fusion (p = 0.061) | ✗ |
| GMU fusion (learned gate, end to end) | 0.860, not better than concat (p = 0.22) or late fusion (p = 0.45) | ✗ for accuracy; used for the gate analysis |
| GMU + modality dropout | Same accuracy (0.859), much more robust when RNFLT is missing, gates closer to actual reliance | analysis only |
| 3D OCT CNN in place of the 2D RNFLT CNN | 3D + tab ≈ 2D + tab (p = 0.67) | ✓ both are inputs to the final model |
| 2D + 3D concat fusion (`cnn` branch) | Worse than the 3D CNN alone | ✗ |
| GMU on 3D features | Not run: learned fusion never beat averaging in 2D, and the frozen 3D features would have been overfit on the training patients | ✗ |
| GMU gates as explanations | Not faithful (see below) | negative finding |
| Disagreement between modalities as an uncertainty signal | Weaker than plain entropy (0.64 vs 0.74) | negative finding |
| Abstaining on uncertain cases | Raises accuracy (0.80 → 0.84 at 80% coverage), but does not help Black patients | finding |

## What worked

- **Simple averaging.** Training each model on its own and averaging the probabilities beat every learned fusion head. With 2100 training patients the learned heads have no advantage, and each separately trained model gets the full recipe.
- **Adding the 3D CNN.** It is about as good as the 2D RNFLT CNN on its own, and adding it to 2D + tab gives a small but significant gain (+0.008, p = 0.011). Adding the tabular features to the 3D CNN helps clearly (+0.014, p = 0.006).
- **Modality dropout.** It does not change accuracy, but the model loses much less when RNFLT is removed (AUROC 0.824 vs 0.746 without RNFLT, test) and its gates move the right way when an input is removed.
- **Entropy as an uncertainty signal.** It is the simplest signal and the best one. Deferring the 20% least certain patients cuts errors by about a fifth.
- **Fixed rules.** The same recipe for every model, 5 seeds, the last epoch kept, and every choice made on val, so the test comparisons are fair and paired on the same patients.

## What went wrong or did not work

- **Learned fusion did not pay off.** Concat and GMU were the main fusion idea, and neither beat averaging. 2D + 3D concat also came out worse than the 3D CNN alone.
- **The first faithfulness check was misleading.** Leave-one-out (`prob_no_<branch>`) agreed almost perfectly with the gates (Spearman 0.99), but for a GMU with a linear head that agreement holds by construction, so it proves nothing. We replaced it with input ablation (`ablate_inputs.py`), which showed the gates are **not** faithful:
  - the gate understates RNFLT reliance by about 0.3
  - for healthy eyes, gate and reliance are unrelated (Spearman 0.04 on test)
  - removing RNFLT moves the gate *towards* RNFLT
- **The race difference in gates was a false lead.** Healthy Black eyes get a higher gate (0.39 vs 0.26–0.28), which looked like the model treating them differently, but their actual reliance is the same.
- **Fusion cannot fix the fairness gap.** Every input is weakest for Black patients on its own (3D 0.80, RNFLT 0.79, tab 0.79), so averaging them keeps the gap (0.81 vs 0.89–0.90). The gap is false alarms on healthy Black eyes (FPR 0.30 vs 0.15–0.19), not missed glaucoma, and it is in mild and moderate disease. Adding 2D + tab to the 3D CNN helps Asian and White patients but not Black patients.
- **Abstention does not protect the weakest group.** The model's mistakes on Black patients are mostly confident, so they are not sent to a clinician.
- **Disagreement between modalities was a weak uncertainty signal.** We expected the 3D, RNFLT and tabular models to disagree when the model is wrong; they do, but less reliably than plain entropy.
- **Calibration gets worse with averaging.** The 3D CNN alone has the best ECE (0.028); averaging pulls probabilities towards the middle (3-way 0.050, 3D + tab 0.070).
- **The test set is easier than expected.** Repeated cross-validation on train + val shows the official test split is outside the expected noise band for both logistic regression and gradient boosting, so absolute test AUROCs are likely a few points optimistic. Comparisons between models are unaffected.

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
├── results/         # figs/{report,slides}/, summary_ref_*.csv, *.txt analysis summaries; preds/, checkpoints/,
│                    #   gates_*.csv, ablate_*.csv, fairness_*.csv and uncertainty_*.csv
│                    #   are per-patient and git-ignored
├── weights/         # NOT in git: pretrained weights (e.g. RETFound)
└── requirements.txt
```

---
