## RNFLT CNN & B-SCAN CNN

CNN baseline for glaucoma vs. no glaucoma on the 2D RNFLT map (200×200 thickness
image) from Harvard-GF. Final result: 5-seed ResNet-18 ensemble, test AUROC 0.846
(95% CI 0.820 to 0.872), ECE 0.072.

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

Run `python -m scripts.extract` to read `data/raw/harvard_gf/Dataset/dataset.zip`
directly and create the processed arrays. It can also read already-extracted files from
`Dataset/Training/`, `Dataset/Validation/`, and `Dataset/Test/`. Full ZIP expansion is
not required; the direct path avoids needing space for another 27 GB of raw files.

---

## Rules every model must follow

| Rule | Why |
|---|---|
| **Never use `md` or `tds` as model inputs.** | The glaucoma label was defined from the visual field test, so these leak the answer. Use them only for analysis (e.g. mild / moderate / severe groups). |
| **Do not use `race` as a default model input.** | It can act as a shortcut (Black patients have a higher glaucoma rate); use it for per-group fairness metrics. The `mlp_xgboost_tabular_evaluation.ipynb` race-input comparison is an explicitly exploratory exception, not a deployment-ready model. |
| **Keep train/validation/test assignments fixed; touch test only for final scoring.** | Avoid leakage and overfitting to the test set. |
| **Compute normalization stats from training data only.** | Same reason. |
| **Report AUROC, ECE, and AUROC per race.** | So all models are comparable. Use AUROC (not AUPRC) across races, because glaucoma prevalence differs between groups. |
| **Train 5 seeds per model (deep ensemble).** | Ensemble disagreement is our uncertainty estimate. |

---

## Setup

Python 3.11 (the macOS system Python 3.9 is too old for current PyTorch).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Pipeline

Run commands from the repository root.

| Step | Command | Output |
|---|---|---|
| 1. Extract/preprocess raw maps and OCT | `python -m scripts.extract` | `rnflt_raw.npy`, `meta.csv`, `oct_vol64.npy`, `oct_files.txt` |
| 2. Verify extracted data | `python -m scripts.verify` | Structural checks plus 100 source-file comparisons |
| 3. Create the development split | `python -m scripts.split` | `meta.csv` with `dev_split` |
| 4. Normalize development RNFLT maps | `python -m scripts.preprocess_dev` | `rnflt_norm.npy`, `rnflt_mask.npy`, `norm_stats.json` |
| 5. Create randomized split | `python -m scripts.create_random_split --seed 42` | `random_split.csv` |
| 6. Normalize randomized-split RNFLT maps | `python -m scripts.preprocess_random_split` | Random-split maps, mask, and train-only stats |

### Processed files (`data/processed/`)

| File | Shape | Content |
|---|---|---|
| `rnflt_raw.npy` | (3300, 200, 200) float32 | Raw RNFLT maps |
| `oct_vol64.npy` | (3300, 64, 64, 64) uint8 | 3D OCT volumes, adaptive-average pooled to 64³ |
| `oct_files.txt` | 3300 lines | Filenames in `oct_vol64.npy` row order |
| `meta.csv` | 3300 rows | Patient metadata and official `split` |
| `rnflt_features.csv` | 3300 rows | Existing filename-keyed RNFLT features used by tabular/fusion models |
| `rnflt_norm.npy` | (3300, 200, 200) float32 | RNFLT maps normalized using `dev_train` pixels only |
| `rnflt_mask.npy` | (3300, 200, 200) float32 | Valid-pixel mask for development models |
| `rnflt_norm_random.npy` | (3300, 200, 200) float32 | RNFLT maps normalized using random-train pixels only |
| `rnflt_mask_random.npy` | (3300, 200, 200) float32 | Valid-pixel mask for randomized-split models |
| `norm_stats.json`, `norm_stats_random.json` | JSON | Fit split and corresponding normalization stats |

The extraction script sorts patients by filename and writes the same order to
`oct_files.txt`. Image consumers must align by filename or validate the row order against
metadata/features.

## Repository layout

```
├── data/                       # raw archive and processed arrays
│   ├── raw/harvard_gf/         # dataset.zip or extracted Training/Validation/Test/
│   └── processed/
│       ├── rnflt_raw.npy      raw RNFLT maps
│       ├── rnflt_norm.npy     development-normalized RNFLT maps
│       ├── rnflt_mask.npy     development validity mask
│       ├── oct_vol64.npy      downsampled 3D OCT volumes
│       ├── oct_files.txt      OCT filename index
│       ├── meta.csv           one row per patient (split, label, race, ...)
│       └── random_split.csv   reproducible train/validation/test assignment
├── scripts/
│   ├── extract.py                  # reads the ZIP or extracted NPZs; builds 2D and 3D arrays
│   ├── verify.py
│   ├── split.py
│   ├── preprocess_dev.py
│   ├── create_random_split.py
│   ├── preprocess_random_split.py
│   ├── random_split.py
│   ├── image_alignment.py
│   ├── dataset.py
│   ├── train.py
│   └── predict.py
├── evaluation/
│   ├── mlp_xgboost_tabular_evaluation.ipynb
│   ├── mlp_cnn_fusion.ipynb
│   ├── mlp_cnn_fusion.py
│   ├── mlp_3d_cnn_fusion.ipynb
│   ├── mlp_3d_cnn_fusion.py
│   ├── evaluate.py
│   └── make_figures.py
├── results/                    # run outputs (weights are git-ignored)
│   ├── runs/  runs_a/  runs_b/  runs_c/   # config comparison runs (development)
│   ├── runs_final/                        # 5-seed dev ensemble (trained on dev_train)
│   ├── runs_full/                         # 5-seed final ensemble (trained on official train)
│   ├── runs_full_val/                     # runs_full re-scored on val (reload check)
│   ├── runs_full_test/                    # runs_full scored on test
│   └── figs/                              # evaluation figures
├── requirements.txt
└── README.md
```

### Data pipeline

| Step | Command | Input | Output |
|---|---|---|---|
| 1 | `python -m scripts.extract` | `dataset.zip` or extracted `.npz` files | `rnflt_raw.npy`, `meta.csv`, `oct_vol64.npy`, `oct_files.txt` |
| 2 | `python -m scripts.verify` | raw source plus step 1 outputs | PASS/FAIL report |
| 3 | `python -m scripts.split` | `meta.csv` | `meta.csv` with `dev_split` |
| 4 | `python -m scripts.preprocess_dev` | `rnflt_raw.npy`, `meta.csv` | dev-normalized maps, mask, stats |
| 5 | `python -m scripts.create_random_split --seed 42` | `meta.csv` | `random_split.csv` |
| 6 | `python -m scripts.preprocess_random_split` | RNFLT maps, features, random split | random-normalized maps, mask, stats |

**extract.py** reads each patient from the archive without expanding the full ZIP (or
uses extracted `.npz` files when the archive is unavailable). It saves raw RNFLT maps,
the metadata table, 64³ OCT volumes, and a filename index in matching sorted-filename
order. The 3D volumes use adaptive average pooling, rounded and stored as `uint8`, matching
the 3D CNN branch convention. Race is for per-group fairness metrics; `md` is for analysis
only. Neither is a model input.

**verify.py** checks the extraction against the raw archive or extracted files:
- 3,300 files, expected shapes/dtypes, and matching filename order
- no NaN, inf, or null values; split sizes of 2,100 / 300 / 900 and binary labels
- non-empty volumes and 100 deterministic raw-file comparisons for RNFLT, OCT, and metadata

It prints PASS or FAIL for each check. Do not continue if any check fails.

**split.py** divides only the official training rows (2,100) into 80% `dev_train` (1,680)
and 20% `dev_val` (420), stratified by glaucoma label and race, seed 42. The result is a new
`dev_split` column in `meta.csv`. The official val (300) and test (900) rows are unchanged.

| `dev_split` | Rows | Use |
|---|---|---|
| `dev_train` | 1,680 | fit the model during development |
| `dev_val` | 420 | tuning and model selection during development |
| `val` | 300 | official val, sanity check for the final models |
| `test` | 900 | official test, scored once |

**preprocess_random_split.py** cleans and normalizes the maps:
- Pixels with values -2, -1, or 0 are set to 0 and recorded in a validity mask. These are
  placeholder codes, the optic disc, or areas outside the scan.
- Values are clipped at 400 µm to remove segmentation artifacts (raw max is 1,032 µm).
- Mean and std are computed on the valid pixels of `random_train` only, then applied to all
  rows. Invalid pixels stay 0 and the fit split is recorded in `norm_stats_random.json`.
- The randomized-split CNN uses the matching random-train statistics. The 3D fusion model
  computes OCT normalization from its training rows and applies it to validation and test.

**preprocess_dev.py** applies the same invalid-pixel handling and clipping using
`dev_train` pixels for the existing development CNN workflow. Run `split.py` before it.

### Model code

**dataset.py** defines `RNFLTDataset`, which selects rows by a split column and value and
returns a normalized RNFLT map and glaucoma label. `use_mask` adds the validity mask as a
second channel; `aug` applies a random shift of up to 10 pixels during training. Race is
available for subgroup metrics and is never returned as a model input.

**train.py** trains a ResNet (18 by default) with a 1-channel input and a single-logit
output, using BCE loss, AdamW, and a cosine learning-rate schedule. After each epoch it
evaluates on the eval split and prints AUROC and ECE. Outputs per seed go to the `--out`
folder: weights (`.pt`), predicted probabilities (`_probs.npy`, used for the ensemble), and
a metrics file (`.json`).

| Flag | Meaning |
|---|---|
| `--epochs`, `--learning-rate`, `--batch-size`, `--weight-decay` | training settings (defaults 30, 3e-4, 32, 1e-4); `--lr`, `--bs`, and `--wd` are accepted aliases |
| `--arch` | torchvision ResNet name (default `resnet18`) |
| `--aug` | random-shift augmentation on the training set |
| `--pretrained` | start from ImageNet weights |
| `--use-mask` | add the validity mask as a second input channel |
| `--save-last` | keep the final-epoch weights and probabilities instead of the best epoch |
| `--split-col`, `--train-split`, `--eval-split` | which rows to train and evaluate on (default `dev_split`, `dev_train`, `dev_val`) |
| `--seed`, `--out` | seed and output folder |
| `--final` | required to evaluate on the `test` split |

**predict.py** loads the saved `.pt` weights from a run folder and scores one split, with no
training. It saves per-seed probabilities in the same format `evaluate.py` and
`make_figures.py` read, to `<runs>_<split>` by default. Scoring the `test` split requires
`--final`. Use it to score the test set once, and to check that reloaded weights reproduce
the training-time results.

### Evaluation code

**evaluate.py** loads the saved `_probs.npy` files from a run folder and reports, per seed
(mean ± std) and for the 5-seed ensemble: AUROC, ECE, and AUROC per race, with 95%
bootstrap confidence intervals. It also reports two uncertainty measures, predictive
entropy and disagreement across seeds, how well each flags wrong predictions, and the error
rate by uncertainty quartile.

**make_figures.py** draws six panels from the same predictions, saved as one dashboard and
as individual PNGs in `results/figs/`: ROC curves (overall and per race), calibration
diagram, AUROC by race with confidence intervals, per-seed vs. ensemble AUROC, error rate
by uncertainty quartile, and a probability histogram by true class.

Both take `--runs`, `--split-col`, and `--eval-split`.

### Experiments

**Development phase.** Models were trained on `dev_train` and scored on `dev_val` (n=420).
Configuration choices were made on this set, so its numbers are slightly optimistic.

| Config | Best-epoch AUROC | ECE |
|---|---|---|
| a: ResNet-18 from scratch, aug, 15 epochs (3 seeds) | 0.858 ± 0.003 | 0.086 |
| b: pretrained, aug, 6 epochs, lr 1e-4 (3 seeds) | 0.849 ± 0.007 | 0.144 |
| c: pretrained, aug, mask channel, 15 epochs (1 seed) | 0.846 | 0.096 |

Pretrained models overfit quickly and were worse calibrated. The mask channel did not help,
since invalid pixels are already 0 after normalization.

**Frozen configuration:** ResNet-18 from scratch, RNFLT only (no mask channel), `--aug`,
15 epochs, lr 3e-4, batch size 32, final-epoch weights (`--save-last`), 5 seeds.

**Final runs.** The frozen configuration was retrained on the official train set (2,100)
with 5 seeds, then checked on the official val (300) and scored once on the test set (900).

```bash
python -m scripts.preprocess_dev
python -m scripts.train --epochs 15 --aug --save-last --seed 0 \
    --split-col split --train-split train --eval-split val --out results/runs_full
    # repeat for seeds 1 to 4
python -m scripts.predict --runs results/runs_full --split-col split --eval-split val
python -m evaluation.evaluate --runs results/runs_full_val --split-col split --eval-split val
python -m scripts.predict --runs results/runs_full --eval-split test --final
python -m evaluation.evaluate --runs results/runs_full_test --split-col split --eval-split test
python -m evaluation.make_figures --runs results/runs_full_test --split-col split --eval-split test
```

### Results

Ensemble of 5 seeds (trained on the official train set). The test row is the reported
result. Val was a sanity check and was not used for any tuning.

| Split | AUROC (ensemble) | 95% CI | ECE (ensemble) | AUROC single seed (mean ± std) | ECE single seed |
|---|---|---|---|---|---|
| val (n=300) | 0.832 | 0.780 to 0.874 | 0.077 | 0.826 ± 0.003 | 0.097 ± 0.008 |
| **test (n=900)** | **0.846** | **0.820 to 0.872** | **0.072** | 0.840 ± 0.004 | 0.082 ± 0.013 |

**AUROC by race, test set**

| Race | Ensemble | 95% CI | Single seed (mean ± std) |
|---|---|---|---|
| Asian | 0.873 | 0.830 to 0.912 | 0.865 ± 0.004 |
| White | 0.851 | 0.806 to 0.891 | 0.844 ± 0.010 |
| Black | 0.798 | 0.748 to 0.851 | 0.792 ± 0.005 |

The worst-to-best gap is 0.075, and Black patients had the lowest AUROC in every seed. The
Asian and Black confidence intervals overlap slightly, and the cause of the gap is not
identified. On the val set, with 100 patients per race, the ordering differed and the gap
was 0.022, so small-sample noise is large there.

**Uncertainty, test set**
- Ensemble accuracy at a 0.5 threshold is 0.777.
- Predictive entropy flags wrong predictions with AUROC 0.717, and seed disagreement with
  0.709. The two correlate at 0.82.
- Error rate by entropy quartile, from most to least confident: 4.0%, 19.1%, 28.0%, 38.2%.

**Development-phase ensemble** (`runs_final`, trained on `dev_train`, scored on `dev_val`):
AUROC 0.853 (95% CI 0.810 to 0.889), ECE 0.056, single-seed AUROC 0.846 ± 0.004. The test
result is slightly lower, as expected for numbers that were not used for any selection.

Figures: `results/figs/evaluation_dashboard_test.png` and the individual panels.

### Tabular MLP vs. XGBoost

The initial exploratory tabular comparison used nine RNFLT-derived features, with and
without age, and a single MLP and XGBoost fit per feature set. It used the official
train/validation/test assignment. These results are not a 5-seed ensemble and should not
be compared as if they had the same evaluation protocol as the CNN results above.

**Overall test results** (900 patients; 489 glaucoma cases; AUROC confidence intervals
are stratified bootstrap percentile intervals):

| Model | Features | AUROC | 95% CI | ECE (10 bins) | Accuracy at 0.5 |
|---|---|---:|---|---:|---:|
| MLP | RNFLT + age | **0.849** | 0.824 to 0.873 | **0.035** | 0.771 |
| XGBoost | RNFLT + age | 0.847 | 0.820 to 0.870 | 0.051 | 0.761 |
| MLP | RNFLT only | 0.832 | 0.804 to 0.857 | 0.043 | 0.756 |
| XGBoost | RNFLT only | 0.830 | 0.803 to 0.855 | 0.039 | 0.767 |

The two algorithms have very similar overall test AUROC for either feature set; the
confidence intervals overlap substantially, so this run does not show a clear winner.
Adding age is associated with higher overall test AUROC in both models in this split
(about 0.017), but the change is not consistent across race groups and does not establish
a causal benefit from age.

**Test AUROC by race** (300 patients per group):

| Race | MLP, RNFLT + age | XGBoost, RNFLT + age | MLP, RNFLT only | XGBoost, RNFLT only |
|---|---:|---:|---:|---:|
| White | 0.880 (0.840–0.915) | 0.886 (0.844–0.920) | 0.847 (0.800–0.888) | 0.858 (0.810–0.897) |
| Black | 0.793 (0.741–0.840) | 0.791 (0.741–0.839) | 0.797 (0.747–0.847) | 0.793 (0.743–0.843) |
| Asian | 0.875 (0.833–0.914) | 0.870 (0.827–0.908) | 0.849 (0.802–0.891) | 0.835 (0.784–0.879) |

Black-group AUROC is lower than White and Asian AUROC for all four configurations.
This is a subgroup performance difference that warrants further study, not an explanation
of its cause; confidence intervals also indicate uncertainty in these subgroup estimates.

The historical official-split run wrote `mlp_xgboost_results.csv` and
`mlp_xgboost_predictions.csv` in the repository root. The current tabular notebook uses
the randomized split described below and writes its outputs to `results/random_split/`.

### CNN + tabular embedding fusion

The original fusion experiment used one frozen seed-0 ResNet-18, while
`2D_CNN_Main.ipynb` evaluates a five-seed CNN ensemble. More importantly, its legacy
image-loading path paired `rnflt.npy` rows with metadata by position, although that
array follows filename order and `meta.csv` is grouped by official split. The earlier
fusion predictions and metrics (including the direct comparison to the tabular MLP)
are therefore withdrawn and should not be used.

The current fusion module aligns image rows to metadata through filenames and verifies
the image-array order against `rnflt_features.csv`. The randomized-split workflow below
re-trains the CNN on the same new training split, freezes seed 0 for fusion, and reports
new results separately. The fusion branch still uses one seed-0 encoder rather than
fusing embeddings from all five CNN seeds.

The MLP + 3D CNN fusion code (`evaluation/mlp_3d_cnn_fusion.py`) uses the same prepared
`meta.csv` and `rnflt_features.csv`, plus `oct_vol64.npy` and `oct_files.txt`. Its OCT
normalization and tabular imputation/scaling are fit on the training split only. Prepare
the data and split before running the fusion notebook:

```bash
python -m scripts.extract
python -m scripts.verify
python -m scripts.create_random_split --seed 42
python -m scripts.preprocess_random_split
python -m evaluation.mlp_3d_cnn_fusion --split-col random_split --size 64
```

The run writes a results CSV with validation/test rows for White, Black, Asian, and
overall performance. It includes AUROC, class-stratified 95% bootstrap confidence
intervals, 10-bin ECE, sample count, and glaucoma-case count. A separate predictions CSV
contains one row per validation/test patient with the true label, probability, and
thresholded prediction. By default, both are saved under
`results/random_split/mlp_3d_cnn_fusion/`; the default run names them
`r3d_18_rnflt_plus_age_seed42_results.csv` and
`r3d_18_rnflt_plus_age_seed42_predictions.csv`.

`rnflt_features.csv` is the branch's existing filename-keyed feature artifact; do not
reorder it to match images by position. The fusion loader joins it by filename.

### Randomized split comparison (seed 42)

For a consistent comparison across tabular MLP/XGBoost, CNN, and CNN+MLP fusion, a
separate deterministic assignment uses all 3,300 patients and stratifies on glaucoma
label and race: 2,100 train, 300 validation, and 900 test. The existing official `split`
column is left unchanged. Create the assignment and image normalization as follows:

```bash
python -m scripts.create_random_split --seed 42
python -m scripts.preprocess_random_split
```

Normalization statistics are fitted on `random_train` only and saved separately from
the existing normalized maps. The tabular notebook
`evaluation/mlp_xgboost_tabular_evaluation.ipynb` reads this assignment and writes
its results and row-level predictions under `results/random_split/`. Train the matching
five-seed CNN ensemble with:

```bash
for seed in 0 1 2 3 4; do
  python -m scripts.train --epochs 15 --aug --save-last \
    --split-col random_split --train-split random_train --eval-split random_val \
    --norm-path data/processed/rnflt_norm_random.npy \
    --mask-path data/processed/rnflt_mask_random.npy \
    --seed "$seed" --out results/random_split_cnn
done
```

Score validation predictions first:

```bash
python -m scripts.predict --runs results/random_split_cnn \
  --split-col random_split --eval-split random_val \
  --norm-path data/processed/rnflt_norm_random.npy \
  --mask-path data/processed/rnflt_mask_random.npy \
  --out results/random_split_cnn_val
python -m evaluation.evaluate --runs results/random_split_cnn_val \
  --split-col random_split --eval-split random_val
```

After model choices are finalized, score the random test split once:

```bash
python -m scripts.predict --runs results/random_split_cnn \
  --split-col random_split --eval-split random_test --final \
  --norm-path data/processed/rnflt_norm_random.npy \
  --mask-path data/processed/rnflt_mask_random.npy \
  --out results/random_split_cnn_test
python -m evaluation.evaluate --runs results/random_split_cnn_test \
  --split-col random_split --eval-split random_test
```

The fusion notebook uses the newly trained seed-0 CNN checkpoint, not a checkpoint
trained on the old official split. Outputs are stored under `results/random_split/` and
`results/random_split_cnn*`.

This is a new partition, **not an untouched independent holdout**: the same cohort and
patients were involved in prior model development and test-set analysis. Results are
exploratory; confirmation requires a separately collected external cohort.

**Randomized-split test results** below use this new assignment. The CNN is the mean
probability from five seeds; fusion uses the freshly trained seed-0 CNN as a frozen
encoder. All AUROC confidence intervals are 95% bootstrap intervals.

| Model | Test AUROC | 95% CI | Accuracy at 0.5 | ECE (10 bins) |
|---|---:|---|---:|---:|
| Tabular MLP, RNFLT + age | 0.801 | 0.773 to 0.830 | 0.736 | 0.035 |
| Five-seed CNN ensemble | 0.820 | 0.792 to 0.845 | 0.746 | 0.077 |
| CNN + tabular MLP fusion | 0.819 | 0.792 to 0.846 | 0.737 | 0.087 |

Test AUROC by race:

| Race | Tabular MLP + age | Five-seed CNN | CNN + MLP fusion |
|---|---:|---:|---:|
| White | 0.845 | 0.827 | 0.817 |
| Black | 0.731 | 0.763 | 0.770 |
| Asian | 0.840 | 0.860 | 0.857 |

Fusion minus tabular MLP AUROC was +0.018 (paired, label-stratified bootstrap 95% CI:
-0.007 to +0.044), so this comparison does not establish a clear difference. Fusion
did not outperform the CNN ensemble overall, and its ECE was higher. These results do
not establish a general performance gain from fusion.

The test predictions and metrics are saved under `results/random_split/`; CNN
checkpoints and per-patient probabilities are in `results/random_split_cnn*`.

### Rules for this branch
- Never use `md`, `tds`, or `race` as model inputs (label leakage and shortcut).
- Compute normalization statistics from training data only.
- Tune on a validation split. Touch the official test set once, at the end.
- Report AUROC, ECE, and AUROC per race, with 5 seeds.