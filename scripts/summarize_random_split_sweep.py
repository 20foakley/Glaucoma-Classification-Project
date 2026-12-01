from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.eval.metrics import ece


PREDICTION_NAME = re.compile(r"(?P<model>.+)_seed(?P<model_seed>\d+)_(?P<split>val|test)\.csv$")
RACES = ("white", "black", "asian", "overall")


def _normalize_race(races: pd.Series) -> pd.Series:
    return (
        races.astype(str)
        .str.strip()
        .str.lower()
        .replace(
            {
                "white or caucasian": "white",
                "black or african american": "black",
            }
        )
    )


def _stratified_auc_samples(
    labels: np.ndarray,
    probabilities: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> np.ndarray:
    positive = np.flatnonzero(labels == 1)
    negative = np.flatnonzero(labels == 0)
    if not positive.size or not negative.size:
        raise ValueError("AUROC confidence intervals require both label classes.")
    samples = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        indices = np.concatenate(
            (
                rng.choice(positive, size=positive.size, replace=True),
                rng.choice(negative, size=negative.size, replace=True),
            )
        )
        samples[index] = roc_auc_score(labels[indices], probabilities[indices])
    return samples


def _metrics(frame: pd.DataFrame, n_boot: int, seed: int) -> dict[str, float | int]:
    labels = frame["label"].to_numpy(dtype=np.int64)
    probabilities = frame["prob"].to_numpy(dtype=float)
    if np.unique(labels).size != 2:
        raise ValueError("Every split/race subset must contain both label classes.")
    rng = np.random.default_rng(seed)
    samples = _stratified_auc_samples(labels, probabilities, n_boot, rng)
    return {
        "AUROC": float(roc_auc_score(labels, probabilities)),
        "AUROC_CI_95_Lower": float(np.percentile(samples, 2.5)),
        "AUROC_CI_95_Upper": float(np.percentile(samples, 97.5)),
        "ECE_10_bins": ece(labels, probabilities, bins=10),
        "n": int(len(frame)),
        "glaucoma_cases": int(labels.sum()),
    }


def _gap_interval(
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    val_labels = val_frame["label"].to_numpy(dtype=np.int64)
    val_probabilities = val_frame["prob"].to_numpy(dtype=float)
    test_labels = test_frame["label"].to_numpy(dtype=np.int64)
    test_probabilities = test_frame["prob"].to_numpy(dtype=float)
    val_samples = _stratified_auc_samples(
        val_labels, val_probabilities, n_boot, rng
    )
    test_samples = _stratified_auc_samples(
        test_labels, test_probabilities, n_boot, rng
    )
    differences = test_samples - val_samples
    observed_difference = roc_auc_score(test_labels, test_probabilities) - roc_auc_score(
        val_labels, val_probabilities
    )
    null_centered_differences = differences - observed_difference
    p_value = min(
        1.0,
        2.0
        * min(
            (
                np.count_nonzero(null_centered_differences <= -abs(observed_difference))
                + 1
            )
            / (n_boot + 1),
            (
                np.count_nonzero(null_centered_differences >= abs(observed_difference))
                + 1
            )
            / (n_boot + 1),
        ),
    )
    return (
        float(np.percentile(differences, 2.5)),
        float(np.percentile(differences, 97.5)),
        float(p_value),
    )


def _holm_adjust(p_values: np.ndarray) -> np.ndarray:
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted_ranked = np.maximum.accumulate(
        (len(ranked) - np.arange(len(ranked))) * ranked
    )
    adjusted = np.empty_like(adjusted_ranked)
    adjusted[order] = np.minimum(adjusted_ranked, 1.0)
    return adjusted


def summarize(prediction_root: Path, output_root: Path, n_boot: int = 2000) -> tuple[Path, Path]:
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1.")
    metric_rows = []
    comparison_rows = []
    prediction_paths = sorted(prediction_root.glob("split_seed_*/preds/*_seed*_*.csv"))
    if not prediction_paths:
        raise FileNotFoundError(f"No split-sweep prediction CSVs found under {prediction_root}.")

    predictions: dict[tuple[int, str, int, str], pd.DataFrame] = {}
    for path in prediction_paths:
        match = PREDICTION_NAME.fullmatch(path.name)
        if match is None:
            continue
        split_seed_match = re.fullmatch(r"split_seed_(\d+)", path.parents[1].name)
        if split_seed_match is None:
            continue
        key = (
            int(split_seed_match.group(1)),
            match.group("model"),
            int(match.group("model_seed")),
            match.group("split"),
        )
        frame = pd.read_csv(path)
        required = {"filename", "label", "race", "prob"}
        if not required.issubset(frame.columns):
            raise ValueError(f"{path} must contain columns {sorted(required)}.")
        if frame["filename"].duplicated().any():
            raise ValueError(f"{path} contains duplicate patient filenames.")
        predictions[key] = frame

    comparison_keys = sorted(
        {
            (split_seed, model, model_seed)
            for split_seed, model, model_seed, split in predictions
            if split == "val"
        }
    )
    for split_seed, model, model_seed in comparison_keys:
        val_frame = predictions.get((split_seed, model, model_seed, "val"))
        test_frame = predictions.get((split_seed, model, model_seed, "test"))
        if val_frame is None or test_frame is None:
            raise ValueError(
                f"Missing validation or test predictions for {model}, split seed "
                f"{split_seed}, model seed {model_seed}."
            )
        for race in RACES:
            val_group = (
                val_frame
                if race == "overall"
                else val_frame[_normalize_race(val_frame["race"]) == race]
            )
            test_group = (
                test_frame
                if race == "overall"
                else test_frame[_normalize_race(test_frame["race"]) == race]
            )
            group_seed = split_seed * 100_000 + model_seed * 100 + RACES.index(race)
            val_metrics = _metrics(val_group, n_boot, group_seed)
            test_metrics = _metrics(test_group, n_boot, group_seed + 1)
            gap_lower, gap_upper, gap_p_value = _gap_interval(
                val_group, test_group, n_boot, group_seed + 2
            )
            for split_name, metrics in (
                ("Validation", val_metrics),
                ("Test", test_metrics),
            ):
                metric_rows.append(
                    {
                        "model": model,
                        "split_seed": split_seed,
                        "model_seed": model_seed,
                        "split": split_name,
                        "race": race.title() if race != "overall" else "Overall",
                        **metrics,
                    }
                )
            comparison_rows.append(
                {
                    "model": model,
                    "split_seed": split_seed,
                    "model_seed": model_seed,
                    "race": race.title() if race != "overall" else "Overall",
                    "Validation_AUROC": val_metrics["AUROC"],
                    "Test_AUROC": test_metrics["AUROC"],
                    "Test_minus_Validation_AUROC": test_metrics["AUROC"]
                    - val_metrics["AUROC"],
                    "Gap_CI_95_Lower": gap_lower,
                    "Gap_CI_95_Upper": gap_upper,
                    "Gap_p_bootstrap": gap_p_value,
                    "Validation_n": val_metrics["n"],
                    "Test_n": test_metrics["n"],
                }
            )

    comparisons = pd.DataFrame(comparison_rows)
    comparisons["Gap_p_holm_model_race"] = comparisons.groupby(
        ["model", "race"]
    )["Gap_p_bootstrap"].transform(
        lambda values: _holm_adjust(values.to_numpy(dtype=float))
    )
    comparisons["Gap_significant_holm_0p05"] = (
        comparisons["Gap_p_holm_model_race"] < 0.05
    )

    output_root.mkdir(parents=True, exist_ok=True)
    metrics_path = output_root / "random_split_fusion_metrics.csv"
    comparison_path = output_root / "random_split_fusion_val_test_gaps.csv"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    comparisons.to_csv(comparison_path, index=False)

    split_summary = (
        comparisons
        .groupby(["model", "race", "split_seed"], as_index=False)
        .agg(
            model_seeds=("Test_minus_Validation_AUROC", "size"),
            Validation_AUROC_mean=("Validation_AUROC", "mean"),
            Validation_AUROC_sd=("Validation_AUROC", "std"),
            Test_AUROC_mean=("Test_AUROC", "mean"),
            Test_AUROC_sd=("Test_AUROC", "std"),
            Test_minus_Validation_AUROC_mean=("Test_minus_Validation_AUROC", "mean"),
            Test_minus_Validation_AUROC_sd=("Test_minus_Validation_AUROC", "std"),
            significant_model_seed_runs=("Gap_significant_holm_0p05", "sum"),
        )
    )
    split_summary_path = output_root / "random_split_fusion_split_summary.csv"
    split_summary.to_csv(split_summary_path, index=False)
    race_gap_rows = []
    race_summary = split_summary[
        split_summary["race"].isin(["White", "Black", "Asian"])
    ]
    for (model, split_seed), frame in race_summary.groupby(["model", "split_seed"]):
        for split_name, column in (
            ("Validation", "Validation_AUROC_mean"),
            ("Test", "Test_AUROC_mean"),
        ):
            ranked = frame.set_index("race")[column].sort_values()
            if len(ranked) != 3:
                raise ValueError(
                    f"{model}, split seed {split_seed} is missing a race AUROC."
                )
            race_gap_rows.append(
                {
                    "model": model,
                    "split_seed": split_seed,
                    "split": split_name,
                    "lowest_auroc_race": ranked.index[0],
                    "lowest_auroc": float(ranked.iloc[0]),
                    "highest_auroc_race": ranked.index[-1],
                    "highest_auroc": float(ranked.iloc[-1]),
                    "race_auroc_range": float(ranked.iloc[-1] - ranked.iloc[0]),
                }
            )
    race_gaps_path = output_root / "random_split_fusion_race_gaps.csv"
    pd.DataFrame(race_gap_rows).to_csv(race_gaps_path, index=False)
    grouped = (
        split_summary.groupby(["model", "race"], as_index=False)
        .agg(
            split_count=("split_seed", "nunique"),
            model_runs=("model_seeds", "sum"),
            Validation_AUROC_mean=("Validation_AUROC_mean", "mean"),
            Validation_AUROC_sd_between_splits=("Validation_AUROC_mean", "std"),
            Test_AUROC_mean=("Test_AUROC_mean", "mean"),
            Test_AUROC_sd_between_splits=("Test_AUROC_mean", "std"),
            Test_minus_Validation_AUROC_mean=("Test_minus_Validation_AUROC_mean", "mean"),
            Test_minus_Validation_AUROC_sd_between_splits=(
                "Test_minus_Validation_AUROC_mean",
                "std",
            ),
            significant_split_model_runs=("significant_model_seed_runs", "sum"),
        )
    )
    grouped["significant_split_model_run_fraction"] = (
        grouped["significant_split_model_runs"] / grouped["model_runs"]
    )
    summary_path = output_root / "random_split_fusion_summary.csv"
    grouped.to_csv(summary_path, index=False)
    print(f"Detailed metrics: {metrics_path}")
    print(f"Per-split validation/test gaps: {comparison_path}")
    print(f"Per-split seed-averaged summary: {split_summary_path}")
    print(f"Per-split race AUROC ranges: {race_gaps_path}")
    print(f"Across-run summary: {summary_path}")
    return metrics_path, comparison_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize validation/test AUROC and uncertainty across random splits."
    )
    parser.add_argument("--predictions", type=Path, default=Path("results/random_split_sweep"))
    parser.add_argument("--output", type=Path, default=Path("results/random_split_sweep"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    summarize(args.predictions, args.output, args.bootstrap)


if __name__ == "__main__":
    main()
