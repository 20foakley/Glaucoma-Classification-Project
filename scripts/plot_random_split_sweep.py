from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


MODEL_ORDER = (
    "late_rnflt+tab",
    "gmu_rnflt+tab",
    "single_rnflt",
    "single_tab",
)
MODEL_LABELS = {
    "late_rnflt+tab": "Late RNFLT + tabular",
    "gmu_rnflt+tab": "GMU RNFLT + tabular",
    "single_rnflt": "RNFLT CNN",
    "single_tab": "Tabular",
}
RACES = ("Overall", "White", "Black", "Asian")
SPLITS = ("Validation", "Test")
SPLIT_COLORS = {"Validation": "#377eb8", "Test": "#e66101"}


def _read_results(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = {
        "split_summary": input_dir / "random_split_fusion_split_summary.csv",
        "metrics": input_dir / "random_split_fusion_metrics.csv",
        "gaps": input_dir / "random_split_fusion_val_test_gaps.csv",
        "race_gaps": input_dir / "random_split_fusion_race_gaps.csv",
    }
    missing = [path for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Required summary CSVs are missing: " + ", ".join(str(path) for path in missing)
        )
    return (
        pd.read_csv(paths["split_summary"]),
        pd.read_csv(paths["metrics"]),
        pd.read_csv(paths["gaps"]),
        pd.read_csv(paths["race_gaps"]),
    )


def _mean_sd(values: pd.Series) -> tuple[float, float]:
    clean = values.dropna().to_numpy(dtype=float)
    if not clean.size:
        return float("nan"), 0.0
    return float(clean.mean()), float(clean.std(ddof=1)) if len(clean) > 1 else 0.0


def _save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> None:
    figure.tight_layout()
    figure.savefig(output_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def _plot_auroc(split_summary: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    model_names = [model for model in MODEL_ORDER if model in set(split_summary["model"])]
    x = np.arange(len(model_names))
    offsets = {"Validation": -0.10, "Test": 0.10}

    for axis, race in zip(axes.flat, RACES):
        race_data = split_summary[split_summary["race"] == race]
        for split, column in (
            ("Validation", "Validation_AUROC_mean"),
            ("Test", "Test_AUROC_mean"),
        ):
            means, errors = [], []
            for model in model_names:
                values = race_data.loc[race_data["model"] == model, column]
                mean, sd = _mean_sd(values)
                means.append(mean)
                errors.append(sd)
            axis.errorbar(
                x + offsets[split],
                means,
                yerr=errors,
                fmt="o",
                capsize=3,
                color=SPLIT_COLORS[split],
                label=split,
            )
        axis.set_title(race)
        axis.set_xticks(x, [MODEL_LABELS[model] for model in model_names], rotation=20, ha="right")
        axis.set_ylim(0.45, 1.01)
        axis.set_ylabel("AUROC")
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    figure.suptitle("Validation and test AUROC by race", y=1.02, fontsize=15)
    _save_figure(figure, output_dir, "auroc_validation_test_by_race")


def _plot_race_profiles(split_summary: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    model_names = [model for model in MODEL_ORDER if model in set(split_summary["model"])]
    races = ("White", "Black", "Asian")
    x = np.arange(len(races))
    colors = plt.get_cmap("tab10").colors

    for axis, split, column in zip(
        axes,
        SPLITS,
        ("Validation_AUROC_mean", "Test_AUROC_mean"),
    ):
        for index, model in enumerate(model_names):
            means, errors = [], []
            for race in races:
                values = split_summary.loc[
                    (split_summary["model"] == model)
                    & (split_summary["race"] == race),
                    column,
                ]
                mean, sd = _mean_sd(values)
                means.append(mean)
                errors.append(sd)
            axis.errorbar(
                x,
                means,
                yerr=errors,
                marker="o",
                capsize=3,
                color=colors[index],
                label=MODEL_LABELS[model],
            )
        axis.set_title(split)
        axis.set_xticks(x, races)
        axis.set_ylim(0.45, 1.01)
        axis.set_ylabel("AUROC")
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, loc="lower right")
    figure.suptitle("Race-specific AUROC profiles (mean ± SD across random splits)", y=1.02)
    _save_figure(figure, output_dir, "race_auroc_profiles")


def _plot_race_ranges(race_gaps: pd.DataFrame, output_dir: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    model_names = [model for model in MODEL_ORDER if model in set(race_gaps["model"])]
    x = np.arange(len(model_names))
    offsets = {"Validation": -0.10, "Test": 0.10}

    for axis, split in zip(axes, SPLITS):
        split_data = race_gaps[race_gaps["split"] == split]
        means, errors = [], []
        for model in model_names:
            values = split_data.loc[
                split_data["model"] == model, "race_auroc_range"
            ]
            mean, sd = _mean_sd(values)
            means.append(mean)
            errors.append(sd)
        axis.errorbar(
            x + offsets[split],
            means,
            yerr=errors,
            fmt="o",
            capsize=3,
            color=SPLIT_COLORS[split],
        )
        axis.set_title(split)
        axis.set_xticks(x, [MODEL_LABELS[model] for model in model_names], rotation=20, ha="right")
        axis.set_ylabel("Highest − lowest race AUROC")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("Race AUROC range (mean ± SD across random splits)", y=1.02)
    _save_figure(figure, output_dir, "race_auroc_range")


def _plot_validation_test_gaps(gaps: pd.DataFrame, output_dir: Path) -> None:
    overall = gaps[gaps["race"] == "Overall"]
    split_means = overall.groupby(["model", "split_seed"], as_index=False).agg(
        gap=("Test_minus_Validation_AUROC", "mean")
    )
    model_names = [model for model in MODEL_ORDER if model in set(split_means["model"])]
    figure, axis = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(model_names))
    palette = plt.get_cmap("tab10")

    for index, model in enumerate(model_names):
        values = split_means.loc[split_means["model"] == model, "gap"]
        mean, sd = _mean_sd(values)
        jitter = np.linspace(-0.12, 0.12, len(values)) if len(values) > 1 else [0]
        axis.scatter(
            x[index] + jitter,
            values,
            color=palette(index),
            alpha=0.65,
            s=35,
            zorder=2,
        )
        axis.errorbar(
            x[index],
            mean,
            yerr=sd,
            fmt="D",
            capsize=4,
            color="black",
            markersize=6,
            label="Mean ± SD across split seeds" if index == 0 else None,
            zorder=3,
        )
    axis.axhline(0, color="gray", linewidth=1, linestyle="--")
    axis.set_xticks(x, [MODEL_LABELS[model] for model in model_names], rotation=15, ha="right")
    axis.set_ylabel("Test AUROC − validation AUROC")
    axis.set_title("Validation–test AUROC gap (positive means test is higher)")
    axis.grid(axis="y", alpha=0.25)

    significance = (
        overall.groupby("model")["Gap_significant_holm_0p05"]
        .agg(["sum", "count"])
        .to_dict("index")
    )
    for index, model in enumerate(model_names):
        result = significance[model]
        axis.annotate(
            f"Holm-significant: {int(result['sum'])}/{int(result['count'])}",
            (x[index], 0.02),
            xycoords=("data", "axes fraction"),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=90,
        )
    axis.legend(frameon=False)
    _save_figure(figure, output_dir, "validation_test_auroc_gap")


def _plot_ece(metrics: pd.DataFrame, output_dir: Path) -> None:
    per_split = (
        metrics.groupby(["model", "race", "split_seed", "split"], as_index=False)
        .agg(ECE_10_bins=("ECE_10_bins", "mean"))
    )
    figure, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=True)
    model_names = [model for model in MODEL_ORDER if model in set(per_split["model"])]
    x = np.arange(len(model_names))
    offsets = {"Validation": -0.10, "Test": 0.10}

    for axis, race in zip(axes.flat, RACES):
        race_data = per_split[per_split["race"] == race]
        for split in SPLITS:
            means, errors = [], []
            for model in model_names:
                values = race_data.loc[
                    (race_data["model"] == model) & (race_data["split"] == split),
                    "ECE_10_bins",
                ]
                mean, sd = _mean_sd(values)
                means.append(mean)
                errors.append(sd)
            axis.errorbar(
                x + offsets[split],
                means,
                yerr=errors,
                fmt="o",
                capsize=3,
                color=SPLIT_COLORS[split],
                label=split,
            )
        axis.set_title(race)
        axis.set_xticks(x, [MODEL_LABELS[model] for model in model_names], rotation=20, ha="right")
        axis.set_ylabel("ECE (10 bins; lower is better)")
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=0.25)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    figure.suptitle("Calibration error by race (mean ± SD across random splits)", y=1.02)
    _save_figure(figure, output_dir, "ece_validation_test_by_race")


def plot_results(input_dir: Path, output_dir: Path) -> list[Path]:
    split_summary, metrics, gaps, race_gaps = _read_results(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    _plot_auroc(split_summary, output_dir)
    _plot_race_profiles(split_summary, output_dir)
    _plot_race_ranges(race_gaps, output_dir)
    _plot_validation_test_gaps(gaps, output_dir)
    _plot_ece(metrics, output_dir)
    return sorted(output_dir.glob("*.png")) + sorted(output_dir.glob("*.pdf"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create presentation figures for the repeated random-split evaluation."
    )
    parser.add_argument("--input", type=Path, default=Path("results/random_split_sweep_2d"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or args.input / "figures"
    figures = plot_results(args.input, output)
    print(f"Saved {len(figures)} presentation figures under {output}.")


if __name__ == "__main__":
    main()
