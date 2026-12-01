from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.data.splitting import create_random_split


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _run(command: list[str], cwd: Path) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def _validate_seed_42_manifest() -> None:
    manifest_path = PROJECT_ROOT / "data" / "processed" / "random_split.csv"
    if not manifest_path.is_file():
        return
    metadata = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "meta.csv")
    generated = create_random_split(metadata, seed=42)
    existing = pd.read_csv(manifest_path)
    existing_split = existing["random_split"].map(
        {
            "random_train": "train",
            "random_val": "val",
            "random_test": "test",
        }
    )
    race_aliases = {
        "white or caucasian": "white",
        "black or african american": "black",
    }
    generated_races = generated["race"].astype(str).str.strip().str.lower().replace(
        race_aliases
    )
    existing_races = existing["race"].astype(str).str.strip().str.lower().replace(
        race_aliases
    )
    aligned = generated["filename"].equals(existing["file"].astype(str))
    same_labels = generated["label"].equals(
        pd.to_numeric(existing["glaucoma"], errors="coerce").astype("int64")
    )
    same_races = generated_races.equals(existing_races)
    same_splits = generated["split"].equals(existing_split)
    if not (aligned and same_labels and same_races and same_splits):
        raise ValueError(
            "Generated seed-42 split does not match data/processed/random_split.csv."
        )


def _validate_run_config(
    output_root: Path,
    split_seeds: list[int],
    model_seeds: list[int],
    epochs: int,
    bootstrap: int,
) -> None:
    config_path = output_root / "run_config.json"
    expected = {
        "split_seeds": split_seeds,
        "model_seeds": model_seeds,
        "epochs": epochs,
        "bootstrap_replicates": bootstrap,
    }
    if config_path.is_file():
        existing = json.loads(config_path.read_text())
        if existing != expected:
            raise ValueError(
                f"Run configuration at {config_path} differs from requested settings. "
                "Choose a new output directory or use the original settings."
            )
    else:
        output_root.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(expected, indent=2) + "\n")


def run_sweep(
    split_seeds: list[int],
    model_seeds: list[int],
    epochs: int,
    output_root: Path,
    bootstrap: int,
) -> None:
    output_root = output_root if output_root.is_absolute() else PROJECT_ROOT / output_root
    _validate_run_config(output_root, split_seeds, model_seeds, epochs, bootstrap)
    _run(
        [sys.executable, "-m", "scripts.prepare_random_split_inputs"],
        PROJECT_ROOT,
    )
    if 42 in split_seeds:
        _validate_seed_42_manifest()

    for split_seed in split_seeds:
        split_predictions = output_root / f"split_seed_{split_seed}" / "preds"
        for model_seed in model_seeds:
            common = [
                "--split-seed",
                str(split_seed),
                "--seed",
                str(model_seed),
                "--epochs",
                str(epochs),
                "--out",
                str(output_root),
                "--no-save-checkpoint",
            ]
            for model_name, fusion, branches in (
                ("single_rnflt", "single", ["rnflt"]),
                ("single_tab", "single", ["tab"]),
                ("gmu_rnflt+tab", "gmu", ["rnflt", "tab"]),
            ):
                prediction_paths = [
                    split_predictions / f"{model_name}_seed{model_seed}_{split}.csv"
                    for split in ("val", "test")
                ]
                if all(path.is_file() for path in prediction_paths):
                    print(
                        f"Skipping completed {model_name}, split seed {split_seed}, "
                        f"model seed {model_seed}.",
                        flush=True,
                    )
                    continue
                _run(
                    [
                        sys.executable,
                        "-m",
                        "scripts.train_fusion",
                        "--fusion",
                        fusion,
                        "--branches",
                        *branches,
                        *common,
                    ],
                    PROJECT_ROOT,
                )

        _run(
            [
                sys.executable,
                "-m",
                "scripts.late_fusion",
                "--inputs",
                "single_rnflt",
                "single_tab",
                "--name",
                "late_rnflt+tab",
                "--seeds",
                *[str(seed) for seed in model_seeds],
                "--preds",
                str(split_predictions),
            ],
            PROJECT_ROOT,
        )
        for model in ("late_rnflt+tab", "gmu_rnflt+tab"):
            for model_seed in model_seeds:
                for split_name in ("val", "test"):
                    prediction_path = (
                        split_predictions / f"{model}_seed{model_seed}_{split_name}.csv"
                    )
                    if not prediction_path.is_file():
                        raise FileNotFoundError(
                            f"Expected prediction was not created: {prediction_path}"
                        )

    _run(
        [
            sys.executable,
            "-m",
            "scripts.summarize_random_split_sweep",
            "--predictions",
            str(output_root),
            "--output",
            str(output_root),
            "--bootstrap",
            str(bootstrap),
        ],
        PROJECT_ROOT,
    )
    _run(
        [
            sys.executable,
            "-m",
            "scripts.plot_random_split_sweep",
            "--input",
            str(output_root),
            "--output",
            str(output_root / "figures"),
        ],
        PROJECT_ROOT,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare late RNFLT/tabular fusion and GMU on repeated stratified "
            "random splits."
        )
    )
    parser.add_argument("--split-seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--model-seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--output-root", type=Path, default=Path("results/random_split_sweep_2d"))
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if not args.split_seeds or not args.model_seeds:
        parser.error("At least one split seed and one model seed are required.")
    if any(seed < 0 for seed in args.split_seeds + args.model_seeds):
        parser.error("Split and model seeds must be non-negative.")
    if args.epochs < 1:
        parser.error("epochs must be positive.")
    run_sweep(
        split_seeds=args.split_seeds,
        model_seeds=args.model_seeds,
        epochs=args.epochs,
        output_root=args.output_root,
        bootstrap=args.bootstrap,
    )


if __name__ == "__main__":
    main()
