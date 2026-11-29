import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

if __package__:
    from .random_split import EXPECTED_COUNTS, PROJECT_ROOT
else:
    from random_split import EXPECTED_COUNTS, PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a reproducible 2,100/300/900 stratified patient split."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--metadata", type=Path, default=PROJECT_ROOT / "data/processed/meta.csv"
    )
    parser.add_argument(
        "--output", type=Path, default=PROJECT_ROOT / "data/processed/random_split.csv"
    )
    args = parser.parse_args()

    metadata = pd.read_csv(args.metadata)
    if "file" not in metadata.columns or not {"glaucoma", "race"}.issubset(
        metadata.columns
    ):
        raise ValueError("Metadata must contain file, glaucoma, and race columns.")
    if metadata["file"].duplicated().any():
        raise ValueError("Metadata contains duplicate patient filenames.")

    labels = pd.to_numeric(metadata["glaucoma"], errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("glaucoma must contain only binary 0/1 labels.")
    races = metadata["race"].astype(str).str.strip().str.lower()
    strata = labels.astype(int).astype(str) + "_" + races
    indices = np.arange(len(metadata))
    if len(indices) != sum(EXPECTED_COUNTS.values()):
        raise ValueError(
            f"Expected {sum(EXPECTED_COUNTS.values())} patients, found {len(indices)}."
        )

    remaining, test_indices = train_test_split(
        indices,
        test_size=EXPECTED_COUNTS["random_test"],
        stratify=strata,
        random_state=args.seed,
    )
    train_indices, val_indices = train_test_split(
        remaining,
        test_size=EXPECTED_COUNTS["random_val"],
        stratify=strata.iloc[remaining],
        random_state=args.seed,
    )

    split = np.empty(len(metadata), dtype=object)
    split[train_indices] = "random_train"
    split[val_indices] = "random_val"
    split[test_indices] = "random_test"
    assignments = metadata[["file", "glaucoma", "race"]].copy()
    assignments["random_split"] = split
    assignments["seed"] = args.seed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(args.output, index=False)
    print(f"Saved {args.output} (seed={args.seed})")
    print(assignments["random_split"].value_counts().to_dict())
    print(
        assignments.groupby(["random_split", "race", "glaucoma"], observed=True)
        .size()
        .unstack(fill_value=0)
        .to_string()
    )


if __name__ == "__main__":
    main()
