from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "random_split.csv"
EXPECTED_COUNTS = {
    "random_train": 2100,
    "random_val": 300,
    "random_test": 900,
}


def attach_random_split(
    metadata: pd.DataFrame, split_path: Path = SPLIT_PATH
) -> pd.DataFrame:
    key = "filename" if "filename" in metadata.columns else "file"
    if key not in metadata.columns:
        raise ValueError("Metadata must contain a filename or file column.")
    if not split_path.is_file():
        raise FileNotFoundError(
            f"Random split file not found: {split_path}. "
            "Run `python -m scripts.create_random_split --seed 42` first."
        )

    assignments = pd.read_csv(split_path)
    required = {key, "glaucoma", "race", "random_split"}
    if not required.issubset(assignments.columns):
        raise ValueError(f"{split_path} must contain columns {sorted(required)}.")
    if assignments[key].duplicated().any():
        raise ValueError("Random split file contains duplicate patient filenames.")

    aligned = metadata[[key, "glaucoma", "race"]].merge(
        assignments[[key, "glaucoma", "race", "random_split"]],
        on=key,
        how="outer",
        suffixes=("_metadata", "_split"),
        validate="one_to_one",
        indicator=True,
        sort=False,
    )
    if len(aligned) != len(metadata) or not aligned["_merge"].eq("both").all():
        raise ValueError("Random split filenames do not exactly match the metadata.")
    for column in ("glaucoma", "race"):
        if not aligned[f"{column}_metadata"].astype(str).equals(
            aligned[f"{column}_split"].astype(str)
        ):
            raise ValueError(f"Random split {column} values do not match metadata.")

    counts = assignments["random_split"].value_counts().to_dict()
    if counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Expected random split counts {EXPECTED_COUNTS}, found {counts}."
        )

    split_by_filename = assignments.set_index(key)["random_split"]
    result = metadata.copy()
    result["random_split"] = result[key].map(split_by_filename)
    if result["random_split"].isna().any():
        raise ValueError("Some metadata rows are missing random split assignments.")
    return result
