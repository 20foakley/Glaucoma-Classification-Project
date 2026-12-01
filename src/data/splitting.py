from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


SPLIT_COUNTS = {"train": 2100, "val": 300, "test": 900}


def create_random_split(metadata: pd.DataFrame, seed: int) -> pd.DataFrame:
    if seed < 0:
        raise ValueError("Split seed must be non-negative.")
    if "filename" not in metadata or "race" not in metadata:
        raise ValueError("Metadata must contain filename and race columns.")
    if metadata["filename"].duplicated().any():
        raise ValueError("Metadata contains duplicate filenames.")

    label_column = "label" if "label" in metadata else "glaucoma"
    if label_column not in metadata:
        raise ValueError("Metadata must contain label or glaucoma.")
    labels = metadata[label_column].astype(str).str.strip().str.lower().replace(
        {"no": "0", "yes": "1"}
    )
    labels = pd.to_numeric(labels, errors="coerce")
    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError("Labels must contain only binary 0/1 or 'yes'/'no' values.")
    labels = labels.astype(np.int64)
    races = metadata["race"].astype(str).str.strip().str.lower()
    strata = labels.astype(str) + "_" + races

    if len(metadata) != sum(SPLIT_COUNTS.values()):
        raise ValueError(
            f"Expected {sum(SPLIT_COUNTS.values())} patients, found {len(metadata)}."
        )

    indices = np.arange(len(metadata))
    remaining, test_indices = train_test_split(
        indices,
        test_size=SPLIT_COUNTS["test"],
        stratify=strata,
        random_state=seed,
    )
    train_indices, val_indices = train_test_split(
        remaining,
        test_size=SPLIT_COUNTS["val"],
        stratify=strata.iloc[remaining],
        random_state=seed,
    )

    assignments = np.empty(len(metadata), dtype=object)
    assignments[train_indices] = "train"
    assignments[val_indices] = "val"
    assignments[test_indices] = "test"
    return pd.DataFrame(
        {
            "filename": metadata["filename"].to_numpy(),
            "label": labels.to_numpy(),
            "race": metadata["race"].to_numpy(),
            "split": assignments,
            "split_seed": seed,
        }
    )
