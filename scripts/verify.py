from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .extract import (
        ARCHIVE_PATH,
        EXPECTED_SPLITS,
        OUTPUT_DIR,
        VOLUME_SIZE,
        _load_patient,
        _sources,
    )
else:
    from extract import (
        ARCHIVE_PATH,
        EXPECTED_SPLITS,
        OUTPUT_DIR,
        VOLUME_SIZE,
        _load_patient,
        _sources,
    )


def _check(name: str, condition: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if condition else 'FAIL'}] {name} {detail}")
    return condition


def main() -> None:
    sources = _sources()
    rnflt = np.load(OUTPUT_DIR / "rnflt_raw.npy", mmap_mode="r")
    volumes = np.load(OUTPUT_DIR / f"oct_vol{VOLUME_SIZE}.npy", mmap_mode="r")
    metadata = pd.read_csv(OUTPUT_DIR / "meta.csv")
    filenames = (OUTPUT_DIR / "oct_files.txt").read_text().splitlines()
    results = [
        _check(
            "array shapes/dtypes",
            rnflt.shape == (3300, 200, 200)
            and rnflt.dtype == np.float32
            and volumes.shape == (3300, VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE)
            and volumes.dtype == np.uint8,
            f"RNFLT={rnflt.shape}/{rnflt.dtype}, OCT={volumes.shape}/{volumes.dtype}",
        ),
        _check(
            "metadata and image row alignment",
            len(metadata) == len(rnflt) == len(volumes) == len(filenames) == len(sources)
            and metadata["file"].tolist() == filenames
            and filenames == [filename for filename, _, _ in sources],
        ),
        _check("unique filenames", metadata["file"].is_unique),
        _check("finite RNFLT values", bool(np.isfinite(rnflt).all())),
        _check("metadata has no nulls", not metadata.isnull().any().any()),
        _check(
            "official split counts",
            metadata["split"].value_counts().to_dict() == EXPECTED_SPLITS,
            str(metadata["split"].value_counts().to_dict()),
        ),
        _check("binary labels", set(metadata["glaucoma"].unique()) == {0, 1}),
        _check(
            "non-empty OCT volumes",
            bool((np.asarray(volumes).mean(axis=(1, 2, 3)) > 0).all()),
        ),
    ]

    rng = np.random.default_rng(42)
    sample_indices = rng.choice(len(sources), size=100, replace=False)
    archive = zipfile.ZipFile(ARCHIVE_PATH) if ARCHIVE_PATH.is_file() else None
    try:
        mismatches = []
        for index in sample_indices:
            filename, split, source = sources[int(index)]
            patient = _load_patient(source, archive)
            row = metadata.iloc[index]
            if (
                not np.array_equal(patient["rnflt"], rnflt[index])
                or not np.array_equal(patient["oct"], volumes[index])
                or row["file"] != filename
                or row["split"] != split
                or int(row["glaucoma"]) != patient["glaucoma"]
                or row["race"] != patient["race"]
            ):
                mismatches.append(filename)
    finally:
        if archive is not None:
            archive.close()
    results.append(
        _check(
            "100 source samples match extracted arrays and metadata",
            not mismatches,
            f"mismatches={mismatches[:5]}",
        )
    )

    features_path = OUTPUT_DIR / "rnflt_features.csv"
    if features_path.is_file():
        features = pd.read_csv(features_path)
        results.append(
            _check(
                "RNFLT feature filenames align",
                "filename" in features.columns
                and features["filename"].is_unique
                and set(features["filename"]) == set(filenames),
            )
        )

    print("\nALL CHECKS PASSED" if all(results) else "\nCHECKS FAILED")
    if not all(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
