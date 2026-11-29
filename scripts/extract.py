from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "harvard_gf" / "Dataset"
ARCHIVE_PATH = RAW_DIR / "dataset.zip"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
VOLUME_SIZE = 64
EXPECTED_SPLITS = {"train": 2100, "val": 300, "test": 900}
ARCHIVE_SPLITS = {
    "training": "train",
    "validation": "val",
    "test": "test",
}


def _sources() -> list[tuple[str, str, str | Path]]:
    if ARCHIVE_PATH.is_file():
        with zipfile.ZipFile(ARCHIVE_PATH) as archive:
            sources = [
                (Path(name).name, ARCHIVE_SPLITS[Path(name).parent.name.lower()], name)
                for name in archive.namelist()
                if re.fullmatch(r"(Training|Validation|Test)/data_\d+\.npz", name, re.I)
            ]
    else:
        sources = []
        for path in RAW_DIR.rglob("data_*.npz"):
            split_name = path.parent.name.lower()
            if split_name not in ARCHIVE_SPLITS:
                raise ValueError(f"Unrecognized raw data split directory: {path.parent}")
            sources.append(
                (path.name, ARCHIVE_SPLITS[split_name], path)
            )

    sources.sort(key=lambda item: item[0])
    filenames = [filename for filename, _, _ in sources]
    if len(filenames) != sum(EXPECTED_SPLITS.values()):
        raise ValueError(
            f"Expected {sum(EXPECTED_SPLITS.values())} patient files, found {len(filenames)}."
        )
    if len(set(filenames)) != len(filenames):
        raise ValueError("Raw patient filenames must be unique across splits.")
    counts = pd.Series([split for _, split, _ in sources]).value_counts().to_dict()
    if counts != EXPECTED_SPLITS:
        raise ValueError(f"Expected split counts {EXPECTED_SPLITS}, found {counts}.")
    return sources


def _load_patient(source: str | Path, archive: zipfile.ZipFile | None) -> dict:
    if archive is None:
        loaded = np.load(source, allow_pickle=True)
    else:
        loaded = np.load(io.BytesIO(archive.read(str(source))), allow_pickle=True)
    with loaded as data:
        rnflt = np.asarray(data["rnflt"], dtype=np.float32)
        volume = np.asarray(data["oct_bscans"])
        if rnflt.shape != (200, 200):
            raise ValueError(f"Expected RNFLT map shape (200, 200), got {rnflt.shape}.")
        if volume.shape != (200, 200, 200) or volume.dtype != np.uint8:
            raise ValueError(
                "Expected OCT B-scans shaped (200, 200, 200) with dtype uint8, "
                f"got {volume.shape} with dtype {volume.dtype}."
            )
        downsampled = F.adaptive_avg_pool3d(
            torch.from_numpy(volume).float()[None, None],
            (VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE),
        )[0, 0].round().clamp(0, 255).to(torch.uint8).numpy()
        return {
            "rnflt": rnflt,
            "oct": downsampled,
            "glaucoma": int(data["glaucoma"]),
            "race": str(data["race"]),
            "male": int(data["male"]),
            "age": float(data["age"]),
            "md": float(data["md"]),
        }


def main() -> None:
    sources = _sources()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rnflt_tmp = OUTPUT_DIR / "rnflt_raw.tmp.npy"
    oct_tmp = OUTPUT_DIR / f"oct_vol{VOLUME_SIZE}.tmp.npy"
    rnflt = np.lib.format.open_memmap(
        rnflt_tmp, mode="w+", dtype=np.float32, shape=(len(sources), 200, 200)
    )
    oct_volumes = np.lib.format.open_memmap(
        oct_tmp,
        mode="w+",
        dtype=np.uint8,
        shape=(len(sources), VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE),
    )
    metadata_rows = []
    archive_context = (
        zipfile.ZipFile(ARCHIVE_PATH) if ARCHIVE_PATH.is_file() else None
    )
    try:
        for index, (filename, split, source) in enumerate(sources):
            patient = _load_patient(source, archive_context)
            rnflt[index] = patient.pop("rnflt")
            oct_volumes[index] = patient.pop("oct")
            metadata_rows.append({"file": filename, "split": split, **patient})
            if (index + 1) % 300 == 0:
                print(f"Processed {index + 1}/{len(sources)} patients", flush=True)
    except Exception:
        rnflt.flush()
        oct_volumes.flush()
        raise
    finally:
        if archive_context is not None:
            archive_context.close()

    rnflt.flush()
    oct_volumes.flush()
    metadata = pd.DataFrame(metadata_rows)
    metadata_path = OUTPUT_DIR / "meta.csv"
    metadata_tmp = OUTPUT_DIR / "meta.tmp.csv"
    metadata.to_csv(metadata_tmp, index=False)
    filenames_path = OUTPUT_DIR / "oct_files.txt"
    filenames_tmp = OUTPUT_DIR / "oct_files.tmp.txt"
    filenames_tmp.write_text("\n".join(filename for filename, _, _ in sources) + "\n")

    os.replace(rnflt_tmp, OUTPUT_DIR / "rnflt_raw.npy")
    os.replace(oct_tmp, OUTPUT_DIR / f"oct_vol{VOLUME_SIZE}.npy")
    os.replace(metadata_tmp, metadata_path)
    os.replace(filenames_tmp, filenames_path)
    print(
        f"Saved {len(metadata)} patients: RNFLT {rnflt.shape}, "
        f"OCT {oct_volumes.shape}; split counts={metadata['split'].value_counts().to_dict()}"
    )
    if ARCHIVE_PATH.is_file():
        print("Read the source ZIP directly; full raw-data expansion was not required.")


if __name__ == "__main__":
    main()
