from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"
SUMMARY_PATH = PROJECT_ROOT / "data" / "raw" / "harvard_gf" / "ReadMe" / "data_summary.csv"


def _read_inputs() -> tuple[pd.DataFrame, np.ndarray]:
    if not SUMMARY_PATH.is_file():
        raise FileNotFoundError(f"Dataset summary not found: {SUMMARY_PATH}")
    maps_path = DATA_DIR / "rnflt_raw.npy"
    if not maps_path.is_file():
        raise FileNotFoundError(f"RNFLT maps not found: {maps_path}")

    metadata = pd.read_csv(SUMMARY_PATH)
    maps = np.load(maps_path, mmap_mode="r")
    if maps.ndim != 3 or maps.shape[1:] != (200, 200) or len(maps) != len(metadata):
        raise ValueError(
            f"Expected RNFLT maps shaped ({len(metadata)}, 200, 200), got {maps.shape}."
        )
    filenames_path = DATA_DIR / "oct_files.txt"
    if filenames_path.is_file():
        filenames = filenames_path.read_text().splitlines()
        if filenames != metadata["filename"].astype(str).tolist():
            raise ValueError("RNFLT map order does not match the dataset summary.")
    return metadata, maps


def _metadata(summary: pd.DataFrame, maps: np.ndarray) -> pd.DataFrame:
    metadata = summary.copy()
    labels = metadata["glaucoma"].astype(str).str.strip().str.lower().map(
        {"no": 0, "yes": 1}
    )
    if labels.isna().any():
        raise ValueError("Dataset summary contains invalid glaucoma labels.")
    metadata["glaucoma"] = labels.astype(int)
    metadata["label"] = labels.astype(int)
    metadata["split"] = metadata["use"].map(
        {"training": "train", "validation": "val", "test": "test"}
    )
    if metadata["split"].isna().any():
        raise ValueError("Dataset summary contains unsupported predefined splits.")
    metadata["race"] = metadata["race"].astype(str).str.strip().str.lower()
    metadata["md"] = np.nan
    return metadata


def _quality(metadata: pd.DataFrame, maps: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "filename": metadata["filename"],
            "zero_frac": [
                float(np.mean(np.asarray(maps[index]) == 0))
                for index in range(len(metadata))
            ],
        }
    )


def _features(metadata: pd.DataFrame, maps: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    yy, xx = np.mgrid[0:200, 0:200]
    structural_rows = []
    rnflt_rows = []
    ring_radius, ring_width = 58, 4

    for index, filename in enumerate(metadata["filename"]):
        image = np.asarray(maps[index])
        cup = image == -2
        disc = image < 0
        cup_pixels = int(cup.sum())
        disc_pixels = int(disc.sum())
        cup_height = int(cup.any(axis=1).sum())
        disc_height = int(disc.any(axis=1).sum())
        structural_rows.append(
            {
                "filename": filename,
                "cup_px": cup_pixels,
                "disc_px": disc_pixels,
                "cdr_area": cup_pixels / max(disc_pixels, 1),
                "vcdr": cup_height / max(disc_height, 1),
            }
        )

        valid = image > 0
        values = np.clip(image, 0, 400)
        if disc.any():
            center_y, center_x = yy[disc].mean(), xx[disc].mean()
            distance = np.hypot(yy - center_y, xx - center_x)
            angle = np.degrees(np.arctan2(center_y - yy, xx - center_x)) % 360
            ring = valid & (np.abs(distance - ring_radius) <= ring_width)

            def sector(lower: int, upper: int) -> float:
                selected = ring & (angle >= lower) & (angle < upper)
                return float(values[selected].mean()) if selected.any() else float("nan")

            superior, inferior = sector(45, 135), sector(225, 315)
            horizontal = ring & (
                (angle < 45)
                | (angle >= 315)
                | ((angle >= 135) & (angle < 225))
            )
            ring_mean = float(values[ring].mean()) if ring.any() else float("nan")
            horizontal_mean = (
                float(values[horizontal].mean()) if horizontal.any() else float("nan")
            )
            hcdr = cup.any(axis=0).sum() / max(disc.any(axis=0).sum(), 1)
        else:
            superior = inferior = horizontal_mean = ring_mean = float("nan")
            hcdr = float("nan")
        valid_values = values[valid]
        rnflt_rows.append(
            {
                "filename": filename,
                "hcdr": hcdr,
                "rim_px": int((image == -1).sum()),
                "rnfl_mean": float(valid_values.mean()) if valid_values.size else float("nan"),
                "rnfl_p10": (
                    float(np.percentile(valid_values, 10)) if valid_values.size else float("nan")
                ),
                "ring_mean": ring_mean,
                "ring_sup": superior,
                "ring_inf": inferior,
                "ring_horiz": horizontal_mean,
                "si_asym": abs(superior - inferior),
            }
        )

    return pd.DataFrame(structural_rows), pd.DataFrame(rnflt_rows)


def _write_or_validate(path: Path, frame: pd.DataFrame) -> None:
    if path.exists():
        existing = pd.read_csv(path)
        if not existing["filename"].astype(str).equals(frame["filename"].astype(str)):
            raise ValueError(f"Existing data does not align with the raw cohort: {path}")
        return
    frame.to_csv(path, index=False)
    print(f"Created {path}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    summary, maps = _read_inputs()
    metadata = _metadata(summary, maps)
    structure, rnflt = _features(metadata, maps)
    _write_or_validate(DATA_DIR / "meta.csv", metadata)
    _write_or_validate(DATA_DIR / "structural_features.csv", structure)
    _write_or_validate(DATA_DIR / "rnflt_features.csv", rnflt)
    _write_or_validate(DATA_DIR / "quality.csv", _quality(metadata, maps))


if __name__ == "__main__":
    main()
