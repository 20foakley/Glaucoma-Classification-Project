import json
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from .image_alignment import (
        image_indices_from_features,
        validate_image_feature_order,
    )
    from .random_split import PROJECT_ROOT, attach_random_split
else:
    from image_alignment import (
        image_indices_from_features,
        validate_image_feature_order,
    )
    from random_split import PROJECT_ROOT, attach_random_split


DATA_DIR = PROJECT_ROOT / "data" / "processed"
CLIP_VALUE = 400.0
TRAIN_SPLIT = "random_train"
CHUNK_SIZE = 32


def _fit_normalization(
    images: np.ndarray, row_indices: np.ndarray
) -> tuple[float, float]:
    pixel_sum = 0.0
    pixel_sum_squares = 0.0
    pixel_count = 0

    for start in range(0, len(row_indices), CHUNK_SIZE):
        indices = row_indices[start : start + CHUNK_SIZE]
        batch = np.asarray(images[indices], dtype=np.float32)
        valid_pixels = np.clip(batch[batch > 0], 0, CLIP_VALUE).astype(np.float64)
        pixel_sum += float(valid_pixels.sum())
        pixel_sum_squares += float(np.square(valid_pixels).sum())
        pixel_count += valid_pixels.size

    if pixel_count == 0:
        raise ValueError("The random training split has no valid RNFLT pixels.")

    mean = pixel_sum / pixel_count
    variance = pixel_sum_squares / pixel_count - mean**2
    std = float(np.sqrt(max(variance, 0.0)))
    if not np.isfinite(std) or std == 0:
        raise ValueError(
            "Random-training RNFLT standard deviation must be finite and nonzero."
        )
    return mean, std


def main() -> None:
    metadata_path = DATA_DIR / "meta.csv"
    features_path = DATA_DIR / "rnflt_features.csv"
    split_path = DATA_DIR / "random_split.csv"
    metadata = attach_random_split(
        pd.read_csv(metadata_path),
        split_path,
    )
    split_manifest = pd.read_csv(split_path)
    if "seed" not in split_manifest.columns or split_manifest["seed"].nunique() != 1:
        raise ValueError("Random split manifest must contain one consistent seed.")
    split_seed = int(split_manifest["seed"].iloc[0])

    features = pd.read_csv(features_path)
    image_indices = image_indices_from_features(metadata, features)
    image_path = DATA_DIR / "rnflt_raw.npy"
    if not image_path.is_file():
        image_path = DATA_DIR / "rnflt.npy"
    if not image_path.is_file():
        raise FileNotFoundError(
            f"RNFLT maps not found at {DATA_DIR / 'rnflt_raw.npy'} or "
            f"{DATA_DIR / 'rnflt.npy'}."
        )

    images = np.load(image_path, mmap_mode="r")
    if images.ndim != 3 or len(images) != len(metadata):
        raise ValueError("RNFLT maps must be a 3D array aligned with metadata.")
    alignment_correlation = validate_image_feature_order(images, features)

    training_mask = metadata["random_split"].eq(TRAIN_SPLIT).to_numpy()
    training_rows = image_indices[training_mask]
    mean, std = _fit_normalization(images, training_rows)

    normalized_path = DATA_DIR / "rnflt_norm_random.npy"
    mask_path = DATA_DIR / "rnflt_mask_random.npy"
    normalized = np.lib.format.open_memmap(
        normalized_path,
        mode="w+",
        dtype=np.float32,
        shape=images.shape,
    )
    mask = np.lib.format.open_memmap(
        mask_path,
        mode="w+",
        dtype=np.float32,
        shape=images.shape,
    )

    for start in range(0, len(images), CHUNK_SIZE):
        metadata_rows = np.arange(start, min(start + CHUNK_SIZE, len(images)))
        source_rows = image_indices[metadata_rows]
        batch = np.asarray(images[source_rows], dtype=np.float32)
        valid = batch > 0
        clean = np.clip(np.where(valid, batch, 0), 0, CLIP_VALUE)
        mask[metadata_rows] = valid.astype(np.float32)
        normalized[metadata_rows] = np.where(valid, (clean - mean) / std, 0)

    normalized.flush()
    mask.flush()
    stats_path = DATA_DIR / "norm_stats_random.json"
    stats_path.write_text(
        json.dumps(
            {
                "mu": mean,
                "sd": std,
                "clip": CLIP_VALUE,
                "fit_split": TRAIN_SPLIT,
                "split_seed": split_seed,
                "image_order_correlation": alignment_correlation,
                "image_order_source": str(image_path),
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"Saved normalized RNFLT maps {normalized.shape} to {normalized_path}; "
        f"training mean={mean:.2f}, std={std:.2f}; "
        f"image-feature order correlation={alignment_correlation:.4f}."
    )


if __name__ == "__main__":
    main()
