import numpy as np
import pandas as pd


def image_indices_from_features(
    metadata: pd.DataFrame, features: pd.DataFrame
) -> np.ndarray:
    metadata_key = "filename" if "filename" in metadata.columns else "file"
    if metadata_key not in metadata.columns or "filename" not in features.columns:
        raise ValueError("Metadata and RNFLT features must contain filename keys.")
    if metadata[metadata_key].duplicated().any() or features["filename"].duplicated().any():
        raise ValueError("Image alignment requires unique patient filenames.")
    if len(metadata) != len(features):
        raise ValueError("Metadata and RNFLT feature row counts do not match.")

    feature_rows = pd.Series(np.arange(len(features)), index=features["filename"])
    image_indices = metadata[metadata_key].map(feature_rows)
    if image_indices.isna().any():
        raise ValueError("Some metadata filenames are missing from RNFLT features.")
    return image_indices.to_numpy(dtype=np.int64)


def validate_image_feature_order(
    images: np.ndarray, features: pd.DataFrame, chunk_size: int = 32
) -> float:
    if "rnfl_mean" not in features.columns or len(images) != len(features):
        raise ValueError("RNFLT maps and features cannot be aligned by row order.")

    image_means = np.empty(len(images), dtype=np.float64)
    for start in range(0, len(images), chunk_size):
        stop = min(start + chunk_size, len(images))
        batch = np.asarray(images[start:stop], dtype=np.float32)
        valid = batch > 0
        counts = valid.sum(axis=(1, 2))
        if (counts == 0).any():
            raise ValueError("An RNFLT image contains no valid pixels.")
        image_means[start:stop] = np.where(valid, batch, 0).sum(axis=(1, 2)) / counts

    feature_means = pd.to_numeric(features["rnfl_mean"], errors="coerce").to_numpy()
    if not np.isfinite(feature_means).all():
        raise ValueError("RNFLT mean features must be finite to verify image ordering.")
    correlation = float(np.corrcoef(image_means, feature_means)[0, 1])
    if not np.isfinite(correlation) or correlation < 0.95:
        raise ValueError(
            "RNFLT map order does not match rnflt_features.csv "
            f"(mean-pixel correlation={correlation:.3f})."
        )
    return correlation
