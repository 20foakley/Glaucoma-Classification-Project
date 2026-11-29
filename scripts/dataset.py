from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as functional
from torch.utils.data import Dataset

if __package__:
    from .random_split import PROJECT_ROOT, attach_random_split
else:
    from random_split import PROJECT_ROOT, attach_random_split


DATA_DIR = PROJECT_ROOT / "data" / "processed"


class RNFLTDataset(Dataset):
    """Load normalized RNFLT maps, labels, and race metadata for one split."""

    def __init__(
        self,
        split_col: str,
        split_name: str,
        aug: bool = False,
        use_mask: bool = False,
        max_shift: int = 10,
        norm_path: str | Path | None = None,
        mask_path: str | Path | None = None,
    ) -> None:
        metadata = pd.read_csv(DATA_DIR / "meta.csv")
        if split_col == "random_split":
            metadata = attach_random_split(metadata)
        if split_col not in metadata.columns:
            raise ValueError(f"Metadata does not contain split column {split_col!r}.")

        indices = np.flatnonzero(metadata[split_col].to_numpy() == split_name)
        if not indices.size:
            raise ValueError(f"No rows found for {split_col}={split_name}.")

        normalized_path = Path(norm_path) if norm_path else DATA_DIR / "rnflt_norm.npy"
        self.images = np.load(normalized_path, mmap_mode="r")[indices].copy()
        if use_mask:
            valid_mask_path = (
                Path(mask_path) if mask_path else DATA_DIR / "rnflt_mask.npy"
            )
            self.mask = np.load(valid_mask_path, mmap_mode="r")[indices].copy()
        else:
            self.mask = None

        self.labels = metadata["glaucoma"].to_numpy()[indices].astype(np.float32)
        self.races = metadata["race"].to_numpy()[indices]
        self.augment = aug
        self.max_shift = max_shift

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(self.images[index]).unsqueeze(0)
        if self.mask is not None:
            valid_mask = torch.from_numpy(self.mask[index]).unsqueeze(0)
            image = torch.cat((image, valid_mask), dim=0)

        if self.augment:
            shift = self.max_shift
            dx, dy = np.random.randint(-shift, shift + 1, size=2)
            image = functional.pad(image, (shift, shift, shift, shift))
            image = image[
                :,
                shift + dy : shift + dy + 200,
                shift + dx : shift + dx + 200,
            ]

        label = torch.tensor(self.labels[index])
        return image, label
