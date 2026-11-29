from __future__ import annotations

import argparse
import json
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.metrics import bootstrap_auroc_ci
from scripts.load_data import load_data


DEFAULT_SEED = 42
MODEL_NAME = "MLP + 3D CNN fusion"
RESULT_COLUMNS = [
    "model",
    "split",
    "race",
    "AUROC",
    "AUROC_CI_95_Lower",
    "AUROC_CI_95_Upper",
    "ECE_10_bins",
    "n",
    "glaucoma_cases",
]


class OCTTabularDataset(Dataset):
    def __init__(
        self,
        volumes: np.ndarray,
        volume_indices: np.ndarray,
        tabular: np.ndarray,
        labels: np.ndarray,
        mean: float,
        std: float,
        augment: bool = False,
        max_shift: int = 4,
    ) -> None:
        self.volumes = volumes
        self.volume_indices = volume_indices
        self.tabular = torch.from_numpy(tabular)
        self.labels = torch.from_numpy(labels.astype(np.int64))
        self.mean = mean
        self.std = std
        self.augment = augment
        self.max_shift = max_shift
        self.size = int(volumes.shape[1])

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        volume = np.asarray(self.volumes[self.volume_indices[index]])
        image = (
            torch.from_numpy(np.array(volume, copy=True, order="C")).float() - self.mean
        ) / self.std
        image = image.unsqueeze(0)
        if self.augment:
            shift = self.max_shift
            padded = nn.functional.pad(image, (shift,) * 6)
            dz, dy, dx = np.random.randint(0, 2 * shift + 1, size=3)
            image = padded[
                :,
                dz : dz + self.size,
                dy : dy + self.size,
                dx : dx + self.size,
            ]
        return image, self.tabular[index], self.labels[index]


class MLP3DCNNFusion(nn.Module):
    def __init__(
        self,
        tabular_size: int,
        arch: str = "r3d_18",
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.image_encoder = getattr(torchvision.models.video, arch)(
            weights="DEFAULT" if pretrained else None
        )
        stem = self.image_encoder.stem[0]
        self.image_encoder.stem[0] = nn.Conv3d(
            1,
            stem.out_channels,
            kernel_size=stem.kernel_size,
            stride=stem.stride,
            padding=stem.padding,
            bias=False,
        )
        if pretrained:
            self.image_encoder.stem[0].weight.data.copy_(
                stem.weight.data.mean(dim=1, keepdim=True)
            )
        image_size = self.image_encoder.fc.in_features
        self.image_encoder.fc = nn.Identity()

        self.tabular_encoder = nn.Sequential(
            nn.Linear(tabular_size, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 8),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(image_size + 8, 2)

    def forward(self, image: torch.Tensor, tabular: torch.Tensor) -> torch.Tensor:
        image_embedding = self.image_encoder(image)
        tabular_embedding = self.tabular_encoder(tabular)
        return self.classifier(torch.cat((image_embedding, tabular_embedding), dim=1))


def _training_normalization(
    volumes: np.ndarray,
    volume_indices: np.ndarray,
    chunk_size: int = 16,
) -> tuple[float, float]:
    total = 0.0
    squared_total = 0.0
    count = 0
    for start in range(0, len(volume_indices), chunk_size):
        batch = volumes[volume_indices[start : start + chunk_size]].astype(np.float64)
        total += float(batch.sum())
        squared_total += float(np.square(batch).sum())
        count += batch.size
    if count == 0:
        raise ValueError("Cannot fit OCT normalization without training volumes.")
    mean = total / count
    variance = squared_total / count - mean**2
    std = float(np.sqrt(max(variance, 0.0)))
    if not np.isfinite(mean) or not np.isfinite(std) or std == 0:
        raise ValueError("Training OCT volumes produced invalid normalization statistics.")
    return mean, std


def _ece(labels: np.ndarray, probabilities: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, bins + 1)
    result = 0.0
    confidence = np.maximum(probabilities, 1 - probabilities)
    correct = (probabilities >= 0.5) == labels
    for index in range(bins):
        in_bin = (
            (probabilities >= edges[index]) & (probabilities <= edges[index + 1])
            if index == 0
            else (probabilities > edges[index]) & (probabilities <= edges[index + 1])
        )
        if in_bin.any():
            result += in_bin.mean() * abs(
                correct[in_bin].mean() - confidence[in_bin].mean()
            )
    return float(result)


def _summarize_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    races: np.ndarray,
    split_name: str,
    seed: int,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    metrics: dict[str, float] = {}
    rows = []
    for race in ("white", "black", "asian", "overall"):
        subset = np.ones(len(labels), dtype=bool) if race == "overall" else races == race
        subset_labels = labels[subset]
        subset_probabilities = probabilities[subset]
        if np.unique(subset_labels).size != 2:
            raise ValueError(
                f"{split_name}/{race} subset must contain both label classes."
            )

        auroc = float(roc_auc_score(subset_labels, subset_probabilities))
        ece = _ece(subset_labels, subset_probabilities)
        lower, upper = bootstrap_auroc_ci(
            subset_labels, subset_probabilities, seed=seed
        )
        if race == "overall":
            metrics["auroc"] = auroc
            metrics["ece"] = ece
        else:
            metrics[f"auroc_{race}"] = auroc
        rows.append(
            {
                "model": MODEL_NAME,
                "split": split_name,
                "race": race.title(),
                "AUROC": auroc,
                "AUROC_CI_95_Lower": lower,
                "AUROC_CI_95_Upper": upper,
                "ECE_10_bins": ece,
                "n": int(subset.sum()),
                "glaucoma_cases": int(subset_labels.sum()),
            }
        )
    return metrics, rows


def _autocast(device: torch.device):
    return torch.autocast("cuda") if device.type == "cuda" else nullcontext()


def _predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probabilities = []
    labels = []
    with torch.inference_mode():
        for images, tabular, batch_labels in loader:
            with _autocast(device):
                logits = model(images.to(device), tabular.to(device))
            probabilities.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
            labels.append(batch_labels.numpy())
    return np.concatenate(probabilities), np.concatenate(labels)


def run_fusion(
    *,
    split_col: str = "random_split",
    feature_set: str = "RNFLT + age",
    arch: str = "r3d_18",
    size: int = 64,
    epochs: int = 15,
    batch_size: int = 8,
    patience: int = 5,
    learning_rate: float = 3e-4,
    weight_decay: float = 1e-4,
    seed: int = DEFAULT_SEED,
    pretrained: bool = False,
    augment: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    if epochs < 1 or batch_size < 1 or patience < 1 or size < 1:
        raise ValueError("epochs, batch_size, patience, and size must be positive.")
    data_dir = PROJECT_ROOT / "data" / "processed"
    data, feature_sets = load_data(split_col=split_col, data_dir=data_dir)
    if feature_set not in feature_sets:
        raise ValueError(
            f"Unknown feature set {feature_set!r}; choose from {sorted(feature_sets)}."
        )
    columns = feature_sets[feature_set]

    volume_path = data_dir / f"oct_vol{size}.npy"
    filenames_path = data_dir / "oct_files.txt"
    if not volume_path.is_file() or not filenames_path.is_file():
        raise FileNotFoundError(
            f"Expected {volume_path} and {filenames_path}; extract OCT volumes first."
        )
    volumes = np.load(volume_path, mmap_mode="r")
    volume_filenames = filenames_path.read_text().splitlines()
    if volumes.ndim != 4 or volumes.shape[1:] != (size, size, size):
        raise ValueError(
            f"Expected OCT volumes shaped (N, {size}, {size}, {size}), got {volumes.shape}."
        )
    data_filenames = data["filename"].astype(str)
    if len(volume_filenames) != len(volumes) or len(set(volume_filenames)) != len(
        volume_filenames
    ):
        raise ValueError("OCT filename index does not uniquely match the volume array.")
    volume_by_filename = {name: index for index, name in enumerate(volume_filenames)}
    if data_filenames.duplicated().any():
        raise ValueError("Tabular data contains duplicate filenames.")
    data_filename_set = set(data_filenames)
    volume_filename_set = set(volume_by_filename)
    if data_filename_set != volume_filename_set:
        missing = len(data_filename_set - volume_filename_set)
        extra = len(volume_filename_set - data_filename_set)
        raise ValueError(
            "OCT and tabular filenames must match exactly "
            f"(missing OCT volumes={missing}, extra OCT volumes={extra})."
        )
    volume_indices = data_filenames.map(volume_by_filename).to_numpy(dtype=np.int64)

    split_values = data["split"].to_numpy()
    train_indices = np.flatnonzero(split_values == "train")
    val_indices = np.flatnonzero(split_values == "val")
    test_indices = np.flatnonzero(split_values == "test")
    if not train_indices.size or not val_indices.size or not test_indices.size:
        raise ValueError("Train, validation, and test splits must all be non-empty.")

    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    amp = device.type == "cuda"

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    train_tabular = scaler.fit_transform(
        imputer.fit_transform(data.iloc[train_indices][columns])
    ).astype(np.float32)
    val_tabular = scaler.transform(
        imputer.transform(data.iloc[val_indices][columns])
    ).astype(np.float32)
    labels = data["label"].to_numpy(dtype=np.int64)
    mean, std = _training_normalization(volumes, volume_indices[train_indices])

    train_dataset = OCTTabularDataset(
        volumes,
        volume_indices[train_indices],
        train_tabular,
        labels[train_indices],
        mean,
        std,
        augment=augment,
    )
    val_dataset = OCTTabularDataset(
        volumes,
        volume_indices[val_indices],
        val_tabular,
        labels[val_indices],
        mean,
        std,
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=generator
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = MLP3DCNNFusion(len(columns), arch=arch, pretrained=pretrained).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    criterion = nn.CrossEntropyLoss()
    grad_scaler = torch.amp.GradScaler(enabled=amp)
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0
    stale_epochs = 0
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        example_count = 0
        for images, tabular, batch_labels in train_loader:
            images = images.to(device)
            tabular = tabular.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device):
                logits = model(images, tabular)
                loss = criterion(logits, batch_labels)
            grad_scaler.scale(loss).backward()
            grad_scaler.step(optimizer)
            grad_scaler.update()
            loss_total += loss.item() * len(batch_labels)
            example_count += len(batch_labels)
        scheduler.step()

        val_probabilities, val_labels = _predict(model, val_loader, device)
        selected_probabilities = np.where(
            val_labels == 1, val_probabilities, 1 - val_probabilities
        )
        val_loss = float(
            -np.log(np.clip(selected_probabilities, 1e-7, 1.0)).mean()
        )
        val_auc = float(roc_auc_score(val_labels, val_probabilities))
        print(
            f"epoch {epoch:02d}: "
            f"train_loss={loss_total / example_count:.4f} "
            f"val_loss={val_loss:.4f} val_auroc={val_auc:.4f}",
            flush=True,
        )
        if val_loss < best_loss - 1e-4:
            best_loss = val_loss
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_epoch = epoch
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model checkpoint.")
    model.load_state_dict(best_state)
    model.to(device).eval()
    val_probabilities, val_labels = _predict(model, val_loader, device)
    elapsed = time.perf_counter() - started

    output_dir = output_dir or PROJECT_ROOT / "results" / split_col / "mlp_3d_cnn_fusion"
    output_dir.mkdir(parents=True, exist_ok=True)
    name = f"{arch}_{feature_set.lower().replace(' ', '_').replace('+', 'plus')}_seed{seed}"
    checkpoint_path = output_dir / f"{name}.pt"
    torch.save(
        {
            "model_state": best_state,
            "arch": arch,
            "feature_set": feature_set,
            "feature_columns": columns,
            "tabular_imputer_statistics": imputer.statistics_.tolist(),
            "tabular_scaler_mean": scaler.mean_.tolist(),
            "tabular_scaler_scale": scaler.scale_.tolist(),
            "oct_mean": mean,
            "oct_std": std,
            "oct_size": size,
            "best_epoch": best_epoch,
            "seed": seed,
        },
        checkpoint_path,
    )

    test_tabular = scaler.transform(
        imputer.transform(data.iloc[test_indices][columns])
    ).astype(np.float32)
    test_dataset = OCTTabularDataset(
        volumes,
        volume_indices[test_indices],
        test_tabular,
        labels[test_indices],
        mean,
        std,
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    test_probabilities, test_labels = _predict(model, test_loader, device)
    val_races = data.iloc[val_indices]["race"].to_numpy()
    test_races = data.iloc[test_indices]["race"].to_numpy()
    val_metrics, val_result_rows = _summarize_metrics(
        val_labels,
        val_probabilities,
        val_races,
        "Validation",
        seed,
    )
    test_metrics, test_result_rows = _summarize_metrics(
        test_labels,
        test_probabilities,
        test_races,
        "Test",
        seed,
    )
    prediction_rows = []
    for split_name, indices, labels_for_split, races, probabilities in (
        ("Validation", val_indices, val_labels, val_races, val_probabilities),
        ("Test", test_indices, test_labels, test_races, test_probabilities),
    ):
        prediction_rows.extend(
            {
                "filename": filename,
                "split": split_name,
                "race": race,
                "label": int(label),
                "probability": float(probability),
                "predicted_label": int(probability >= 0.5),
            }
            for filename, race, label, probability in zip(
                data.iloc[indices]["filename"],
                races,
                labels_for_split,
                probabilities,
            )
        )
    predictions_path = output_dir / f"{name}_predictions.csv"
    results_path = output_dir / f"{name}_results.csv"
    pd.DataFrame(prediction_rows).to_csv(predictions_path, index=False)
    results = pd.DataFrame(
        val_result_rows + test_result_rows,
        columns=RESULT_COLUMNS,
    )
    results.to_csv(results_path, index=False)
    print(results.to_string(index=False))
    result = {
        "arch": arch,
        "feature_set": feature_set,
        "feature_columns": columns,
        "best_epoch": best_epoch,
        "training_seconds": elapsed,
        "validation": val_metrics,
        "test": test_metrics,
        "checkpoint": str(checkpoint_path),
        "predictions_csv": str(predictions_path),
        "results_csv": str(results_path),
    }
    (output_dir / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(f"Saved predictions and summary metrics under {output_dir.resolve()}.")
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a late-fusion MLP and 3D ResNet-18 on OCT and RNFLT data."
    )
    parser.add_argument("--split-col", default="random_split")
    parser.add_argument("--feature-set", default="RNFLT + age")
    parser.add_argument("--arch", default="r3d_18", choices=["r3d_18", "mc3_18"])
    parser.add_argument("--size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run_fusion(
        split_col=args.split_col,
        feature_set=args.feature_set,
        arch=args.arch,
        size=args.size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        patience=args.patience,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        pretrained=args.pretrained,
        augment=args.augment,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
