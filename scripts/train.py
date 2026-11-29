import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

if __package__:
    from .dataset import RNFLTDataset
else:
    from dataset import RNFLTDataset


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, bins: int = 15
) -> float:
    edges = np.linspace(0, 1, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        in_bin = (probabilities > lower) & (probabilities <= upper)
        if in_bin.any():
            error += in_bin.mean() * abs(
                labels[in_bin].mean() - probabilities[in_bin].mean()
            )
    return float(error)


def _predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> np.ndarray:
    model.eval()
    probabilities = []
    with torch.no_grad():
        for images, _ in loader:
            logits = model(images.to(device)).squeeze(1)
            probabilities.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probabilities)


def _metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    races: np.ndarray,
) -> dict[str, float]:
    metrics = {
        "auroc": float(roc_auc_score(labels, probabilities)),
        "ece": _expected_calibration_error(labels, probabilities),
    }
    for race in np.unique(races):
        race_mask = races == race
        metrics[f"auroc_{race}"] = float(
            roc_auc_score(labels[race_mask], probabilities[race_mask])
        )
    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an RNFLT image classifier.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", "--batch-size", dest="bs", type=int, default=32)
    parser.add_argument("--lr", "--learning-rate", dest="lr", type=float, default=3e-4)
    parser.add_argument("--wd", "--weight-decay", dest="wd", type=float, default=1e-4)
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--aug", action="store_true")
    parser.add_argument(
        "--use_mask", "--use-mask", dest="use_mask", action="store_true"
    )
    parser.add_argument(
        "--split_col", "--split-col", dest="split_col", default="dev_split"
    )
    parser.add_argument(
        "--train_split", "--train-split", dest="train_split", default="dev_train"
    )
    parser.add_argument(
        "--eval_split", "--eval-split", dest="eval_split", default="dev_val"
    )
    parser.add_argument("--norm_path", "--norm-path", dest="norm_path", default=None)
    parser.add_argument("--mask_path", "--mask-path", dest="mask_path", default=None)
    parser.add_argument(
        "--save_last",
        "--save-last",
        dest="save_last",
        action="store_true",
        help="Save the final-epoch model instead of the best-AUROC model.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Required when evaluating a test split.",
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    args = parser.parse_args()

    if args.epochs < 1 or args.bs < 1:
        parser.error("--epochs and --bs must be positive.")
    if args.eval_split in {"test", "random_test"} and not args.final:
        parser.error("Pass --final to evaluate a test split.")
    return args


def main() -> None:
    args = _parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = _device()

    train_data = RNFLTDataset(
        args.split_col,
        args.train_split,
        aug=args.aug,
        use_mask=args.use_mask,
        norm_path=args.norm_path,
        mask_path=args.mask_path,
    )
    eval_data = RNFLTDataset(
        args.split_col,
        args.eval_split,
        use_mask=args.use_mask,
        norm_path=args.norm_path,
        mask_path=args.mask_path,
    )
    train_loader = DataLoader(
        train_data, batch_size=args.bs, shuffle=True, drop_last=True
    )
    eval_loader = DataLoader(eval_data, batch_size=64, shuffle=False)

    input_channels = 2 if args.use_mask else 1
    model = getattr(torchvision.models, args.arch)(
        weights="DEFAULT" if args.pretrained else None
    )
    pretrained_weights = model.conv1.weight.data
    model.conv1 = nn.Conv2d(
        input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    if args.pretrained:
        model.conv1.weight.data = (
            pretrained_weights.mean(dim=1, keepdim=True)
            .repeat(1, input_channels, 1, 1)
            / input_channels
        )
    model.fc = nn.Linear(model.fc.in_features, 1)
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.wd
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    criterion = nn.BCEWithLogitsLoss()
    run_name = f"{args.arch}_seed{args.seed}"
    args.out.mkdir(parents=True, exist_ok=True)

    best_auc = -1.0
    best_epoch = -1
    best_metrics: dict[str, float] | None = None
    best_probabilities: np.ndarray | None = None

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images).squeeze(1), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        scheduler.step()

        probabilities = _predict(model, eval_loader, device)
        metrics = _metrics(eval_data.labels, probabilities, eval_data.races)
        print(
            f"epoch {epoch:02d}: loss={total_loss / len(train_loader):.4f} "
            f"val_auroc={metrics['auroc']:.4f} val_ece={metrics['ece']:.4f}"
        )

        is_final_epoch = epoch == args.epochs - 1
        is_best_epoch = metrics["auroc"] > best_auc
        should_save = (args.save_last and is_final_epoch) or (
            not args.save_last and is_best_epoch
        )
        if should_save:
            torch.save(model.state_dict(), args.out / f"{run_name}.pt")
            best_epoch = epoch
            best_metrics = metrics
            best_probabilities = probabilities
            best_auc = metrics["auroc"]

    if best_metrics is None or best_probabilities is None:
        raise RuntimeError("Training completed without saving a model.")

    print(
        f"\n{'final' if args.save_last else 'best'} epoch {best_epoch}: "
        f"{json.dumps(best_metrics, indent=2)}"
    )
    np.save(args.out / f"{run_name}_probs.npy", best_probabilities)
    with (args.out / f"{run_name}.json").open("w") as results_file:
        json.dump(
            {
                "args": vars(args) | {"out": str(args.out)},
                "best_epoch": best_epoch,
                "metrics": best_metrics,
            },
            results_file,
            indent=2,
        )


if __name__ == "__main__":
    main()
