import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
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


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score saved RNFLT image classifiers.")
    parser.add_argument("--runs", type=Path, default=Path("results/runs_full"))
    parser.add_argument("--arch", default="resnet18")
    parser.add_argument("--split_col", "--split-col", dest="split_col", default="split")
    parser.add_argument(
        "--eval_split", "--eval-split", dest="eval_split", default="test"
    )
    parser.add_argument(
        "--use_mask", "--use-mask", dest="use_mask", action="store_true"
    )
    parser.add_argument("--norm_path", "--norm-path", dest="norm_path", default=None)
    parser.add_argument("--mask_path", "--mask-path", dest="mask_path", default=None)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output folder; defaults to <runs>_<eval_split>.",
    )
    parser.add_argument(
        "--final",
        action="store_true",
        help="Required when scoring a test split.",
    )
    args = parser.parse_args()

    if args.eval_split in {"test", "random_test"} and not args.final:
        parser.error("Pass --final to score a test split.")
    return args


def main() -> None:
    args = _parse_args()
    output_dir = args.out or Path(f"{args.runs}_{args.eval_split}")
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = RNFLTDataset(
        args.split_col,
        args.eval_split,
        use_mask=args.use_mask,
        norm_path=args.norm_path,
        mask_path=args.mask_path,
    )
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    device = _device()

    def build_model() -> nn.Module:
        model = getattr(torchvision.models, args.arch)(weights=None)
        input_channels = 2 if args.use_mask else 1
        model.conv1 = nn.Conv2d(
            input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        model.fc = nn.Linear(model.fc.in_features, 1)
        return model.to(device)

    weight_files = sorted(args.runs.glob(f"{args.arch}_seed*.pt"))
    if not weight_files:
        raise FileNotFoundError(f"No {args.arch} checkpoints found in {args.runs}.")

    for weight_path in weight_files:
        model = build_model()
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.eval()

        probabilities = []
        with torch.no_grad():
            for images, _ in loader:
                logits = model(images.to(device)).squeeze(1)
                probabilities.append(torch.sigmoid(logits).cpu().numpy())

        output_path = output_dir / f"{weight_path.stem}_probs.npy"
        np.save(output_path, np.concatenate(probabilities))
        print(f"{weight_path.stem}: scored {len(dataset)} patients")

    print(f"Predictions saved to {output_dir}.")


if __name__ == "__main__":
    main()
