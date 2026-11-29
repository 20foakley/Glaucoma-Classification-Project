import argparse
import os
import re

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import GFDataset
from src.models.fusion import FusionModel


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def parse_model(name):
    """gmu_rnflt+tab_pd15 -> ("gmu", ["rnflt", "tab"], 0.15)"""
    m = re.fullmatch(r"(single|concat|gmu|xattn)_([a-z+]+?)(?:_pd(\d+))?", name)
    if not m:
        raise SystemExit(f"cannot parse model name {name!r}")
    return m.group(1), m.group(2).split("+"), int(m.group(3) or 0) / 100


@torch.no_grad()
def train_means(branches):
    """Mean training input per branch: the 'no information' replacement."""
    dl = DataLoader(GFDataset("train", modalities=tuple(branches)), batch_size=256, num_workers=0)
    sums: dict[str, torch.Tensor] = {}
    n = 0
    for batch in dl:
        for b in branches:
            s = batch[b].sum(0)
            sums[b] = sums[b] + s if b in sums else s
        n += len(batch["label"])
    return {b: sums[b] / n for b in branches}


def logit_np(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def mean_sd(vals):
    return f"{np.mean(vals):+.3f} ± {np.std(vals):.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. gmu_rnflt+tab, gmu_rnflt+tab_pd15, concat_rnflt+tab")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--ckpt", default="results/checkpoints")
    args = ap.parse_args()

    fusion, branches, p_drop = parse_model(args.model)
    if fusion not in ("gmu", "concat") or len(branches) < 2:
        raise SystemExit("ablation needs a gmu or concat model with at least two branches")
    dev = pick_device()
    base = {b: v.to(dev) for b, v in train_means(branches).items()}
    dl = DataLoader(GFDataset(args.split, modalities=tuple(branches)), batch_size=64, num_workers=0)

    rows = []
    for seed in args.seeds:
        model = FusionModel(branches, fusion, p_drop=p_drop)
        sd = torch.load(f"{args.ckpt}/{args.model}_seed{seed}.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(sd)
        model.to(dev).eval()
        with torch.no_grad():
            for batch in dl:
                x = {b: batch[b].to(dev) for b in branches}
                logit, gates = model(x)
                part = {"seed": seed, "filename": list(batch["filename"]),
                        "label": batch["label"].numpy().astype(int), "race": list(batch["race"]),
                        "md": batch["md"].numpy(), "zero_frac": batch["zero_frac"].numpy(),
                        "logit": logit.cpu().numpy()}
                if gates is not None:
                    for j, b in enumerate(branches):
                        part[f"gate_{b}"] = gates[:, j].cpu().numpy()
                for b in branches:
                    xa = dict(x)
                    xa[b] = base[b].expand_as(x[b])
                    la, ga = model(xa)
                    part[f"logit_no_{b}"] = la.cpu().numpy()
                    if ga is not None:              # gate on the ablated branch after ablation
                        part[f"gate_{b}_when_no_{b}"] = ga[:, branches.index(b)].cpu().numpy()
                rows.append(pd.DataFrame(part))
    d = pd.concat(rows, ignore_index=True)

    for b in branches:
        d[f"effect_{b}"] = (d["logit"] - d[f"logit_no_{b}"]).abs()
    tot = sum(d[f"effect_{b}"] for b in branches) + 1e-8
    for b in branches:
        d[f"share_{b}"] = d[f"effect_{b}"] / tot
    d["prob"] = 1 / (1 + np.exp(-d["logit"]))

    has_gate = f"gate_{branches[0]}" in d
    b0 = branches[0]
    seeds = sorted(int(s) for s in d["seed"].unique())
    print(f"{args.model}  split={args.split}  seeds={seeds}  patients={d['filename'].nunique()}")
    print(f"replacement: training-set mean of each input\n")

    print("1. AUROC with each input replaced by its training mean (per-seed mean ± SD):")
    print(f"   full          {mean_sd([roc_auc_score(x['label'], x['logit']) for _, x in d.groupby('seed')])}")
    for b in branches:
        aucs = [roc_auc_score(x["label"], x[f"logit_no_{b}"]) for _, x in d.groupby("seed")]
        print(f"   without {b:6s}{mean_sd(aucs)}")
    print()

    print("2. How much each input moves the prediction, |logit(full) - logit(without it)|:")
    for b in branches:
        print(f"   effect_{b:6s} mean {d[f'effect_{b}'].mean():.3f}   share_{b} mean {d[f'share_{b}'].mean():.3f}")
    print()

    if has_gate:
        g, s = f"gate_{b0}", f"share_{b0}"
        print(f"3. Is the gate faithful? Spearman({g}, {s}) per seed (1 = same ranking of patients):")
        rho = [spearmanr(x[g], x[s])[0] for _, x in d.groupby("seed")]
        print(f"   all patients  {np.round(rho, 3)}  mean {mean_sd(rho)}")
        for lab in [0, 1]:
            r = [spearmanr(x[g], x[s])[0] for _, x in d[d["label"] == lab].groupby("seed")]
            print(f"   label {lab}       {np.round(r, 3)}  mean {mean_sd(r)}")
        gap = (d[g] - d[s]).abs()
        print(f"   mean {g} {d[g].mean():.3f}   mean {s} {d[s].mean():.3f}   mean |gate - share| {gap.mean():.3f}")
        for b in branches:
            c = f"gate_{b}_when_no_{b}"
            print(f"   mean gate_{b}: full {d[f'gate_{b}'].mean():.3f} -> with {b} removed {d[c].mean():.3f}"
                  "  (a sensible gate moves weight away from the removed input)")
        print()

    print(f"4. Reliance by group: mean share_{b0} (and gate_{b0}) by race x label:")
    cols = [f"share_{b0}"] + ([f"gate_{b0}"] if has_gate else [])
    print(d.pivot_table(index="race", columns="label", values=cols, aggfunc="mean").round(3).to_string(), "\n")
    q = pd.qcut(d["zero_frac"].rank(method="first"), 4, labels=["Q1 cleanest", "Q2", "Q3", "Q4 most missing"])
    print(f"   by scan quality x label:")
    print(d.assign(quality_q=q).pivot_table(index="quality_q", columns="label", values=cols, aggfunc="mean",
                                            observed=True).round(3).to_string(), "\n")

    os.makedirs("results", exist_ok=True)
    out = f"results/ablate_{args.model}_{args.split}.csv"
    d.to_csv(out, index=False)
    print("per-patient table:", out)


if __name__ == "__main__":
    main()
