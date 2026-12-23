import numpy as np
import pandas as pd

SRC = "data/external/cnn3d"
meta = pd.read_csv("data/processed/meta.csv")
meta["zero_frac"] = pd.read_csv("data/processed/quality.csv")["zero_frac"]

for split in ["val", "test"]:
    m = meta[meta["split"] == split].sort_values("filename").reset_index(drop=True)
    for s in range(5):
        p = np.load(f"{SRC}/{split}/r3d_18_seed{s}_probs.npy")
        assert len(p) == len(m), (split, s, len(p), len(m))
        m.assign(prob=p)[["filename", "prob", "label", "race", "md", "zero_frac"]].to_csv(
            f"results/preds/cnn3d_seed{s}_{split}.csv", index=False)
        print("wrote", f"results/preds/cnn3d_seed{s}_{split}.csv")
