import torch
import torch.nn as nn

from src.models.branch_encoders import make_encoder


class SingleHead(nn.Module):
    def __init__(self, dims):
        super().__init__()
        assert len(dims) == 1
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(dims[0], 1))

    def forward(self, feats, keep=None):
        return self.fc(feats[0]).squeeze(1), None


class ConcatHead(nn.Module):
    def __init__(self, dims, d=128):
        super().__init__()
        self.proj = nn.ModuleList(nn.Sequential(nn.Linear(k, d), nn.LayerNorm(d), nn.ReLU()) for k in dims)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(d * len(dims), d), nn.ReLU(), nn.Dropout(0.3), nn.Linear(d, 1))

    def forward(self, feats, keep):
        h = [p(f) * keep[:, i:i + 1] for i, (p, f) in enumerate(zip(self.proj, feats))]
        return self.fc(torch.cat(h, 1)).squeeze(1), None
        

class GMUHead(nn.Module):
    def __init__(self, dims, d=128):
        super().__init__()
        self.norm = nn.ModuleList(nn.LayerNorm(k) for k in dims)
        self.proj = nn.ModuleList(nn.Sequential(nn.Linear(k, d), nn.Tanh()) for k in dims)
        self.gate = nn.Linear(sum(dims), len(dims))
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(d, 1))

    def forward(self, feats, keep):
        feats = [n(f) for n, f in zip(self.norm, feats)]
        h = torch.stack([p(f) for p, f in zip(self.proj, feats)], 1)
        x = torch.cat([f * keep[:, i:i + 1] for i, f in enumerate(feats)], 1)
        z = torch.softmax(self.gate(x).masked_fill(keep == 0, float("-inf")), 1)
        return self.fc((z.unsqueeze(-1) * h).sum(1)).squeeze(1), z


HEADS = {"single": SingleHead, "concat": ConcatHead, "gmu": GMUHead}

class FusionModel(nn.Module):
    def __init__(self, branches, fusion, p_drop=0.0):
        super().__init__()
        self.p_drop = p_drop
        self.branches = list(branches)
        self.encoders = nn.ModuleDict({b: make_encoder(b) for b in self.branches})
        dims = [self.encoders[b].out_dim for b in self.branches]
        self.fuse = HEADS[fusion](dims)

    def forward(self, branch, drop=None):
        feats = [self.encoders[b](branch[b]) for b in self.branches]
        keep = torch.ones(feats[0].shape[0], len(self.branches), device=feats[0].device)
        if drop is not None:
            keep[:, self.branches.index(drop)] = 0
        elif self.training and self.p_drop > 0:
            keep = (torch.rand_like(keep) > self.p_drop).float()
            dead = keep.sum(1) == 0
            keep[dead, torch.randint(len(self.branches), (int(dead.sum()),), device=keep.device)] = 1
        return self.fuse(feats, keep)

if __name__ == "__main__":
    m = FusionModel(["rnflt"], "single")
    logit, gates = m({"rnflt": torch.randn(4, 1, 200, 200)})
    print(logit.shape, gates)

    m = FusionModel(["tab"], "single")
    logit, gates = m({"tab": torch.randn(4, 12)})
    print(logit.shape, gates)
