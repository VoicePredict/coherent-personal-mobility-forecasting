"""Shared supervised control. Read prepared prefixes and training targets only."""

import random
import sys
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from neural_grid import PRIVATE, PANELS, SEEDS

DEVICE = torch.device("cuda:0")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class JointTransformer(nn.Module):
    """Task-specific supervised reference, not a reproduction of a named paper."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(11, 96)
        self.pos = nn.Parameter(torch.randn(1, 64, 96) * 0.02)
        self.users = nn.Embedding(256, 96)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(96, 4, 256, 0.1, "gelu", batch_first=True), 2
        )
        self.head = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Linear(128, 19))

    def forward(self, x, u):
        h = self.encoder(self.proj(x) + self.pos + self.users(u)[:, None, :] * 0.1)
        z = self.head(torch.cat([h[:, -1], h.mean(1)], dim=1))
        # Destination is the last vertex; the timed point lies on the polyline.
        route = z[:, :18].view(-1, 9, 2)
        path = F.pad(route, (0, 0, 1, 0))
        v = z[:, 18].sigmoid() * 9
        weight = (1 - (torch.arange(10, device=z.device) - v[:, None]).abs()).relu()
        timed = (weight[:, :, None] * path).sum(1, keepdim=True)
        return torch.cat([route, timed], 1)


def tensor(frame):
    stack = []
    for r in frame.itertuples():
        ix = np.rint(np.linspace(0, len(r.local_seq) - 1, 64)).astype(int)
        xy, sec = r.local_seq[ix], r.seconds[ix]
        dt = np.diff(sec, prepend=sec[0])
        delta = np.diff(xy, axis=0, prepend=xy[:1])
        speed = delta / np.maximum(dt[:, None], 1)
        clock = pd.Timestamp(r.start_datetime)
        phase = 2 * np.pi * (clock.hour + clock.minute / 60.0) / 24
        z = np.column_stack(
            [
                np.arcsinh(xy / 1000),
                np.arcsinh((xy - xy[-1]) / 1000),
                np.arcsinh(speed / 10),
                np.log1p(sec) / 10,
                np.log1p(dt) / 5,
                np.tile([np.cos(phase), np.sin(phase), clock.weekday() / 6], (64, 1)),
            ]
        )
        stack.append(z)
    return (
        torch.as_tensor(np.array(stack), dtype=torch.float32, device=DEVICE),
        torch.as_tensor(frame.user_id.to_numpy(), dtype=torch.long, device=DEVICE),
    )


def joint(train, test, dest, split, seeds, pilot):
    x, u = tensor(train)
    xq, uq = tensor(test)
    y = torch.tensor(np.stack(train.target) / 1000, dtype=torch.float32, device=DEVICE)
    for seed in seeds:
        set_seed(seed)
        net = JointTransformer().to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=0.01)
        for ep in range(1 if pilot else 40):
            net.train()
            losses = []
            for idx in torch.randperm(len(x), device=DEVICE).split(128):
                opt.zero_grad(set_to_none=True)
                err = F.smooth_l1_loss(net(x[idx], u[idx]), y[idx], beta=0.2, reduction="none")
                loss = (err[:, :8].mean() + err[:, 8].mean() + err[:, 9].mean()) / 3
                if not torch.isfinite(loss):
                    raise ValueError("Non-finite training loss")
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                losses.append(loss.item())
            print(split, seed, ep + 1, "joint", np.mean(losses), flush=True)
        net.eval()
        with torch.no_grad():
            pred = (
                torch.cat([net(a, b) for a, b in zip(xq.split(128), uq.split(128))]).cpu().numpy()
                * 1000
            )
        assert pred.shape == (len(test), 10, 2) and np.isfinite(pred).all()
        np.save(dest / f"{seed}.npy", pred)


if __name__ == "__main__":
    panel, mode = sys.argv[1:]
    if not __debug__ or panel not in PANELS or mode not in ("pilot", "full"):
        raise ValueError("Expected a panel and pilot or full; run without -O")
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("The training protocol requires CUDA")
    pilot = mode == "pilot"
    folder = PRIVATE / panel
    tr, te = (pd.read_pickle(folder / f"{p}.pkl") for p in ("train", "test"))
    assert set(te.columns) == {
        "user_id",
        "trip_id",
        "prefix",
        "start_datetime",
        "local_seq",
        "seconds",
    }
    assert set(tr.columns) == set(te.columns) | {"target"}
    assert set(tr.user_id) == set(te.user_id) and tr.user_id.between(0, 255).all()
    if pilot:
        people = tr.user_id.unique()[:2]
        tr = tr[tr.user_id.isin(people)].groupby("user_id").head(40).reset_index(drop=True)
        te = te[te.user_id.isin(people)].groupby("user_id").head(10).reset_index(drop=True)
    dest = folder / ("pilot_joint" if pilot else "predictions")
    dest.mkdir(exist_ok=False)
    joint(tr, te, dest, panel, SEEDS[:1] if pilot else SEEDS, pilot)
    np.save(dest / "keys.npy", te[["user_id", "trip_id"]].values)
