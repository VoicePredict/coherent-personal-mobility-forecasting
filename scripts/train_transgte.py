"""Launch the pinned upstream training functions. No project model or test labels here."""

import functools
import json
import os
import pickle
import random
import subprocess
import sys
import time
from types import SimpleNamespace
import numpy as np
import torch

from neural_grid import AUTHOR, BOX, REV, PRIVATE, PANELS, SEEDS, geometry, grid_ids

sys.path.insert(0, str(AUTHOR))
import train as u

assert __debug__ and u.__file__ == str(AUTHOR / "train.py")
assert (
    subprocess.check_output(["git", "-C", str(AUTHOR), "rev-parse", "HEAD"], text=True).strip()
    == REV
)
subprocess.run(["git", "-C", str(AUTHOR), "diff", "--exit-code", "HEAD", "--"], check=True)
torch.set_num_threads(1)
u.tqdm = functools.partial(u.tqdm, disable=True)


def collate(batch):
    # Upstream adds 1 ONLY to padded examples. Give the other rows 1-based
    # indices at the input boundary so all real tokens use the same codebook.
    n = max(len(x[0]) for x, _ in batch)
    inputs = [((ids + int(len(ids) == n), xy, w, h), dest) for (ids, xy, w, h), dest in batch]
    return u.collate_fn(inputs)


def dataset(rows, name):
    payload = dict(gtrj=[], trj=[], w=[], h=[], dest=[], dest_g=[])
    for r in rows:
        a = r["xy"]
        assert np.array_equal(grid_ids(a, name), r["ids"]) and 2 <= len(a) <= 128
        payload["gtrj"].append(r["ids"])
        payload["trj"].append(a)
        payload["w"].append(r["weekday"])
        payload["h"].append(r["hour"])
        # Test targets are never exported; the placeholder is not used.
        payload["dest"].append(r.get("dest", a[-1]))
        payload["dest_g"].append(-1)
    return u.Trip_parDataset(payload)


def check_batch(ds):
    # Exercise both branches even for fixed-length SimDrive-100 inputs.
    (a, xy, w, h), dest = ds[0]
    (x, y) = collate([ds[0], ((a[:1], xy[:1], w, h), dest)])
    for i, ids in enumerate([a, a[:1]]):
        codes = x[0][i].cpu().numpy()
        assert np.array_equal(codes[codes > 0], ids + 1)
        assert np.array_equal(x[3][i, :, 0].cpu().numpy(), np.bincount(ids, minlength=u.args.g**2))
        assert codes[-1] == ids[-1] + 1
    assert torch.isfinite(y).all()


def run(panel, seed, pilot):
    name = panel.split("_")[0]
    g = BOX[name][-1]
    root = PRIVATE / panel
    dest = root / ("pilot" if pilot else "seeds") / str(seed)
    dest.mkdir(exist_ok=False, parents=True)
    os.chdir(dest)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    assert torch.cuda.is_available()
    u.device = "cuda:0"
    u.args = SimpleNamespace(data=name, g=g, K=2, pr=0.66, device=u.device, batch_size=64)
    with (root / "inputs.pkl").open("rb") as h:
        records = pickle.load(h)
    assert all("dest" not in r for r in records["test"])
    if pilot:
        records = {k: v[: (128 if k == "train" else 64)] for k, v in records.items()}
    parts = {k: dataset(v, name) for k, v in records.items()}
    check_batch(parts["train"])

    def batches(k):
        return u.DataLoader(
            parts[k], batch_size=u.args.batch_size, shuffle=k == "train", collate_fn=collate
        )

    u.trainloader = batches("train")
    u.valloader = batches("valid")
    u.grid_coord = torch.tensor(geometry(name)[0], device=u.device, dtype=torch.float32)
    raw = np.load(PRIVATE / f"graph{g}.npy")
    graph = u.process_graph(torch.tensor(raw, device=u.device, dtype=torch.float32))
    assert torch.allclose(graph.sum(1), torch.ones(g * g, device=u.device))
    u.model = u.TransGTE(
        model_dim=256,
        enc_nhead=8,
        dec_nhead=8,
        enc_layers=1,
        dec_layers=1,
        gcn_hid_dim=4,
        matrix_adjacent=graph,
        g=g,
        n_head=1,
        K=2,
        GCNtype="GCN",
        device=u.device,
    ).to(u.device)
    u.criterion = u.Criterion()
    opt = torch.optim.Adam(u.model.parameters(), lr=1e-4, eps=1e-9, betas=(0.9, 0.98))
    u.is_saveModel = True
    u.EPOCHES = 1 if pilot else 250
    u.PATIENCE = 10
    u.patience = 0
    u.min_val_mse = 99999.0
    u.best_model_path = ""
    u.record_file = None
    u.model_name = f"TransGTE_{panel}_{seed}"
    u.date = time.strftime("%Y%m%d-%H%M%S")

    started = time.monotonic()
    best = None
    for epoch in range(u.EPOCHES):
        # The unmodified fit loop calls upstream val, model_save and record_tofile.
        u.fit_one_epoch(epoch, opt)
        if not u.patience:
            best = epoch + 1
        assert best and np.isfinite(u.min_val_mse)
        assert all(torch.isfinite(p).all() for p in u.model.parameters())
        print(
            panel,
            seed,
            "epoch",
            epoch + 1,
            "best",
            best,
            "elapsed_s",
            round(time.monotonic() - started, 1),
            flush=True,
        )
        if u.patience >= u.PATIENCE:
            break
    u.record_file.close()
    state = torch.load(u.best_model_path, map_location=u.device, weights_only=True)
    u.model.load_state_dict(state)
    del state
    # eval.py leaves dropout active. Keep that path; report deterministic
    # inference on the identical checkpoint separately, never select by test.
    payload = dict(keys=np.array([r["key"] for r in records["test"]]))
    with torch.no_grad():
        for key in ["author", "eval"]:
            if key == "eval":
                u.model.eval()
            coords = []
            for x, _ in batches("test"):
                prob = u.model(x)
                assert torch.isfinite(prob).all() and (prob >= 0).all()
                assert torch.allclose(
                    prob.sum(1), torch.ones(len(prob), device=u.device), atol=2e-6
                )
                coords.append((prob @ u.grid_coord).cpu().numpy())
            xy = np.concatenate(coords)
            w, s, e, n, _ = BOX[name]
            assert np.isfinite(xy).all() and xy.shape == (len(parts["test"]), 2)
            assert (xy >= [w, s]).all() and (xy <= [e, n]).all()
            payload[key] = xy
    np.savez("predictions.npz", **payload)
    info = dict(
        panel=panel,
        seed=seed,
        pilot=pilot,
        commit=REV,
        best=best,
        mse=u.min_val_mse,
        epochs=epoch + 1,
        torch=torch.__version__,
        cases=len(parts["test"]),
        gpu=torch.cuda.get_device_name(),
        peak_mib=round(torch.cuda.max_memory_reserved() / 2**20),
    )
    print("verified", info, flush=True)
    (dest / "done.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    panel, seed, mode = sys.argv[1:]
    assert panel in PANELS[:3] and int(seed) in SEEDS and mode in ["pilot", "full"]
    run(panel, int(seed), mode == "pilot")
