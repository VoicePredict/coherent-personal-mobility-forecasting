"""Run the publication's unmodified Joint Transformer on two Mopsi panels."""

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from train_joint import SEEDS, joint

ROOT = REPO / "outputs" / "mopsi" / "joint"


def frame(z, part):
    f = {k[len(part) + 1 :]: z[k] for k in z.files if k.startswith(part + "_")}
    assert set(f) == {"u", "n", "clock", "local_seq", "seconds"} | (
        {"target"} if part == "train" else set()
    )
    assert all(np.isfinite(v).all() for v in f.values())
    # Surrogate Monday plus weekday, hour and minute: the only calendar features.
    clock = [
        (
            pd.Timestamp("2024-01-01")
            + pd.Timedelta(days=int(w), hours=int(h), minutes=int(m))
        ).isoformat()
        for w, h, m in f["clock"]
    ]
    for s, k in zip(clock, f["clock"]):
        t = pd.Timestamp(s)
        assert tuple(k) == (t.weekday(), t.hour, t.minute)
    df = pd.DataFrame(dict(user_id=f["u"], start_datetime=clock))
    for k in ["local_seq", "seconds"]:
        df[k] = [v[:n].copy() for v, n in zip(f[k], f["n"])]
    if part == "train":
        df["target"] = list(f["target"])
    return df


if __name__ == "__main__":
    if not __debug__ or not torch.cuda.is_available():
        raise RuntimeError("Training requires CUDA and a normal interpreter without -O")
    torch.set_num_threads(1)
    print(
        sys.version, torch.__version__, torch.cuda.get_device_name(), SEEDS, flush=True
    )
    hashes = []
    manifest = (ROOT / "inputs.sha256").read_text().splitlines()
    assert len(manifest) == 2 and {r.split()[1] for r in manifest} == {
        "chronological.npz",
        "random_seed13.npz",
    }
    for row in manifest:
        sha, name = row.split()
        assert name in ("chronological.npz", "random_seed13.npz")
        path = ROOT / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
        with np.load(path, allow_pickle=False) as z:
            tr, te = frame(z, "train"), frame(z, "test")
        assert (
            len(tr) == 4282 and len(te) == 1440 and set(tr.user_id) == set(te.user_id)
        )
        assert te.user_id.nunique() == 32 and tr.user_id.between(0, 255).all()
        dest = ROOT / (path.stem + "_pred")
        dest.mkdir(exist_ok=False)
        joint(tr, te, dest, path.stem, SEEDS, False)
        for s in SEEDS:
            p = dest / f"{s}.npy"
            a = np.load(p, allow_pickle=False)
            assert a.shape == (1440, 10, 2) and np.isfinite(a).all()
            hashes.append(
                hashlib.sha256(p.read_bytes()).hexdigest()
                + "  "
                + str(p.relative_to(ROOT))
            )
    assert len(set(hashes)) == 10
    (ROOT / "outputs.sha256").write_text("\n".join(hashes) + "\n")
    print("10/10 forecasts written and verified")
