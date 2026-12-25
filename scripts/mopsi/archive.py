"""Input-only Mopsi audit. Preserve one complete file per trajectory, no activity inference."""

import hashlib
import json
import os
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

if not __debug__:
    raise RuntimeError("Run without -O: consistency checks are required.")
for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
DATA = REPO / "outputs" / "mopsi"
OUT = REPO / "outputs" / "tables" / "mopsi"
CFG = json.loads((REPO / "config/publication.json").read_text())
EXP = CFG["experiment"]
SHA = "cd31c5651a5cb98c2c30775a9660d1d8148da68b3048316c11acfc19097e0492"


def users(z):
    d = defaultdict(list)
    for f in z.namelist():
        if f.endswith("/"):
            continue
        m = re.fullmatch(r"routes/(\d+)/(\d+)", f)
        assert m is not None, f
        d[int(m[1])].append(f)
    return d


def parse(z, f):
    data = z.read(f)
    raw = np.fromstring(data, sep=" ").reshape(-1, 4)
    assert len(raw) == len(data.splitlines())
    valid = (
        np.isfinite(raw[:, :3]).all(axis=1)
        & (np.abs(raw[:, 0]) <= 90)
        & (np.abs(raw[:, 1]) <= 180)
    )
    a = raw[valid, :3]
    steps = np.diff(a[:, 2])
    if (steps < 0).any():
        a = a[np.argsort(a[:, 2], kind="stable")]
    return a, len(raw), (steps <= 0).any()


def check(a):
    if len(a) < EXP["min_points_per_trip"]:
        return "short_n"
    if a[-1, 2] - a[0, 2] < EXP["min_duration_min"] * 60000:
        return "short_time"
    return "eligible"


def main(source):
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA
    totals = Counter()
    records = []
    with zipfile.ZipFile(source) as z:
        uid_files = users(z)
        for u, files in uid_files.items():
            npts = 0
            dates = []
            seen = set()
            for f in files:
                a, n, bad = parse(z, f)
                totals.update(
                    {
                        "files": 1,
                        "points": n,
                        "invalid": n - len(a),
                        "nonpositive": int(bad),
                        check(a): 1,
                    }
                )
                if check(a) != "eligible":
                    continue
                npts += len(a)
                dates.append(a[0, 2])
                key = hashlib.sha256(a.tobytes()).digest()
                totals["duplicate_eligible"] += int(key in seen)
                seen.add(key)
            if len(dates) >= EXP["min_trips_per_driver"]:
                records.append(
                    dict(
                        uid=u,
                        n=len(dates),
                        points=npts,
                        days=(max(dates) - min(dates)) / 86400000,
                        train=int(len(dates) * EXP["train_fraction"]),
                    )
                )
    t = pd.DataFrame(records).sort_values("n", ascending=False)
    t.to_csv(DATA / "histories.csv", index=False)
    totals.update(
        dict(
            archive_users=len(uid_files),
            retained_users=len(t),
            retained=int(t.n.sum()),
            retained_points=int(t.points.sum()),
            train_per_split=int(t.train.sum()),
            test_per_split=int((t.n - t.train).sum()),
            median_trips=t.n.median(),
            top3_share=float(t.n.head(3).sum() / t.n.sum()),
            median_days=t.days.median(),
        )
    )
    assert (len(t), int(t.n.sum()), int(t.train.sum())) == (32, 5722, 4282)
    print(totals)
    (DATA / "cohort.json").write_text(json.dumps(dict(totals), indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
