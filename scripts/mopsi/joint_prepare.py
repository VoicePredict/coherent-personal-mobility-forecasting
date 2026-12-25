"""Pack training histories and observed test prefixes only; keep trip keys local."""

# Load the shared script path and thread settings before numerical imports.
from archive import DATA, EXP, SHA

import hashlib
import sys
from pathlib import Path

import forecasting as M
import numpy as np
import pandas as pd
import run_motion as R
from neural_data import prefix
from run import load_trips

JT = DATA / "joint"
SPLITS = ["chronological", "random_seed13"]


def cohort(source, label):
    s = next(s for s in EXP["splits"] if s["label"] == label)
    for uid in sorted(pd.read_csv(DATA / "histories.csv").uid):
        trips = load_trips(source, int(uid))
        tr, te = M.split_driver_trips(
            trips, label, s["mode"], EXP["train_fraction"], s["seed"]
        )
        assert len({t.trip_id for t in tr + te}) == len(trips)
        if label == "chronological":
            last = max(t.start_time + pd.Timedelta(seconds=t.t_s[-1]) for t in tr)
            assert all(
                last
                <= t.start_time + pd.Timedelta(seconds=t.t_s[M.observed_index(t, 0.66)])
                for t in te
            )
        M.reproject_trips(tr + te, M.train_centered_aeqd_crs(tr)[0])
        yield int(uid), tr, te


def pack(rows, part):
    # The model consumes hour, minute and weekday only, so omit actual dates.
    z = {}
    lengths = np.array([len(row["seconds"]) for row in rows])
    assert lengths.min() >= 2 and lengths.max() <= 128
    z["n"] = lengths
    z["u"] = np.array([row["user_id"] for row in rows], dtype=np.int64)
    dt = [pd.Timestamp(row["start_datetime"]) for row in rows]
    z["clock"] = np.array([[v.weekday(), v.hour, v.minute] for v in dt], dtype=np.int32)
    for k in ("local_seq", "seconds"):
        z[k] = np.zeros((len(rows), 128) + rows[0][k].shape[1:], dtype="float64")
        for i, row in enumerate(rows):
            z[k][i, : lengths[i]] = row[k]
    if part == "train":
        z["target"] = np.stack([r["target"] for r in rows])
    else:
        assert all("target" not in row for row in rows)
    assert all(np.isfinite(v).all() for v in z.values())
    return {part + "_" + k: v for k, v in z.items()}


def main(source):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA
    JT.mkdir(parents=True, exist_ok=False)
    ref = pd.read_csv(DATA / "cases.csv.gz", float_precision="round_trip")
    ref = ref[ref.arm == R.FROZEN]
    manifests = []
    for label in SPLITS:
        train, test = [], []
        for uid, tr, te in cohort(source, label):
            for t in tr:
                train.append(prefix(t, True, "mopsi")[0])
            for t in te:
                i = M.observed_index(t, 0.66)
                r = prefix(t, False, "mopsi")[0]
                audit = prefix(R.P.masked(t, i), False, "mopsi")[0]
                for k, v in r.items():
                    np.testing.assert_equal(v, audit[k])
                test.append(r)
        keys = pd.DataFrame(
            [(r["user_id"], r["trip_id"], r["prefix"]) for r in test],
            columns=["driver_id", "trip_id", "prefix"],
        )
        ind = ["driver_id", "trip_id"]
        assert (
            len(train) == 4282 and len(test) == 1440 and keys.driver_id.nunique() == 32
        )
        assert keys[ind].equals(
            ref[ref.split_label == label][ind].sort_values(ind).reset_index(drop=True)
        ) or (
            sorted(map(tuple, keys[ind].values))
            == sorted(map(tuple, ref[ref.split_label == label][ind].values))
        )
        keys.to_csv(JT / (label + "_keys.csv"), index=False)
        path = JT / (label + ".npz")
        np.savez_compressed(path, **pack(train, "train"), **pack(test, "test"))
        manifests.append(
            hashlib.sha256(path.read_bytes()).hexdigest() + "  " + path.name
        )
        print(label, len(train), len(test), path.stat().st_size, flush=True)
    (JT / "inputs.sha256").write_text("\n".join(manifests) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
