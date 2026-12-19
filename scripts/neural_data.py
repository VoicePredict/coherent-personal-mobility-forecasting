"""Build matched outer partitions. Training programs read only train and prefix files."""

import argparse
import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import forecasting as M
import inputs
from run_motion import ROOT
from neural_grid import BOX, inside, grid_ids, PRIVATE, PANELS

CFG = M.read_config(ROOT / "config/publication.json")
COUNTS = dict(
    zip(
        PANELS,
        [
            (100, 15592, 5249),
            (83, 8691, 2779),
            (83, 8584, 2886),
            (103, 12531, 4233),
            (103, 12531, 4233),
        ],
    )
)


def cohort(panel):
    name, split = panel.split("_", 1)
    (spec,) = (s for s in CFG["experiment"]["splits"] if s["label"] == split)
    if name == "simdrive100":
        folder = ROOT / CFG["simdrive"]["directory"]
        people = inputs.simdrive_people(
            folder, json.loads((folder / "manifest.json").read_text())["parts"]
        )
    else:
        people = inputs.geolife_people(CFG)
    for uid, trips in people:
        tr, te = M.split_driver_trips(trips, split, spec["mode"], 0.75, spec["seed"])
        if name == "beijing":
            tr = [t for t in tr if inside(t, name)]
            te = [t for t in te if inside(t, name)]
        elif name == "simdrive100":
            assert all(inside(t, name) for t in trips)
        if len(tr) + len(te) < 20 or len(tr) < 2 or not te:
            continue
        assert len({t.trip_id for t in tr + te}) == len(tr) + len(te)
        if split == "chronological":
            last = max(t.start_time + pd.Timedelta(seconds=t.t_s[-1]) for t in tr)
            assert all(
                last <= t.start_time + pd.Timedelta(seconds=t.t_s[M.observed_index(t, 0.66)])
                for t in te
            )
        crs = M.train_centered_aeqd_crs(tr)[0]
        M.reproject_trips(tr + te, crs)
        yield uid, tr, te, crs


def prefix(t, train, city):
    i = M.observed_index(t, 0.66)
    ix = np.rint(np.linspace(0, i, min(128, i + 1))).astype(int)
    assert ix[0] == 0 and ix[-1] == i and np.all(np.diff(ix) > 0)
    local = np.column_stack([t.x[ix], t.y[ix]])
    row = dict(
        user_id=t.driver_id,
        trip_id=t.trip_id,
        prefix=i + 1,
        start_datetime=t.start_time.isoformat(),
        local_seq=local,
        seconds=t.t_s[ix],
    )
    if train:
        row["target"] = (
            np.vstack([M.resample_suffix_xy(t, i, 10)[1:], M.point_at_elapsed(t, i, 300)[:2]])
            - local[-1]
        )
    if city not in BOX:
        return row, None
    xy = np.column_stack([t.lon[ix], t.lat[ix]])
    item = dict(
        key=(t.driver_id, t.trip_id),
        prefix=i + 1,
        xy=xy,
        ids=grid_ids(xy, city),
        weekday=t.start_time.weekday(),
        hour=t.start_time.hour,
    )
    if train:
        item["dest"] = np.array([t.lon[-1], t.lat[-1]])
    return row, item


def prepare(panel):
    name = panel.split("_", 1)[0]
    dest = PRIVATE / panel
    dest.mkdir(parents=True, exist_ok=False)
    data = {"train": [], "valid": [], "test": []}
    rows = {"train": [], "test": []}
    for uid, tr, te, _ in cohort(panel):
        nv = int(np.ceil(len(tr) * 0.1))
        for part, trips in [("train", tr[:-nv]), ("valid", tr[-nv:]), ("test", te)]:
            for t in trips:
                train = part != "test"
                joint, grid = prefix(t, train, name)
                rows["train" if train else "test"].append(joint)
                if grid is not None:
                    data[part].append(grid)
    users = []
    for part, records in rows.items():
        frame = pd.DataFrame(records)
        assert not frame.duplicated(["user_id", "trip_id"]).any()
        assert ("target" in frame) == (part == "train")
        users.append(set(frame.user_id))
        frame.to_pickle(dest / f"{part}.pkl", protocol=4)
    assert users[0] == users[1]
    counts = len(users[0]), len(rows["train"]), len(rows["test"])
    assert counts == COUNTS[panel], counts
    if name in BOX:
        assert all("dest" not in r for r in data["test"])
        with (dest / "inputs.pkl").open("xb") as h:
            pickle.dump(data, h, protocol=4)
    print(panel, counts, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a normal interpreter without -O")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(prepare, [args.panel] if args.panel else PANELS))
