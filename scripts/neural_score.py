"""Evaluate five-seed forecasts. All joins include the person and the split."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

import forecasting as M
import motion_rank as P
import corridor
import run_motion as run
from neural_grid import PRIVATE, PANELS, SEEDS
from neural_data import CFG, cohort, COUNTS
from report import Q

JT = "Joint_Transformer"
TG = "TransGTE"
RADII = [1000, 25, 50, 100, 200, 250, 350, 500, 750]
DEST = ["ead"] + [f"dest{r}m" for r in RADII]
MET = DEST + ["short1km", "route"]


def medoid(x):
    """Select one of the five forecasts, not an average of coordinates."""
    if x.ndim != 4 or x.shape[0] != 5 or x.shape[2:] != (10, 2) or not np.isfinite(x).all():
        raise ValueError("Invalid Joint Transformer predictions")
    dist = np.abs(x[:, None] - x[None, :]).sum(axis=(1, 3, 4))
    return x[np.argmin(dist, axis=0), np.arange(x.shape[1])]


def predictions(panel, frame):
    folder = PRIVATE / panel
    root = folder / "predictions"
    keys = frame[["user_id", "trip_id"]].values
    assert np.array_equal(np.load(root / "keys.npy", allow_pickle=False), keys)
    joint = medoid(np.stack([np.load(root / f"{s}.npy", allow_pickle=False) for s in SEEDS]))
    assert len(joint) == len(frame)
    if panel.startswith("geolife_"):
        return joint, None
    arrays = []
    for seed in SEEDS:
        with np.load(folder / "seeds" / str(seed) / "predictions.npz", allow_pickle=False) as f:
            assert np.array_equal(f["keys"], keys)
            arrays.append(f["author"].astype(float))
    tg = np.stack(arrays, axis=1)
    assert tg.shape == (len(keys), 5, 2) and np.isfinite(tg).all()
    return joint, tg


def outcome(t, i, regs, dest):
    reg, d = M.nearest_cluster(*t.endpoint_xy, regs)
    err = M.euclid(*dest, *t.endpoint_xy)
    assert np.isfinite(err)
    hit = (
        M.euclid(*dest, reg.center_x, reg.center_y) <= reg.radius_p90_m
        if d <= reg.radius_p90_m
        else err <= 1000
    )
    return [float(hit), *[float(err <= r) for r in RADII]]


def joint_result(t, i, regs, pred):
    path = np.vstack([[t.x[i], t.y[i]], pred[:9] + [t.x[i], t.y[i]]])
    timed = pred[9] + [t.x[i], t.y[i]]
    short = M.euclid(*timed, *M.point_at_elapsed(t, i, 300)[:2]) <= 1000
    delta = M.resample_polyline_xy(path, 10) - M.resample_suffix_xy(t, i, 10)
    route = np.mean(np.linalg.norm(delta, axis=1) <= 350)
    return [*outcome(t, i, regs, path[-1]), float(short), route]


def evaluate_person(args):
    panel, uid, tr, te, crs, frame, joint, tg = args
    name, split = panel.split("_", 1)
    if name == "geolife":
        regs, _ = M.train_destination_clusters(tr, CFG)
    else:
        personal_crs, regs, labels, grid, proj, lib, suffix = run.structures(
            tr + te, tr, uid, split, CFG
        )
        transform = Transformer.from_crs(4326, crs, always_xy=True)
    records = []
    eps = cKDTree([t.endpoint_xy for t in tr])
    assert len(frame) == len(te)
    for r, t in zip(frame.itertuples(), te):
        i = M.observed_index(t, 0.66)
        assert r.trip_id == t.trip_id and r.prefix == i + 1
        np.testing.assert_allclose(r.local_seq[-1], [t.x[i], t.y[i]], rtol=0, atol=1e-8)
        row = dict(
            driver_id=uid,
            trip_id=t.trip_id,
            split_label=split,
            tx=t.x[-1],
            ty=t.y[-1],
            novel=eps.query(t.endpoint_xy)[0] > 200,
            interior=t.t_s[i] + 300 < t.t_s[-1],
        )
        row.update(zip([JT + "_" + c for c in MET], joint_result(t, i, regs, joint[r.Index])))
        if tg is not None:
            xy = np.column_stack(transform.transform(*tg[r.Index].T))
            scores = np.mean([outcome(t, i, regs, d) for d in xy], axis=0)
            row.update(zip([TG + "_" + c for c in DEST], scores))
            chosen, _ = P.decisions(
                P.masked(t, i), i, tr, regs, labels, grid, CFG, suffix, lib, proj, False
            )
            item = chosen[P.FROZEN]
            issued = item is not None and item[1].confidence >= Q
            row["issued"] = int(issued)
            values = np.zeros(len(MET))
            if issued:
                item, geometry = corridor.refine(item, P.masked(t, i), i, personal_crs, proj)
                row["geometry"] = geometry.get("kind", "none")
                y = item[0]
                z = run.evaluate(item, t, i, tr, len(te), regs, split, CFG)
                values = [*outcome(t, i, regs, (y.dest_x, y.dest_y)), z[7], z[8]]
                assert values[0] == z[1]
            row.update(zip([P.FROZEN + "_" + c for c in MET], values))
        records.append(row)
    src = [(uid, t.lon[-1], t.lat[-1]) for t in tr]
    return records, src, crs


def shared_endpoints(x, source, planes):
    # Personal novelty is determined first. Other histories are used for analysis only.
    x["shared"] = False
    for uid, q in x[x.novel].groupby("driver_id"):
        other = source[source.uid != uid]
        tf = Transformer.from_crs(4326, planes[uid], always_xy=True)
        pos = np.column_stack(tf.transform(other.lon.values, other.lat.values))
        x.loc[q.index, "shared"] = cKDTree(pos).query(q[["tx", "ty"]].values)[0] <= 200
    return x.drop(columns=["tx", "ty"])


def score(panel, workers):
    folder = PRIVATE / panel
    frame = pd.read_pickle(folder / "test.pkl")
    assert len(frame) == COUNTS[panel][2] and not frame.duplicated(["user_id", "trip_id"]).any()
    joint, tg = predictions(panel, frame)
    indexed = {uid: g for uid, g in frame.groupby("user_id")}
    tasks = (
        (panel, uid, tr, te, crs, indexed[uid], joint, tg) for uid, tr, te, crs in cohort(panel)
    )
    rows, src, planes = [], [], {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for records, source, crs in pool.map(evaluate_person, tasks):
            planes[source[0][0]] = crs
            rows.extend(records)
            src.extend(source)
    assert (len(planes), len(src), len(rows)) == COUNTS[panel]
    x = shared_endpoints(
        pd.DataFrame(rows), pd.DataFrame(src, columns=["uid", "lon", "lat"]), planes
    )
    assert np.array_equal(x[["driver_id", "trip_id"]].values, frame[["user_id", "trip_id"]].values)
    x.to_csv(folder / "scores.csv.gz", index=False)
    print(panel, "scored", len(x), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a normal interpreter without -O")
    for p in [args.panel] if args.panel else PANELS:
        score(p, args.workers)
