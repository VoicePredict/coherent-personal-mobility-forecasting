"""Frozen personal forecasts. Diagnostics are computed after selection only."""

# Load the shared script path and thread settings before numerical imports.
from archive import CFG, DATA, EXP, SHA, check, parse, users

import hashlib
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import forecasting as M
import numpy as np
import pandas as pd
import roads
import run_motion as R
from pyproj import Geod

GEOD = Geod(ellps="WGS84")


def diagnostic(t, i, regs):
    x, y = t.endpoint_xy
    region, dist = M.nearest_cluster(x, y, regs)
    covered = dist <= region.radius_p90_m

    def success(pt):
        if covered:
            return (
                M.euclid(region.center_x, region.center_y, *pt) <= region.radius_p90_m
            )
        return M.euclid(x, y, *pt) <= 1000

    start = t.start_xy
    now = (t.x[i], t.y[i])
    future = M.true_lookahead_point(t, i, 5)[:2]
    d = GEOD.inv(np.full(t.n, t.lon[0]), np.full(t.n, t.lat[0]), t.lon, t.lat)[2]
    assert np.isfinite(d).all()
    return dict(
        return_m=d[-1],
        far_m=max(d),
        duration=t.duration_s,
        remaining=t.t_s[-1] - t.t_s[i],
        start_ead=int(success(start)),
        current_ead=int(success(now)),
        current_short1km=int(M.euclid(*now, *future) <= 1000),
        current_dest1km=int(M.euclid(*now, x, y) <= 1000),
        start_dest1km=int(M.euclid(*start, x, y) <= 1000),
        start_dest250=int(M.euclid(*start, x, y) <= 250),
        covered=int(covered),
        region_radius=region.radius_p90_m,
        max_gap=np.diff(t.t_s).max(),
        nonpositive=int((np.diff(t.t_s) <= 0).any()),
        city=int(62.48 <= t.lat[i] <= 62.76 and 29.42 <= t.lon[i] <= 30.1),
        suffix_m=M.path_length(t.x[i:], t.y[i:]),
        start_to_obs_m=d[i],
    )


def init():
    roads.configure()


def load_trips(source, uid):
    trips = []
    with zipfile.ZipFile(source) as z:
        for f in users(z)[uid]:
            a, _, _ = parse(z, f)
            if check(a) != "eligible":
                continue
            lat, lon, ms = a.T
            dt = pd.Timestamp(int(ms[0]), unit="ms", tz="UTC").tz_convert(
                "Europe/Helsinki"
            )
            # geolife_ground selects the real-world OSM branch, pointed exclusively at Joensuu.
            trips.append(
                M.Trip(
                    "geolife_ground",
                    uid,
                    str(uid),
                    int(f.split("/")[-1]),
                    lat,
                    lon,
                    lon,
                    lat,
                    (ms - ms[0]) / 1000,
                    dt,
                )
            )
    return trips


def person(source, uid, n):
    trips = load_trips(source, uid)
    assert n == len(trips)
    cases = R.worker((uid, trips, CFG, False, False), diagnostics=diagnostic)
    assert len(cases) == 4 * (n - int(n * EXP["train_fraction"]))
    assert not cases.isna().any().any()
    R.validate(cases, [R.FROZEN, R.TOP])
    return cases


def run(source, workers):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA
    t = pd.read_csv(DATA / "histories.csv")
    start = time.monotonic()
    records = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
        tasks = [
            pool.submit(person, source, int(r.uid), int(r.n)) for r in t.itertuples()
        ]
        for j, f in enumerate(as_completed(tasks)):
            frame = f.result()
            records[frame.driver_id.iat[0]] = frame
            n = len(frame) // 2
            print(
                f"{j + 1}/{len(t)} cases={n} elapsed={time.monotonic() - start:.1f}s",
                flush=True,
            )
    allcases = pd.concat([records[u] for u in t.uid], ignore_index=True)
    R.validate(allcases, [R.FROZEN, R.TOP])
    assert len(allcases) == 4 * (t.n - t.train).sum()
    assert allcases.mask_checked.sum() == 4 * len(t)
    allcases.to_csv(DATA / "cases.csv.gz", index=False)
    print("All checks passed:", len(allcases) // 2, "split cases", flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
