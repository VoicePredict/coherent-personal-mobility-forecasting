"""Input adapters for the two personal trajectory collections."""

from pathlib import Path
import hashlib

import numpy as np
import pandas as pd

import forecasting as M


def simdrive_people(root, manifest):
    seen = set()
    for part in manifest:
        path = Path(root) / part["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != part["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")
        frame = pd.read_csv(path, float_precision="round_trip")
        if list(frame) != ["driver_id", "trip_id", "utc_s", "longitude", "latitude"]:
            raise ValueError("Unexpected columns")
        if len(frame) != part["rows"] or frame.trip_id.nunique() != part["trips"]:
            raise ValueError("Incomplete trajectory partition")
        for uid, rows in frame.groupby("driver_id"):
            if uid in seen:
                raise ValueError("A driver occurs in multiple parts")
            seen.add(uid)
            trips = []
            for tid, points in rows.groupby("trip_id", sort=False):
                time = points.utc_s.to_numpy()
                if len(time) < 301 or not np.all(np.diff(time) == 1):
                    raise ValueError("Expected complete one-second observations")
                start = (
                    pd.Timestamp(int(time[0]), unit="s", tz="UTC")
                    .tz_convert("Europe/Berlin")
                    .tz_localize(None)
                )
                lon = points.longitude.to_numpy(copy=True)
                lat = points.latitude.to_numpy(copy=True)
                trips.append(
                    M.Trip(
                        "simdrive100",
                        int(uid),
                        str(uid),
                        int(tid),
                        lat,
                        lon,
                        lon,
                        lat,
                        (time - time[0]).astype(float),
                        start,
                    )
                )
            yield int(uid), trips
    if seen != set(range(1, 101)):
        raise ValueError("Incomplete SimDrive-100 cohort")


def geolife_people(config):
    """Stream the verified, user-ordered export without loading the entire corpus."""
    from dataclasses import replace
    import tempfile

    source = M.resolve_project_path(config["datasets"][0]["path"])
    if not source.exists():
        raise FileNotFoundError("Run scripts/setup_geolife.py first (see data/README.md)")
    spec = M.dataset_specs(config)[0]
    cols = ["ID", "trip_id", "latitude", "longitude", "datetime"]
    pending, previous = [], None
    with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
        part = replace(spec, path=Path(tmp) / "person.csv")

        def parse():
            # Preserve the second CSV read used for the published coordinate precision.
            pd.concat(pending, ignore_index=True).to_csv(part.path, index=False)
            trips = M.load_trips(part, config)
            if len(trips) < config["experiment"]["min_trips_per_driver"]:
                raise ValueError("Incomplete GeoLife history")
            return int(previous), trips

        with pd.read_csv(source, usecols=cols, chunksize=200000) as reader:
            for chunk in reader:
                for uid, rows in chunk.groupby("ID", sort=False):
                    if previous is not None and uid != previous:
                        if uid < previous:
                            raise ValueError("Expected user-ordered GeoLife export")
                        yield parse()
                        pending.clear()
                    previous = uid
                    pending.append(rows)
        if pending:
            yield parse()
