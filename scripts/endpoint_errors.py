"""Replay paired endpoints, then pool errors by case (Tables S2 and S3A)."""

import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

import run_motion as run
from neural_data import CFG, cohort
from neural_grid import PRIVATE, SEEDS
from neural_score import medoid, outcome, JT, DEST
from report import emit
from forecasting import observed_index, euclid, nearest_cluster, ROOT

KEY = ["driver_id", "trip_id", "split_label"]
DATA = ROOT / "outputs"
TABLES = DATA / "tables" / "supplement"
HITS = ["ead", "dest250", "dest500", "dest1km"]
COLUMNS = [DEST.index(c) for c in ("ead", "dest250m", "dest500m", "dest1000m")]


def inputs(dataset, label, archive):
    if dataset == "mopsi":
        sys.path.insert(0, str(Path(__file__).parent / "mopsi"))
        from joint_prepare import cohort as history
        from archive import SHA

        if archive is None or hashlib.sha256(archive.read_bytes()).hexdigest() != SHA:
            raise ValueError("Supply the verified Mopsi input with --archive")
        folder = DATA / "mopsi" / "joint"
        root = folder / (label + "_pred")
        frame = pd.read_csv(folder / (label + "_keys.csv"))
        people = history(archive, label)
        scored = pd.read_csv(folder / "scores.csv.gz")
        scored = scored[scored.split_label.eq(label)]
    else:
        panel = f"{dataset}_{label}"
        folder = PRIVATE / panel
        root = folder / "predictions"
        frame = pd.read_pickle(folder / "test.pkl").rename(
            columns={"user_id": "driver_id"}
        )
        np.testing.assert_array_equal(
            frame[KEY[:2]].values, np.load(root / "keys.npy", allow_pickle=False)
        )
        people = ((u, tr, te) for u, tr, te, _ in cohort(panel))
        scored = pd.read_csv(folder / "scores.csv.gz").rename(
            columns=dict(
                zip(
                    [
                        JT + "_" + c
                        for c in ("ead", "dest250m", "dest500m", "dest1000m")
                    ],
                    HITS,
                )
            )
        )
    pred = medoid(
        np.stack([np.load(root / f"{s}.npy", allow_pickle=False) for s in SEEDS])
    )
    assert len(pred) == len(frame) == len(scored)
    frame["split_label"] = label
    assert frame[KEY].reset_index(drop=True).equals(scored[KEY].reset_index(drop=True))
    assert not frame.duplicated(KEY).any()
    return people, frame, pred, scored.reset_index(drop=True)


def replay(dataset, archive):
    folder = DATA / ("mopsi" if dataset == "mopsi" else dataset + "_66")
    base = pd.read_csv(folder / "cases.csv.gz", float_precision="round_trip")
    base = base[base.arm.eq(run.FROZEN)].copy()
    assert base.alpha.eq(66).all() and not base.excluded.any()
    run.validate(base, [run.FROZEN])
    base["issued"] = emit(base)
    base = base.set_index(KEY, verify_integrity=True)
    records = []
    for label in (
        ["chronological"]
        if dataset == "simdrive100"
        else ["chronological", "random_seed13"]
    ):
        people, frame, pred, scored = inputs(dataset, label, archive)
        j = 0
        for uid, tr, te in people:
            _, regs, labels, grid, proj, lib, suffix = run.structures(
                tr + te, tr, uid, label, CFG
            )
            ends = np.array([p.endpoint_xy for p in tr])
            for t in te:
                i = observed_index(t, 0.66)
                key = (uid, t.trip_id, label)
                assert (
                    tuple(frame.iloc[j][KEY]) == key and frame.iloc[j].prefix == i + 1
                )
                row = base.loc[key]
                # Road refinement cannot change the destination, evidence or emission.
                choices, _ = run.P.decisions(
                    run.P.masked(t, i),
                    i,
                    tr,
                    regs,
                    labels,
                    grid,
                    CFG,
                    suffix,
                    lib,
                    proj,
                    False,
                )
                item = choices[run.FROZEN]
                assert bool(item) == bool(row.coverage)
                ours = np.nan
                if item:
                    assert abs(item[1].confidence - row.q) < 1e-10
                    dest = (item[0].dest_x, item[0].dest_y)
                    ours = euclid(*dest, *t.endpoint_xy)
                    np.testing.assert_array_equal(
                        np.array(outcome(t, i, regs, dest))[COLUMNS], row[HITS].values
                    )
                other = pred[j, 8] + [t.x[i], t.y[i]]
                np.testing.assert_array_equal(
                    np.array(outcome(t, i, regs, other))[COLUMNS],
                    scored.iloc[j][HITS].values,
                )
                region, d = nearest_cluster(*t.endpoint_xy, regs)
                nearest = float(np.min(np.linalg.norm(ends - t.endpoint_xy, axis=1)))
                known = nearest <= 200
                assert known == (not row.novel)
                records.append(
                    dict(
                        driver_id=uid,
                        trip_id=t.trip_id,
                        split_label=label,
                        issued=bool(row.issued),
                        known=known,
                        one_m=nearest <= 1,
                        inside200=d <= region.radius_p90_m
                        and region.radius_p90_m == 200,
                        loop=dataset == "mopsi"
                        and row.far_m >= 500
                        and row.return_m <= 200,
                        selective=ours,
                        joint=euclid(*other, *t.endpoint_xy),
                    )
                )
                j += 1
        assert j == len(frame)
        print(dataset, label, j, "matched", flush=True)
    result = pd.DataFrame(records)
    assert (
        result.set_index(KEY, verify_integrity=True)
        .index.sort_values()
        .equals(base.index.sort_values())
    )
    return result


def median_interval(x, draws=10000):
    """Resample users with multiplicity; each draw pools both methods over the same trips."""
    idx, users = pd.factorize(x.driver_id, sort=True)
    rng = np.random.default_rng(20261020)
    n = len(users)
    sample = rng.integers(0, n, size=(draws, n))
    errors = x[["selective", "joint"]].to_numpy()
    diffs = np.empty(draws)
    for i, draw in enumerate(sample):
        counts = np.bincount(draw, minlength=n)
        s, j = np.median(np.repeat(errors, counts[idx], axis=0), axis=0)
        diffs[i] = j - s
    return np.quantile(diffs, [0.025, 0.975])


def summarize(dataset, frame):
    if frame.duplicated(KEY).any() or frame[KEY].isna().any().any():
        raise ValueError("Missing or repeated case key")
    flags = ["issued", "known", "one_m", "inside200", "loop"]
    assert all(frame[c].dtype == bool for c in flags)
    allrows = frame.issued.notna()
    groups = {
        "all": allrows,
        "known": frame.known,
        "new": ~frame.known,
        "known_in_region_r200": frame.known & frame.inside200,
    }
    if dataset == "mopsi":
        groups["known_no_returns"] = frame.known & ~frame.loop
    rows = []
    for group, mask in groups.items():
        x = frame[mask & frame.issued]
        errors = x[["selective", "joint"]]
        if (
            not len(x)
            or not np.isfinite(errors).all().all()
            or errors.lt(0).any().any()
        ):
            raise ValueError("Invalid common endpoint errors")
        med = errors.median()
        personal = errors.groupby(x.driver_id).median()
        rows.append(
            dict(
                dataset=dataset,
                group=group,
                cases=int(mask.sum()),
                common=len(x),
                common_users=len(personal),
                lower_users=int((personal.selective < personal.joint).sum()),
                near_training_1m=int((mask & frame.one_m).sum()),
                near_training_pct=100 * frame.loc[mask, "one_m"].mean(),
                selective_median_m=med.selective,
                joint_median_m=med.joint,
                reduction_m=med.joint - med.selective,
                selective_p90_m=errors.selective.quantile(0.9),
                joint_p90_m=errors.joint.quantile(0.9),
                selective_100m_pct=100 * errors.selective.le(100).mean(),
                joint_100m_pct=100 * errors.joint.le(100).mean(),
            )
        )
    lo, hi = median_interval(frame[frame.known & frame.issued])
    return pd.DataFrame(rows), pd.DataFrame(
        [dict(dataset=dataset, group="known", lo95_m=lo, hi95_m=hi)]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["geolife", "simdrive100", "mopsi"])
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a normal Python interpreter without -O")
    frame = replay(args.dataset, args.archive)
    scores, intervals = summarize(args.dataset, frame)
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, df in (("errors", scores), ("interval", intervals)):
        df.to_csv(
            TABLES / f"{args.dataset}_{name}.csv", index=False, float_format="%.8f"
        )
    print(
        scores[
            ["group", "cases", "common", "selective_median_m", "joint_median_m"]
        ].to_string(index=False)
    )
    print(intervals.to_string(index=False))


if __name__ == "__main__":
    main()
