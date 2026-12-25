"""Independent post-run geometry audit. No round-trip classifier, no change to the forecast."""

# Load the shared script path and thread settings before numerical imports.
from archive import DATA, EXP, SHA

import hashlib
import sys
from pathlib import Path

import forecasting as M
import numpy as np
import pandas as pd
import run_motion as R
from analyze import ref, write
from run import load_trips


def lines(source):
    out = []
    s = EXP["route_eval_steps"]
    for uid in pd.read_csv(DATA / "histories.csv").uid:
        trips = load_trips(source, int(uid))
        for split in EXP["splits"]:
            label = split["label"]
            tr, te = M.split_driver_trips(
                trips, label, split["mode"], EXP["train_fraction"], split["seed"]
            )
            M.reproject_trips(trips, M.train_centered_aeqd_crs(tr)[0])
            for t in te:
                i = M.observed_index(t, EXP["observed_fraction"])
                p = (t.x[i], t.y[i])
                straight = M.resample_polyline_xy(np.asarray([p, t.start_xy]), s)
                truth = M.resample_suffix_xy(t, i, s)

                def score(z):
                    return np.mean(
                        np.linalg.norm(z - truth, axis=1)
                        <= EXP["route_step_threshold_m"]
                    )

                out.append(
                    dict(
                        driver_id=uid,
                        trip_id=t.trip_id,
                        split_label=label,
                        alpha=66,
                        back_route=score(straight),
                        still_route=score(np.array(p)),
                        check_start=int(M.euclid(*t.start_xy, *t.endpoint_xy) <= 1000),
                    )
                )
    return pd.DataFrame(out)


def run(source):
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA
    data = pd.read_csv(DATA / "cases.csv.gz", float_precision="round_trip")
    assert not data.excluded.any()
    a, b = [
        data[data.arm == k].sort_values(R.KEY).reset_index(drop=True)
        for k in (R.FROZEN, R.TOP)
    ]
    a = a.merge(lines(source), how="left", on=R.KEY, validate="1:1")
    assert a[R.KEY].equals(b[R.KEY]) and a.check_start.eq(a.start_dest1km).all()
    assert a.back_route.notna().all()
    issued = ref.emit(a)
    retrieved = b.coverage.eq(1)
    loop = (a.return_m <= 200) & (a.far_m >= 500)
    rows = []
    diffs = []
    parts = []
    for panel, mask in [
        ("both", a.driver_id.notna()),
        ("chronological", a.split_label == "chronological"),
        ("random_seed13", a.split_label == "random_seed13"),
    ]:
        for group, g in [
            ("all", mask),
            ("loop", loop),
            ("open", (a.return_m > 200) & (a.far_m >= 500)),
            ("local", a.far_m < 500),
            ("far_end", a.return_m > 1000),
            ("known", ~a.novel),
            ("new", a.novel),
            ("interior", a.interior),
        ]:
            use = mask & g
            key = dict(panel=panel, group=group)
            for tag, h in [("all", use), ("issued", use & issued)]:
                x = a[h]
                metrics = ["ead", "route", "short1km"]
                model = (
                    x[metrics].mul(issued[h], axis=0).groupby(x.driver_id).mean() * 100
                )
                ctl = (
                    x[["start_ead", "back_route", "current_short1km", "still_route"]]
                    .groupby(x.driver_id)
                    .mean()
                    * 100
                )
                rows.append(
                    dict(
                        **key,
                        scope=tag,
                        users=len(model),
                        cases=len(x),
                        **model.mean().to_dict(),
                        **ctl.mean().to_dict(),
                    )
                )
                for k, v in [
                    ("ead", "start_ead"),
                    ("route", "back_route"),
                    ("route", "still_route"),
                    ("short1km", "current_short1km"),
                ]:
                    ref.paired(
                        model[[k]],
                        ctl[[v]].rename(columns={v: k}),
                        dict(**key, left="model", right=v, scope=tag),
                        diffs,
                    )
            for tag, h in [
                ("both", issued & retrieved),
                ("only_method", issued & ~retrieved),
                ("only_retrieval", ~issued & retrieved),
                ("neither", ~issued & ~retrieved),
            ]:
                z = use & h
                contrib = (a.ead * issued - b.ead * retrieved) * h
                parts.append(
                    dict(
                        **key,
                        scope=tag,
                        users=a[z].driver_id.nunique(),
                        cases=z.sum(),
                        method_success=int(a[z & issued].ead.sum()),
                        retrieval_success=int(b[z & retrieved].ead.sum()),
                        motion_count=int((z & issued & (a.family == "motion")).sum()),
                        motion_hits=int(
                            a[z & issued & (a.family == "motion")].ead.sum()
                        ),
                        delta_equal_contribution_pp=100
                        * contrib[use].groupby(a.driver_id[use]).mean().mean(),
                    )
                )
    write("simple_controls", rows)
    write("simple_contrasts", diffs)
    write("gain_sources", parts)
    print("Checked endpoints and route controls:", len(a))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
