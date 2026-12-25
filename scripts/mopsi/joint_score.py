"""Match the five-seed medoid to the reference model by person, trip and split."""

# Load the shared script path and thread settings before numerical imports.
from archive import CFG, DATA, OUT, SHA

import hashlib
import sys
from pathlib import Path

import forecasting as M
import numpy as np
import pandas as pd
import run_motion as R
from analyze import write
from joint_prepare import JT, SPLITS, cohort
from neural_data import prefix
from neural_grid import SEEDS
from neural_score import MET, joint_result, medoid
from report import emit, estimate, paired

COL = ["coverage", "ead", "dest250", "dest500", "dest1km", "short1km", "route"]
KEY = ["driver_id", "trip_id", "split_label"]


def score(source, label):
    panel = np.stack(
        [
            np.load(JT / (label + "_pred") / f"{s}.npy", allow_pickle=False)
            for s in SEEDS
        ]
    )
    assert panel.shape == (5, 1440, 10, 2) and np.isfinite(panel).all()
    ensemble = medoid(panel)
    keys = pd.read_csv(JT / (label + "_keys.csv"))
    rows = []
    with np.load(JT / (label + ".npz"), allow_pickle=False) as pack:
        seq, n = pack["test_local_seq"], pack["test_n"]
    for uid, tr, te in cohort(source, label):
        regs, _ = M.train_destination_clusters(tr, CFG)
        eps = np.array([p.endpoint_xy for p in tr])
        for t in te:
            j = len(rows)
            i = M.observed_index(t, 0.66)
            assert tuple(keys.iloc[j]) == (uid, t.trip_id, i + 1)
            np.testing.assert_array_equal(
                prefix(t, False, "mopsi")[0]["local_seq"], seq[j, : n[j]]
            )
            assert np.any(np.all(panel[:, j] == ensemble[j], axis=(1, 2)))
            v = dict(zip(MET, joint_result(t, i, regs, ensemble[j])))
            rows.append(
                dict(
                    driver_id=uid,
                    trip_id=t.trip_id,
                    split_label=label,
                    novel=np.min(np.linalg.norm(eps - np.array(t.endpoint_xy), axis=1))
                    > 200,
                    interior=t.t_s[i] + 300 < t.t_s[-1],
                    coverage=1.0,
                    ead=v["ead"],
                    dest250=v["dest250m"],
                    dest500=v["dest500m"],
                    dest1km=v["dest1000m"],
                    short1km=v["short1km"],
                    route=v["route"],
                )
            )
    assert len(rows) == len(keys) == 1440
    return pd.DataFrame(rows)


def summarize(df):
    ref = pd.read_csv(DATA / "cases.csv.gz", float_precision="round_trip")
    R.validate(ref, [R.FROZEN, R.TOP])
    a = ref[ref.arm == R.FROZEN].sort_values(KEY).reset_index(drop=True)
    b = df.sort_values(KEY).reset_index(drop=True)
    assert a[KEY + ["novel", "interior"]].equals(b[KEY + ["novel", "interior"]])
    assert len(a) == 2880 and not b.duplicated(KEY).any()
    assert (
        b[COL].notna().all().all()
        and b[COL].ge(0).all().all()
        and b[COL].le(1).all().all()
    )
    issued = emit(a)
    z = a.far_m.ge(500)
    loop = z & a.return_m.le(200)
    op = z & ~loop
    groups = {
        "all": a.driver_id.notna(),
        "known": ~a.novel,
        "new": a.novel,
        "interior": a.interior,
        "loop": loop,
        "open": op,
        "local": ~z,
        "no_returns": ~loop,
        "far_end": a.return_m.gt(1000),
        "open_known": op & ~a.novel,
        "open_new": op & a.novel,
        "new_far_end": a.novel & a.return_m.gt(1000),
        "no_returns_known": ~loop & ~a.novel,
        "no_returns_new": ~loop & a.novel,
    }
    stats = []
    intervals = []
    for panel in ["both", *SPLITS]:
        p = a.split_label.notna() if panel == "both" else a.split_label.eq(panel)
        for group, sub in groups.items():
            for scope, condition in [("all", p & sub), ("common", p & sub & issued)]:
                if not condition.any():
                    continue
                tag = dict(panel=panel, group=group, scope=scope)
                x = estimate(
                    a[condition],
                    issued[condition],
                    dict(**tag, method="selective"),
                    stats,
                    COL,
                )
                y = estimate(
                    b[condition],
                    b[condition].coverage.eq(1),
                    dict(**tag, method="joint"),
                    stats,
                    COL,
                )
                paired(x, y, dict(**tag, left="selective", right="joint"), intervals)
    report = pd.DataFrame(stats)
    old = pd.read_csv(OUT / "performance.csv")
    join = old[old.policy.eq("selective")].merge(
        report[(report.scope == "all") & (report.method == "selective")],
        on=["panel", "group"],
        validate="1:1",
    )
    assert len(join) >= 24
    for k in COL:
        np.testing.assert_allclose(join[k + "_x"], join[k + "_y"], rtol=0, atol=1.0e-7)
    write("joint_performance", report)
    write("joint_contrasts", intervals)
    print("Matched cases and verified personal scores:", len(a), len(join))
    print(
        report[(report.scope == "all") & report.group.isin(["all", "known", "new"])][
            ["panel", "group", "method", "users", "cases"] + COL
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    source = Path(sys.argv[1])
    assert hashlib.sha256(source.read_bytes()).hexdigest() == SHA
    for name, n in [("inputs", 2), ("outputs", 10)]:
        manifest = (JT / (name + ".sha256")).read_text().splitlines()
        expected = (
            {s + ".npz" for s in SPLITS}
            if name == "inputs"
            else {f"{s}_pred/{seed}.npy" for s in SPLITS for seed in SEEDS}
        )
        assert len(manifest) == n and {line.split()[1] for line in manifest} == expected
        for line in manifest:
            h, fn = line.split()
            assert hashlib.sha256((JT / fn).read_bytes()).hexdigest() == h
    rows = pd.concat([score(source, label) for label in SPLITS], ignore_index=True)
    rows.to_csv(JT / "scores.csv.gz", index=False)
    summarize(rows)
