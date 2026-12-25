"""Post-forecast stratification. The test endpoint is never used to decide whether to issue."""

# Load the shared script path and thread settings before numerical imports.
from archive import DATA, OUT

import json

import numpy as np
import pandas as pd
import report as ref
from run_motion import FROZEN, KEY, NAMES, TOP, validate


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + ".csv"), index=False, float_format="%.8f")


def avg(a, k):
    return 100 * a.groupby("driver_id")[k].mean().mean()


def run():
    data = pd.read_csv(DATA / "cases.csv.gz", float_precision="round_trip")
    validate(data, [FROZEN, TOP])
    original, _, _ = ref.summaries("geolife", data, ref.Q)
    a, b = [
        data[data.arm == k].sort_values(KEY).reset_index(drop=True)
        for k in (FROZEN, TOP)
    ]
    assert a[KEY].equals(b[KEY]) and a.return_m.equals(b.return_m)
    assert a.novel.equals(b.novel) and a.interior.equals(b.interior)
    assert a.interior.equals(a.remaining > 300)
    # Partitions are mutually exclusive. The radius checks and familiarity splits are additional.
    active = ref.emit(a)
    ready = a.coverage.eq(1)
    ctrl = b.coverage.eq(1)
    a["known"] = ~a.novel
    a["loop"] = a.return_m.le(200) & a.far_m.ge(500)
    a["local"] = a.far_m.lt(500)
    a["open"] = a.return_m.gt(200) & ~a.local
    assert a[["loop", "local", "open"]].sum(axis=1).eq(1).all()
    top3 = pd.read_csv(DATA / "histories.csv").nlargest(3, "n").uid
    stats = []
    contrasts = []
    diag = []
    geom = []
    for panel, mask in [
        ("both", a.driver_id.notna()),
        ("chronological", a.split_label == "chronological"),
        ("random_seed13", a.split_label == "random_seed13"),
    ]:
        subs = {
            "all": mask,
            "known": a.known,
            "new": a.novel,
            "interior": a.interior,
            "ends_by_5min": ~a.interior,
            "loop": a.loop,
            "local": a.local,
            "open": a.open,
            "nonloop": ~a.loop,
            "far_end": a.return_m.gt(1000),
            "loop100": a.return_m.le(100) & ~a.local,
            "loop500": a.return_m.le(500) & ~a.local,
            "open500": a.return_m.gt(500),
            "no_largest3": ~a.driver_id.isin(top3),
            "common": active & ctrl,
            "open_known": a.open & a.known,
            "open_new": a.open & a.novel,
            "loop_known": a.loop & a.known,
            "loop_new": a.loop & a.novel,
            "loop_away_now": a.loop & a.start_to_obs_m.gt(500),
            "interior_open": a.interior & a.open,
            "new_far_end": a.novel & a.return_m.gt(1000),
        }
        for g, condition in subs.items():
            idx = mask & condition
            x = a[idx]
            if x.empty:
                continue
            tag = dict(panel=panel, group=g)
            diag.append(
                dict(
                    **tag,
                    users=x.driver_id.nunique(),
                    cases=len(x),
                    pct=100 * len(x) / mask.sum(),
                    share_equal=100
                    * idx[mask].groupby(a.driver_id[mask]).mean().mean(),
                    duration_med_min=x.duration.median() / 60,
                    suffix_med_m=x.suffix_m.median(),
                    return_med_m=x.return_m.median(),
                    remaining_med_min=x.remaining.median() / 60,
                    masked=int(x.mask_checked.sum()),
                    excluded_cases=int(x.excluded.gt(0).sum()),
                    **{
                        k: avg(x, k)
                        for k in (
                            "known",
                            "covered",
                            "start_ead",
                            "current_ead",
                            "start_dest1km",
                            "start_dest250",
                            "current_dest1km",
                            "current_short1km",
                            "interior",
                            "city",
                        )
                    },
                    known_count=x.known.sum(),
                    interior_count=x.interior.sum(),
                    common=(active & ctrl & idx).sum(),
                    only_ours=(active & ~ctrl & idx).sum(),
                    only_top=(~active & ctrl & idx).sum(),
                    neither=(~active & ~ctrl & idx).sum(),
                )
            )
            results = {}
            for arm, frame, keep in [
                ("selective", a, active),
                ("admissible", a, ready),
                ("retrieval", b, ctrl),
            ]:
                users = ref.estimate(
                    frame[idx], keep[idx], dict(**tag, policy=arm), stats
                )
                results[arm] = users
                acc = frame[idx & keep]
                stats[-1].update(
                    issued_users=acc.driver_id.nunique(),
                    **{
                        "accepted_equal_" + k: avg(acc, k)
                        for k in ["ead", "dest1km", "dest250", "route", "short1km"]
                    },
                )
            for k in ["selective", "admissible"]:
                ref.paired(
                    results[k],
                    results["retrieval"],
                    dict(**tag, left=k, right="retrieval"),
                    contrasts,
                )
                for key in ["start", "current"]:
                    scores = (
                        x.groupby("driver_id")[[key + "_ead", key + "_dest1km"]].mean()
                        * 100
                    )
                    scores.columns = ["ead", "dest1km"]
                    ref.paired(
                        results[k][["ead", "dest1km"]],
                        scores,
                        dict(**tag, left=k, right=key),
                        contrasts,
                    )
            for (fam, kind), p in a[idx & active].groupby(["family", "geometry"]):
                geom.append(
                    dict(
                        **tag,
                        family=fam,
                        geometry=kind,
                        issued=len(p),
                        success=int(p.ead.sum()),
                        pooled_route=p.route.mean() * 100,
                        users=p.driver_id.nunique(),
                    )
                )
    st = pd.DataFrame(stats)
    for row in original[original.scope.eq("all")].itertuples():
        arm = (
            "retrieval"
            if row.arm == TOP
            else "selective"
            if row.policy == "q048"
            else "admissible"
        )
        sel = st[(st.panel == row.panel) & (st.group == row.group) & (st.policy == arm)]
        np.testing.assert_allclose(
            sel[NAMES].values[0], [getattr(row, k) for k in NAMES], rtol=0, atol=1e-10
        )
    write("performance", st)
    write("contrasts", contrasts)
    write("diagnostics", diag)
    write("choices", geom)
    audit = dict(
        unique_test=int(len(a.drop_duplicates(["driver_id", "trip_id"]))),
        repeated_across_splits=int(a.duplicated(["driver_id", "trip_id"]).sum()),
        case_count=len(a),
        users=int(a.driver_id.nunique()),
        known=int(a.known.sum()),
        masks=int(a.mask_checked.sum()),
        time_exclusions=int(a.excluded.sum()),
        issued=int(active.sum()),
        interior=int(a.interior.sum()),
        gaps1h=int((a.max_gap > 3600).sum()),
        cross_checked_personal_summary=True,
    )
    (DATA / "checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(audit)
    print(
        st[
            (st.panel == "chronological")
            & (st.group.isin(["all", "loop", "local", "open"]))
        ][
            [
                "group",
                "policy",
                "cases",
                "users",
                "issued",
                "coverage",
                "ead",
                "dest250",
                "dest1km",
                "short1km",
                "route",
            ]
        ]
        .round(2)
        .to_string(index=False)
    )


if __name__ == "__main__":
    run()
