"""Private route-control scores and aggregate comparisons on identical decisions."""

import argparse
import math
import numpy as np
import pandas as pd
import forecasting as M
import report
from publication import read, save

SCORES = [
    "r350",
    "r100",
    "r50",
    "after350",
    "after100",
    "after50",
    "middle100",
    "middle350",
    "short1km",
    "short250",
    "short500",
    "middle50",
    "ead",
    "dest250",
    "dest500",
    "dest1km",
]
ARMS = ["adjacent_grid", "adjacent_corridor"]


def hits(pred, truth, short, target):
    d = np.hypot(*(pred - truth).T)
    err = math.dist(short, target)
    assert d.shape == (10,) and np.isfinite(d).all() and math.isfinite(err)
    return [(v <= r).mean() for v in (d, d[1:]) for r in (350, 100, 50)] + [
        (d[1:-1] <= 100).mean(),
        (d[1:-1] <= 350).mean(),
        err <= 1000,
        err <= 250,
        err <= 500,
        (d[1:-1] <= 50).mean(),
    ]


def report_all(ds, x, g, v):
    usage, metrics, paired, reasons = [], [], [], []
    groups = list(x.groupby("split_label"))
    if ds == "geolife":
        groups.insert(0, ("both", x))
    for lab, part in groups:
        for policy in ["q048", "admissible"]:
            choose = x.issued if policy == "q048" else x.coverage.eq(1)
            mask = x.index.isin(part.index)
            active = choose & mask
            grid = active & x.family.eq("grid")
            multi = grid & g.kind.ne("local")
            road = multi & g.kind.isin(["standard", "flexible"])
            fallback = multi & ~road
            assert g.loc[fallback, "kind"].eq("fallback").all()
            tag = dict(dataset=ds, panel=lab, policy=policy)
            info = dict(
                **tag,
                cases=len(part),
                issued=int(active.sum()),
                grid=int(grid.sum()),
                single=int((grid & ~multi).sum()),
                multi=int(multi.sum()),
                standard=int((road & g.kind.eq("standard")).sum()),
                flexible=int((road & g.kind.eq("flexible")).sum()),
                road=int(road.sum()),
                fallback=int(fallback.sum()),
                road_share_pct=100 * road.sum() / multi.sum() if multi.any() else np.nan,
            )
            if policy == "q048" and (lab == "both" or ds == "simdrive100"):
                print(info)
            for col in ["access", "offset", "ratio"]:
                vals = g.loc[road, col]
                if not vals.empty:
                    for q, name in [(0.5, "median"), (0.9, "p90"), (1.0, "max")]:
                        info[col + "_" + name] = vals.quantile(q)
            usage.append(info)
            for (stage, reason), n in g[multi].groupby(["kind", "reason"]).size().items():
                reasons.append(dict(**tag, stage=stage, initial_status=reason, n=int(n)))
            for scope, keep in [
                ("all", mask),
                ("issued_grid", grid),
                ("issued_multi", multi),
                ("converted", road),
                ("fallback", fallback),
                ("interior", mask & x.interior),
            ]:
                subset = x[keep]
                if subset.empty:
                    continue
                users = subset.driver_id.to_numpy()
                sc = dict(**tag, scope=scope, cases=len(subset), issued=int(active[keep].sum()))
                scores = []
                for j, name in enumerate(ARMS):
                    values = np.column_stack([np.ones(len(subset)), v[keep, j, :]]) * 100
                    values[~active[keep].to_numpy()] = 0.0
                    people = (
                        pd.DataFrame(values, columns=["coverage", *SCORES]).groupby(users).mean()
                    )
                    metrics.append(
                        dict(**sc, arm=name, users=len(people), **people.mean().to_dict())
                    )
                    scores.append(people[SCORES[:-4]])
                report.paired(scores[1], scores[0], sc, paired)
                for rec in paired[-len(SCORES[:-4]) :]:
                    idx = SCORES.index(rec["metric"])
                    delta = v[keep, 1, idx] - v[keep, 0, idx]
                    delta[~active[keep].to_numpy()] = 0.0
                    rec.update(up=int((delta > 1.0e-10).sum()), down=int((delta < -1.0e-10).sum()))
    return dict(usage=usage, metrics=metrics, paired=paired, reasons=reasons)


def summary(ds, x, d, v):
    rows, usage = [], []
    groups = list(x.groupby("split_label"))
    if ds == "geolife":
        groups.insert(0, ("both", x))
    for lab, part in groups:
        active = x.issued
        full = x.index.isin(part.index)
        multi = full & active & d.multi.eq(True)
        both = multi & d.common.eq(True)
        standard = both & d.soft.eq("standard") & d.shortest.eq("standard")
        changed = multi & d.changed.eq(True)

        def road(s):
            return multi & s.isin(["standard", "flexible"])

        sr, pr = road(d.soft), road(d.shortest)
        assert np.array_equal(sr & pr, both)
        assert (both & ~changed).sum() == (multi & d.identical.eq(True)).sum()
        usage.append(
            dict(
                dataset=ds,
                panel=lab,
                cases=len(part),
                issued=int((active & full).sum()),
                multi=multi.sum(),
                soft=sr.sum(),
                shortest=pr.sum(),
                both=both.sum(),
                same=(both & ~changed).sum(),
                changed=changed.sum(),
                only_soft=(sr & ~pr).sum(),
                only_shortest=(pr & ~sr).sum(),
                neither=(multi & ~pr & ~sr).sum(),
                standard=standard.sum(),
                standard_same=(standard & ~changed).sum(),
            )
        )

        for name, keep in [
            ("all", full),
            ("multi", multi),
            ("both", both),
            ("standard", standard),
            ("changed", changed),
            ("changed_both", changed & both),
            ("changed_standard", changed & standard),
            ("other", multi & ~standard),
            ("only_shortest", pr & ~sr),
            ("only_soft", sr & ~pr),
        ]:
            if not keep.any():
                continue
            a = v[keep] * 100
            a[~active[keep].to_numpy()] = 0
            ids = x.driver_id[keep].to_numpy()
            means = [pd.DataFrame(a[:, j], columns=SCORES).groupby(ids).mean() for j in [0, 1]]
            tag = dict(dataset=ds, panel=lab, scope=name, n=len(ids))
            report.paired(means[1], means[0], tag, rows)
            for i, rec in enumerate(rows[-len(SCORES) :]):
                delta = a[:, 1, i] - a[:, 0, i]
                rec.update(
                    shortest=means[0].iloc[:, i].mean(),
                    soft=means[1].iloc[:, i].mean(),
                    up=(delta > 1.0e-9).sum(),
                    down=(delta < -1.0e-9).sum(),
                    case_pp=delta.mean(),
                )
                assert np.isclose(rec["delta_pp"], rec["soft"] - rec["shortest"])

    return dict(usage=usage, results=rows)


def audit(grid, soft, plain, info, other, t, i, stats):
    if soft is None:
        return {}
    truth = M.resample_suffix_xy(t, i, 10)
    target = M.true_lookahead_point(t, i, 5.0)[:2]
    fields = {**info, "soft": info.get("kind"), "shortest": other.get("kind")}
    if info:
        fields["multi"] = info["steps"] > 0
        both = info["kind"] in ("standard", "flexible") and other["kind"] in (
            "standard",
            "flexible",
        )
        a, b = [np.column_stack([r[0].route_x, r[0].route_y]) for r in [soft, plain]]
        same = a.shape == b.shape and np.allclose(a, b, rtol=0, atol=1.0e-5)
        fields.update(common=both, identical=both and same, changed=not same)
    for label, record in zip(["grid", "soft", "shortest"], [grid, soft, plain]):
        y = record[0]
        if y.route_trip is None:
            pts = M.resample_polyline_xy(np.column_stack([y.route_x, y.route_y]), 10)
        else:
            pts = M.resample_suffix_xy(y.route_trip, y.route_index, 10)
        timed = M.predicted_lookahead_point(y, 5.0)[:2]
        vals = hits(pts, truth, timed, target)
        if label == "soft":
            np.testing.assert_allclose([vals[0], vals[8]], [stats[8], stats[7]], rtol=0, atol=1e-10)
        fields.update({label + "_" + k: v for k, v in zip(SCORES[:-4], vals)})
    return {
        "road_" + k: float(v) if isinstance(v, (bool, np.bool_)) else v for k, v in fields.items()
    }


def tables(ds, x):
    x = x[x.arm.eq("motion_rank")].reset_index(drop=True).copy()
    x["issued"] = report.emit(x)
    g = x.filter(regex="^road_").rename(columns=lambda c: c[5:])
    if "kind" not in g or not x.family.eq("grid").equals(g.kind.notna()):
        raise ValueError("Missing or stale road diagnostics; regenerate with --ablations")
    arrays = {}
    for name in ("grid", "soft", "shortest"):
        z = g[[name + "_" + k for k in SCORES[:-4]]].to_numpy(dtype=float)
        z[~x.coverage.eq(1)] = 0
        if not np.isfinite(z).all() or (z < 0).any() or (z > 1).any():
            raise ValueError("Invalid route scores")
        arrays[name] = np.column_stack([z, x[SCORES[-4:]]])
    out = {}
    for prefix, rows in [
        ("adjacent", report_all(ds, x, g, np.stack([arrays["grid"], arrays["soft"]], axis=1))),
        ("shortest", summary(ds, x, g, np.stack([arrays["shortest"], arrays["soft"]], axis=1))),
    ]:
        for name, records in rows.items():
            out[f"{prefix}_{ds}_{name}"] = records
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["geolife", "simdrive100"])
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, rows in tables(args.dataset, read(args.dataset)).items():
        save(name, rows, args.check)
