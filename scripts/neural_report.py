"""Create joint, destination-only and cross-history exposure tables after prediction."""

import argparse
from collections import defaultdict
import pandas as pd
import numpy as np
from neural_grid import PANELS, PRIVATE
from neural_score import JT, TG, MET, DEST
from publication import read, save
from report import paired, emit, estimate, FROZEN

KEY = ["driver_id", "trip_id", "split_label"]
BASIC = ["ead", "dest250", "dest500", "dest1km", "short1km", "route"]
NAMES = ["ead", "dest250m", "dest500m", "dest1000m", "short1km", "route"]


def scores(x, model):
    names = DEST if model == TG else MET
    return x[[model + "_" + s for s in names]].set_axis(names, axis=1)


def histories(x, primary):
    a = primary[primary.arm == FROZEN].copy()
    a["issued"] = emit(a).astype(int)
    a = (
        a.set_index(KEY, verify_integrity=True)
        .loc[x.set_index(KEY, verify_integrity=True).index]
        .reset_index()
    )
    assert a[KEY + ["novel", "interior"]].equals(x[KEY + ["novel", "interior"]])
    if "issued" in x:
        assert a.issued.equals(x.issued)
        np.testing.assert_allclose(
            scores(x, FROZEN)[NAMES], a[BASIC].mul(a.issued, axis=0), rtol=0, atol=1e-9
        )
    else:
        x["issued"] = a.issued
        x[[FROZEN + "_" + s for s in NAMES]] = a[BASIC].mul(a.issued, axis=0).values
    return x


def joint(x, tables):
    for group, mask in [
        ("all", x.index >= 0),
        ("known", ~x.novel),
        ("new", x.novel),
        ("chrono", x.split_label == "chronological"),
        ("random", x.split_label == "random_seed13"),
        ("interior", x.interior),
    ]:

        def make(model):
            data = x.loc[mask, ["driver_id"]].copy()
            data["coverage"] = x.loc[mask, "issued"] if model == FROZEN else 1
            data[BASIC] = x.loc[mask, [model + "_" + s for s in NAMES]].values
            return estimate(
                data,
                data.coverage.eq(1),
                dict(group=group),
                tables["geolife_joint_metrics"] if model == JT else [],
                BASIC,
            )

        paired(make(FROZEN), make(JT), dict(group=group), tables["geolife_joint_paired"])


def city(panel, x, tables):
    for group, mask in [
        ("all", x.index >= 0),
        ("new", x.novel),
        ("known", ~x.novel),
        ("interior", x.interior),
        ("new_interior", x.novel & x.interior),
        ("known_interior", ~x.novel & x.interior),
    ]:
        y = x.loc[mask]
        tag = dict(panel=panel, policy="q048", group=group, scope="all", cases=len(y))
        full = None
        for model in [FROZEN, JT, TG]:
            data = scores(y, model).copy()
            data.insert(0, "coverage_pct", y.issued if model == FROZEN else 1)
            assert (
                np.isfinite(data).all().all() and data.ge(0).all().all() and data.le(1).all().all()
            )
            u = data.groupby(y.driver_id).mean() * 100
            tables["city_metrics"].append(
                dict(
                    **tag,
                    method=model,
                    users=len(u),
                    issued=int(data.coverage_pct.sum()),
                    **u.mean().to_dict(),
                )
            )
            if model == FROZEN:
                full = u
            else:
                paired(
                    full[u.columns], u, dict(**tag, left=FROZEN, right=model), tables["city_paired"]
                )


def destination_agreement(panel, x):
    """Pooled binary outcomes on trips served by both joint systems."""
    common = x[x.issued == 1]
    if common.empty:
        raise ValueError("No common forecasts")
    rows = []
    for model in (FROZEN, JT):
        pair = scores(common, model)[["dest1000m", "ead"]]
        if not pair.isin([0, 1]).all().all():
            raise ValueError("Expected finite binary destination hits")
        near, region = pair.astype(bool).values.T
        rows.append(
            dict(
                panel=panel,
                method=model,
                cases=len(common),
                both=int((near & region).sum()),
                d1000_only=int((near & ~region).sum()),
                ead_only=int((region & ~near).sum()),
                neither=int((~near & ~region).sum()),
            )
        )
    return rows


def exposure(panel, x, tables):
    for group, flag in [("other_train", x.shared), ("no_train", ~x.shared)]:
        y = x[x.novel & flag]
        if y.empty:
            continue
        row = dict(
            panel=panel,
            group=group,
            cases=len(y),
            users=y.driver_id.nunique(),
            issued=y.issued.sum(),
        )
        for model in [FROZEN, JT]:
            row[model + "_ead"] = 100 * y.groupby("driver_id")[model + "_ead"].mean().mean()
        tables["exposure"].append(row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a normal interpreter without -O")
    tables = defaultdict(list)
    for panel in PANELS[:3]:
        x = pd.read_csv(PRIVATE / panel / "scores.csv.gz", float_precision="round_trip")
        if panel.startswith("simdrive100"):
            x = histories(x, read("simdrive100"))
            tables["destination_agreement"] = destination_agreement(panel, x)
        city(panel, x, tables)
        exposure(panel, x, tables)
    geo = pd.concat(
        [
            pd.read_csv(PRIVATE / panel / "scores.csv.gz", float_precision="round_trip")
            for panel in PANELS[3:]
        ],
        ignore_index=True,
    )
    geo = histories(geo, read("geolife"))
    joint(geo, tables)
    for split, x in geo.groupby("split_label"):
        exposure("geolife_" + split, x, tables)
    for name, rows in tables.items():
        save(name, rows, args.check)
