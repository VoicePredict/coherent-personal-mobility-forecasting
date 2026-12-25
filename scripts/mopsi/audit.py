"""Cohort, road coverage and operating point counts for Mopsi (supplementary notes and S3C)."""

from archive import DATA, OUT
import json
import pandas as pd
from report import emit
from run_motion import FROZEN, TOP, validate


def counts(panel, x):
    issued = emit(x)
    eligible = x.coverage.eq(1)
    correct = eligible & x.ead.eq(1)
    error = eligible & ~correct
    assert x.ead.isin([0, 1]).all() and not (issued & ~eligible).any()
    grid = issued & x.family.eq("grid")
    multi = grid & x.grid_steps.gt(0)
    road = multi & x.geometry.isin(["standard", "flexible"])
    fallback = multi & x.geometry.eq("fallback")
    assert (road | fallback).equals(multi)
    return dict(
        panel=panel,
        cases=len(x),
        users=x.driver_id.nunique(),
        unique_test=len(x.drop_duplicates(["driver_id", "trip_id"])),
        top4_cases=x.groupby("driver_id").size().nlargest(4).sum(),
        top4_pct=100 * x.groupby("driver_id").size().nlargest(4).sum() / len(x),
        known=(~x.novel).sum(),
        masked=x.mask_checked.sum(),
        excluded=x.excluded.sum(),
        prefix_in_bbox=x.city.sum(),
        grid=grid.sum(),
        local_grid=(grid & ~multi).sum(),
        multi=multi.sum(),
        refined=road.sum(),
        fallback=fallback.sum(),
        admissible=eligible.sum(),
        no_candidate=(~eligible).sum(),
        filtered=(eligible & ~issued).sum(),
        issued=issued.sum(),
        case_coverage_pct=issued.mean() * 100,
        correct=correct.sum(),
        retained=(correct & issued).sum(),
        retained_pct=100 * issued[correct].mean(),
        errors=error.sum(),
        withheld=(error & ~issued).sum(),
        withheld_pct=100 * (~issued[error]).mean(),
        residual_errors=(error & issued).sum(),
        residual_error_pct=100 * error[issued].mean(),
    )


def main():
    data = pd.read_csv(DATA / "cases.csv.gz", float_precision="round_trip")
    validate(data, [FROZEN, TOP])
    a = data[data.arm.eq(FROZEN)]
    assert len(a) == 2880 and a.alpha.eq(66).all() and not a.excluded.any()
    assert a.groupby("split_label").size().to_dict() == {
        "chronological": 1440,
        "random_seed13": 1440,
    }
    assert a.groupby(["driver_id", "split_label"]).mask_checked.sum().eq(1).all()
    rows = [counts(panel, x) for panel, x in a.groupby("split_label")]
    rows.append(counts("both", a))
    pd.DataFrame(rows).to_csv(OUT / "operating.csv", index=False, float_format="%.8f")
    totals = json.loads((DATA / "cohort.json").read_text())
    pd.DataFrame([totals]).to_csv(OUT / "cohort.csv", index=False, float_format="%.8f")
    print(
        "Mopsi: matched",
        len(a),
        "cases;",
        rows[-1]["unique_test"],
        "distinct recordings",
    )


if __name__ == "__main__":
    main()
