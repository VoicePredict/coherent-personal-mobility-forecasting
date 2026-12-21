"""Audit grid geometry in the primary, sensitivity and city evaluations."""

import argparse
import numpy as np
import pandas as pd
from neural_grid import PRIVATE
from publication import read, save, SOURCES
from report import emit, FROZEN


def counts(ds, x, population):
    for (split, alpha, arm), a in x.groupby(["split_label", "alpha", "arm"]):
        c = a.geometry.value_counts()
        if not set(c.index) <= set(["local", "standard", "flexible", "fallback"]):
            raise ValueError("Invalid routing status")
        yield dict(
            dataset=ds,
            split=split,
            alpha=alpha,
            arm=arm,
            population=population,
            grid=len(a),
            **{k: c.get(k, 0) for k in ["local", "standard", "flexible", "fallback"]},
        )


def continuity(ds, x):
    x = x[x.arm == FROZEN]
    for policy, active in [("admissible", x.coverage.eq(1)), ("q048", emit(x))]:
        a = x[active & x.family.eq("grid")]
        if (
            not np.isfinite(a[["grid_steps", "grid_max_m"]]).all().all()
            or (a.grid_max_m > 350 * np.sqrt(2) + 1e-6).any()
        ):
            raise ValueError("Invalid grid path")
        yield dict(
            dataset=ds,
            policy=policy,
            cases=len(x),
            issued=active.sum(),
            grid=len(a),
            multi_cell=(a.grid_steps > 0).sum(),
            steps=a.grid_steps.sum(),
            nonlocal_steps=0,
            max_step_m=a.grid_max_m.max(),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    audit, steps = [], []
    for ds in SOURCES:
        for pct, weights in [(33, False), (50, False), (66, False), (66, True), (80, False)]:
            x = read(ds, pct, weights)
            if pct == 66 and not weights:
                steps.extend(continuity(ds, x))
            if weights:
                x = x[x.arm != FROZEN]
            audit.extend(counts(ds, x[x.family == "grid"], "admissible"))
    for split in ("chronological", "random_seed13"):
        x = pd.read_csv(PRIVATE / f"beijing_{split}" / "scores.csv.gz")
        a = x[x.issued.eq(1) & x.geometry.ne("none")].assign(alpha=66, arm=FROZEN)
        audit.extend(counts("beijing", a, "issued"))
    save("geometry_audit", audit, args.check)
    save("continuity", steps, args.check)


if __name__ == "__main__":
    main()
