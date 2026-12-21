"""Rebuild publication tables from private case files; no reference values used in estimation."""

import argparse
import hashlib
import json
from collections import defaultdict
import numpy as np
import pandas as pd

import report as R
import run_motion as A
from run_motion import ROOT, KEY, FROZEN, TOP, NAMES

OUT = ROOT / "outputs/tables"
REFERENCE = ROOT / "results/reference"
SOURCES = ("geolife", "simdrive100")
INDEX = "dataset panel group policy scope arm pct score threshold left left_pct right right_pct metric method".split()


def save(name, table, check=False):
    df = pd.DataFrame(table)
    if df.empty or not np.isfinite(df.select_dtypes("number").fillna(0)).all().all():
        raise ValueError(f"{name}: invalid results")
    OUT.mkdir(exist_ok=True, parents=True)
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.12g")
    if check:
        ref = pd.read_csv(REFERENCE / f"{name}.csv")
        indices = [k for k in INDEX if k in ref]
        if name == "confidence_matched":
            indices.append("issued")
        if name == "geometry_audit":
            indices.extend(["split", "alpha", "population"])
        if name.endswith("_reasons"):
            indices.extend(["stage", "initial_status"])
        if name == "masking":
            indices.append("split_label")
        if not indices:
            raise ValueError(name)

        def keyed(t):
            return t.set_index(indices, verify_integrity=True).sort_index().sort_index(axis=1)

        pd.testing.assert_frame_equal(
            keyed(ref), keyed(df), check_dtype=False, check_exact=False, atol=1e-6, rtol=0.0
        )
    print(name, len(df), "rows", "verified" if check else "written", flush=True)


def read(ds, pct=66, weights=False):
    folder = ROOT / "outputs" / (f"{ds}_{pct}" + ("_weights" if weights else ""))
    x = pd.read_csv(folder / "cases.csv.gz", float_precision="round_trip")
    arms = [FROZEN, TOP]
    if weights:
        import sensitivity

        arms += sensitivity.NAMES_W[1:]
    elif pct == 66:
        arms += A.P.ABLATIONS
    A.validate(x, arms)
    counts = (x.driver_id.nunique(), int(x.arm.eq(FROZEN).sum()))
    assert counts == ((103, 8466) if ds == "geolife" else (100, 5249))
    assert x.alpha.eq(pct).all()
    return x


def panel_name(ds):
    return "both" if ds == "geolife" else "chronological"


def retrieval(ds, x, tables):
    pair = x[x.arm.isin([TOP, FROZEN])]
    # Simulation release IDs 86--100 are the 15 designated test histories.
    sub = ~pair.driver_id.between(1, 13) if ds == "geolife" else pair.driver_id.between(86, 100)
    assert pair[sub].driver_id.nunique() == (90 if ds == "geolife" else 15)
    suffix = "_nondev" if ds == "geolife" else "_release_test"
    for label, part in (("", pair), (suffix, pair[sub])):
        stats = R.summaries(ds, part, R.Q)
        for key, z in zip(["metrics", "paired", "overlap"], stats):
            tables["retrieval_" + key].extend(z.assign(panel=z.panel + label).to_dict("records"))
        winners = part[part.arm == FROZEN].sort_values(KEY)
        panels = list(winners.groupby("split_label"))
        if ds == "geolife":
            panels.append(("both", winners))
        for name, y in panels:
            R.confidence(
                y,
                dict(dataset=ds, panel=name + label),
                tables["confidence_thresholds"],
                tables["confidence_matched"],
                tables["confidence_aurc"],
            )


def masking(ds, x, tables):
    for split, y in x[x.arm == FROZEN].groupby("split_label"):
        counts = y.groupby("driver_id").mask_checked.sum()
        assert counts.eq(1).all()
        tables["masking"].append(
            dict(
                dataset=ds,
                split_label=split,
                cases=len(y),
                users=len(counts),
                paired_mask_checks=int(counts.sum()),
                temporal_checks=len(y) if split == "chronological" else 0,
                affected=int(y.excluded.gt(0).sum()),
            )
        )


def soft_analysis(ds, x, tables):
    a, b = [
        x[x.arm == arm].set_index(KEY, verify_integrity=True).sort_index()
        for arm in (FROZEN, "no_soft")
    ]
    assert a.index.equals(b.index) and a.coverage.equals(b.coverage)
    assert a[["changed", "suffix_tie"]].isin([0, 1]).all().all()
    assert a.suffix_tie.le(a.changed).all()
    row = dict(
        dataset=ds,
        cases=len(a),
        changed=int(a.changed.sum()),
        same_suffix_ties=int(a.suffix_tie.sum()),
    )
    tables["winner_changes"].append(row)
    if ds != "simdrive100":
        return
    root = ROOT / "data/simdrive100"
    info = json.loads((root / "manifest.json").read_text())["evaluation_only"]
    path = root / info["file"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Invalid SimDrive-100 stop groups")
    stops = pd.read_csv(path)
    assert len(stops) == 20841 and not stops.isna().any().any()
    label = stops.set_index(["driver_id", "trip_id"], verify_integrity=True).stop_group.to_dict()

    def hits(frame, col):
        return (R.emit(frame) & frame[col].eq(1)).astype(int)

    delta = hits(a, "dest250") - hits(b, "dest250")
    losses = a.loc[delta == 1]
    correct = multiple = 0
    for (uid, tid, _, _), v in losses.iterrows():
        if v.source_trip >= 0:
            correct += int(label[uid, tid] == label[uid, int(v.source_trip)])
        if pd.notna(v.region_members):
            members = {label[uid, int(z)] for z in v.region_members.split(";")}
            multiple += int(len(members) > 1)
    assert np.isfinite(losses[["full_error", "reduced_error"]]).all().all()
    tables["stop_audit"].append(
        dict(
            dataset=ds,
            lost_250=len(losses),
            gained_250=int((delta == -1).sum()),
            net_losses=int(delta.sum()),
            net_losses_on_ties=int(delta[a.suffix_tie == 1].sum()),
            correct_simulated_stop=correct,
            multiple_stops_in_replacement=multiple,
            median_full_m=losses.full_error.median(),
            median_reduced_m=losses.reduced_error.median(),
            ead_gains_on_losses=int(((hits(b, "ead") > hits(a, "ead")) & (delta == 1)).sum()),
        )
    )


def variants(ds, x, tables, job):
    by = {
        (a, int(pct)): v.sort_values(KEY).reset_index(drop=True)
        for (a, pct), v in x.groupby(["arm", "alpha"])
    }
    anchor = by[FROZEN, 66]
    keys = KEY[:-1]
    cols = ["coverage", "ead", "dest250", "dest1km", "short1km", "route", "route9"]
    tag = dict(dataset=ds, panel=panel_name(ds))
    cutoff = int(R.emit(anchor).sum())
    for (arm, pct), v in by.items():
        assert anchor[keys].equals(v[keys])
        if job == "weights":
            if arm.startswith("q_"):
                np.testing.assert_array_equal(anchor[NAMES], v[NAMES])
            acc, auc = R.curve(v, "q")
            assert 0 < cutoff <= len(acc)
            tables["weights_matched"].append(
                dict(
                    dataset=ds,
                    arm=arm,
                    issued=cutoff,
                    ead=100 * acc[cutoff - 1, 0],
                    route=100 * acc[cutoff - 1, 3],
                    aurc_ead=auc[0],
                )
            )
        elif arm == FROZEN:
            tables[job + "_audit"].append(
                dict(
                    **tag,
                    pct=pct,
                    cases=len(v),
                    eligible=int(v.coverage.sum()),
                    time_corrections=int(v.excluded.gt(0).sum()),
                    at_end=int((~v.interior).sum()),
                    new=int(v.novel.sum()),
                )
            )
    for policy in ("admissible", "q048"):
        scores = {}
        for (arm, pct), v in by.items():
            active = v.coverage.eq(1) if policy == "admissible" or arm == TOP else R.emit(v)
            rows = []
            info = dict(dataset=ds, policy=policy, arm=arm, pct=pct)
            scores[arm, pct] = R.estimate(v, active, info, rows, cols)[["ead", "route"]]
            tables[job + "_metrics"].append(
                {k: rows[0][k] for k in [*info, "cases", "issued", *cols]}
            )
            if job == "ablation" and arm == FROZEN:
                tables["families"].append(
                    dict(
                        dataset=ds,
                        policy=policy,
                        **v.loc[active, "family"].value_counts().to_dict(),
                    )
                )

        def compare(left, right):
            label = dict(
                **tag,
                group="all",
                policy=policy,
                cases=len(anchor),
                left=left[0],
                left_pct=left[1],
                right=right[0],
                right_pct=right[1],
            )
            R.paired(scores[left], scores[right], label, tables[job + "_paired"])

        if job == "prefix":
            for p in (33, 50, 66, 80):
                compare((FROZEN, p), (TOP, p))
                if p != 66:
                    compare((FROZEN, p), (FROZEN, 66))
        else:
            for k in by:
                if k != (FROZEN, 66):
                    if job == "weights":
                        compare(k, (FROZEN, 66))
                    else:
                        compare((FROZEN, 66), k)
        if job == "ablation" and policy == "q048":
            focus = []
            for arm in [FROZEN, "no_soft"]:
                v = by[arm, 66]
                focus.append(R.estimate(v, R.emit(v), {}, [], ["dest250"]))
            R.paired(
                *focus,
                dict(**tag, policy=policy, left=FROZEN, right="no_soft"),
                tables["soft_dest250"],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--sensitivity", action="store_true", help="Include all prefix and weight runs"
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a normal interpreter without -O")
    tables = defaultdict(list)
    for ds in SOURCES:
        x = read(ds)
        retrieval(ds, x, tables)
        masking(ds, x, tables)
        soft_analysis(ds, x, tables)
        variants(ds, x, tables, "ablation")
        if args.sensitivity:
            base = x[x.arm.isin([TOP, FROZEN])]
            variants(ds, pd.concat([base, *[read(ds, n) for n in (33, 50, 80)]]), tables, "prefix")
            weights = read(ds, weights=True)
            variants(ds, weights[weights.arm != TOP], tables, "weights")
    for name, rows in tables.items():
        save(name, rows, args.check)


if __name__ == "__main__":
    main()
