"""Run the personal forecast and its matched retrieval control."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from itertools import islice
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
from pyproj import Transformer

import forecasting as M
import inputs
import corridor
import motion_rank as P
from motion_rank import FROZEN, TOP, NAMES

ROOT = M.ROOT
KEY = ["driver_id", "trip_id", "split_label", "alpha"]


def stats(r):
    if not r.emitted:
        return np.zeros(len(NAMES))
    d, h = r.destination_error_m, r.lookahead_error_m
    assert np.isfinite([d, h]).all() and min(d, h) >= 0
    assert (d <= 1000) == r.dest_within_1000m and (h <= 1000) == r.la_within_1000m
    route9 = (10 * r.route_step_accuracy - int(r.gap_m <= 350.0)) / 9.0
    assert -1.0e-10 <= route9 <= 1.0 + 1.0e-10
    return np.array(
        [
            1.0,
            r.product_success,
            d <= 250,
            d <= 500,
            d <= 1000,
            h <= 250,
            h <= 500,
            h <= 1000,
            r.route_step_accuracy,
            np.clip(route9, 0, 1),
        ]
    )


def evaluate(item, t, i, tr, nte, regions, split, cfg):
    if item is None:
        return np.zeros(len(NAMES))
    y, _, d = item
    assert 0 <= d <= 1000 and 0 <= M.candidate_conflict_m(y) <= 500
    result = M.evaluate_candidate(
        dataset=t.dataset,
        dataset_label=t.dataset,
        driver_id=t.driver_id,
        driver_name=t.driver_name,
        split_label=split,
        method=FROZEN,
        test_trip=t,
        prefix_idx=i,
        candidate=y,
        emitted=True,
        train_count=len(tr),
        test_count=nte,
        analogues=[],
        clusters=regions,
        config=cfg,
    )
    return stats(SimpleNamespace(**result, gap_m=d))


def route_id(y):
    # Personal suffix references are canonical; a grid path is deterministic
    # for the same query, grid endpoint and fixed beam settings.
    if y is None:
        return ("missing",)
    return (y.family, y.dest_x, y.dest_y, None if y.route_trip is None else y.route_trip.trip_id)


def check_mask(masked, original):
    """Audit the first test query in each personal split. Never replace a decision."""
    if masked.keys() != original.keys():
        raise ValueError("Masking changed the set of methods")
    for arm, choice in masked.items():
        other = original[arm]
        if (choice is None) != (other is None):
            raise ValueError(f"{arm}: masking changed availability")
        if choice is None:
            continue
        left, right = choice[0], other[0]
        if (
            route_id(left) != route_id(right)
            or left.route_index != right.route_index
            or choice[1].confidence != other[1].confidence
            or left.dest_score != right.dest_score
            or left.route_score != right.route_score
        ):
            raise ValueError(f"{arm}: masking changed selection or evidence")
        for field in ("route_x", "route_y", "lookahead_x", "lookahead_y"):
            np.testing.assert_equal(getattr(left, field), getattr(right, field))


def soft_diagnostic(choices, trip, regions):
    """Post-selection audit only. Store private keys for a later join, never stop labels."""
    a, b = choices[FROZEN], choices["no_soft"]
    if (a is None) != (b is None):
        raise ValueError("A score change cannot affect geometric admissibility")
    if a is None:
        return dict(changed=0, suffix_tie=0)
    y, z = a[0], b[0]
    changed = route_id(y) != route_id(z)
    same = y.route_trip is not None and y.route_trip is z.route_trip
    tied = 0.50 * y.dest_score + 0.35 * y.route_score == 0.50 * z.dest_score + 0.35 * z.route_score
    out = dict(changed=int(changed), suffix_tie=int(changed and same and tied))
    if trip.dataset == "simdrive100":
        members = next((c.train_trip_ids for c in regions if c.cluster_id == z.cluster_id), ())
        out.update(
            full_error=M.euclid(*trip.endpoint_xy, y.dest_x, y.dest_y),
            reduced_error=M.euclid(*trip.endpoint_xy, z.dest_x, z.dest_y),
            source_trip=y.route_trip.trip_id if y.route_trip is not None else -1,
            region_members=";".join(map(str, sorted(members))),
        )
    return out


def structures(trips, tr, uid, label, cfg):
    crs = M.train_centered_aeqd_crs(tr)[0]
    M.reproject_trips(trips, crs)
    project = Transformer.from_crs(crs, 4326, always_xy=True)
    spec = replace(M.dataset_specs(cfg)[0], name=tr[0].dataset, epsg=crs)
    regs, labels = M.train_destination_clusters(tr, cfg, project)
    grid = M.build_grid_model(
        spec=spec,
        driver_id=uid,
        driver_name=str(uid),
        split_label=label,
        train_trips=tr,
        config=cfg,
    )
    frac = cfg["experiment"]["observed_fraction"]
    lib = P.motion_fit(tr, frac)
    suffix = {p.trip_id: P.samples(p, M.observed_index(p, frac), False) for p in tr}
    return crs, regs, labels, grid, project, lib, suffix


def worker(args, diagnostics=None):
    uid, trips, cfg, abl, weights = args
    if weights:
        import sensitivity
    exp = cfg["experiment"]
    frac = exp["observed_fraction"]
    rows = []
    for split in exp["splits"]:
        label = split["label"]
        if trips[0].dataset == "simdrive100" and label != "chronological":
            continue
        train, test = M.split_driver_trips(
            trips, label, split["mode"], exp["train_fraction"], split["seed"]
        )
        assert len({a.trip_id for a in train + test}) == len(trips)
        base = structures(trips, train, uid, label, cfg)
        if weights:
            pieces = sensitivity.training_q(train, base[5])
        ends = [a.start_time + pd.Timedelta(seconds=a.t_s[-1]) for a in train]
        for j, t in enumerate(test):
            i = M.observed_index(t, frac)
            until = t.start_time + pd.Timedelta(seconds=t.t_s[i])
            tr = train
            if label == "chronological" and max(ends) > until:
                tr = [a for a, end in zip(train, ends) if end <= until]
                assert len(tr) >= 2
            crs, regs, labels, grid, project, lib, suffix = (
                base if tr is train else structures(trips, tr, uid, label, cfg)
            )
            choices, order = P.decisions(
                P.masked(t, i), i, tr, regs, labels, grid, cfg, suffix, lib, project, abl
            )
            if j == 0:
                original, _ = P.decisions(
                    t, i, tr, regs, labels, grid, cfg, suffix, lib, project, abl
                )
                check_mask(choices, original)
            if weights:
                refs = pieces if tr is train else sensitivity.training_q(tr, lib)
                choices.update(
                    sensitivity.sweep(
                        P.masked(t, i),
                        i,
                        tr,
                        regs,
                        labels,
                        grid,
                        cfg,
                        suffix,
                        lib,
                        project,
                        refs,
                        order,
                        choices[FROZEN],
                    )
                )
            # Decode every distinct grid winner before looking at the suffix.
            prefix = P.masked(t, i)
            decoded = {}
            for choice in choices.values():
                key = route_id(choice[0] if choice else None)
                if key not in decoded:
                    decoded[key] = corridor.refine(choice, prefix, i, crs, project)
            controls = abl and frac == 0.66 and not weights
            if controls:
                import road_report

                plain, other = corridor.refine(choices[FROZEN], prefix, i, crs, project, plain=True)
            # Ground truth enters only after every arm has selected a candidate.
            meta = dict(
                driver_id=uid,
                trip_id=t.trip_id,
                split_label=label,
                alpha=round(100 * frac),
                s1=order[0].score,
                excluded=len(train) - len(tr),
                interior=t.t_s[i] + 300.0 < t.t_s[-1],
                novel=min(M.euclid(*a.endpoint_xy, *t.endpoint_xy) for a in tr) > 200.0,
            )
            if diagnostics is not None:
                meta.update(diagnostics(t, i, regs))
            cache = {}
            audit = soft_diagnostic(choices, t, regs) if abl else {}
            for name, item in choices.items():
                y = item[0] if item else None
                ident = route_id(y)
                refined, info = decoded[ident]
                if ident not in cache:
                    cache[ident] = evaluate(refined, t, i, tr, len(test), regs, label, cfg)
                if controls and name == FROZEN:
                    audit.update(
                        road_report.audit(item, refined, plain, info, other, t, i, cache[ident])
                    )
                rows.append(
                    dict(
                        **meta,
                        **(audit if name == FROZEN else {}),
                        mask_checked=int(j == 0),
                        arm=name,
                        family=P.family(y),
                        geometry=info.get("kind", "none"),
                        grid_steps=info.get("steps", 0),
                        grid_max_m=info.get("max_step", 0.0),
                        q=item[1].confidence if item else 0.0,
                        gap_m=refined[2] if item else 0.0,
                        endpoint_m=M.candidate_conflict_m(refined[0]) if y else 0.0,
                        **dict(zip(NAMES, cache[ident])),
                    )
                )
            if tr is not train:
                M.reproject_trips(trips, base[0])
    return pd.DataFrame(rows)


def validate(z, arms):
    if (
        z[KEY].isna().any().any()
        or set(z.arm) != set(arms)
        or z.duplicated(KEY + ["arm"]).any()
        or not z.groupby(KEY).size().eq(len(arms)).all()
    ):
        raise ValueError("Incomplete or duplicate case-by-arm panel")
    cols = NAMES + ["q", "s1"]
    if (
        not np.isfinite(z[cols + ["gap_m", "endpoint_m"]]).all().all()
        or not z[cols].ge(-1.0e-10).all().all()
        or not z[cols].le(1.0 + 1.0e-10).all().all()
        or not z.gap_m.between(0, 1000).all()
        or not z.endpoint_m.between(0, 500).all()
        or not z.coverage.isin([0, 1]).all()
        or not z.coverage.eq(1).equals(z.family.ne("missing"))
        or not z[z.coverage == 0][NAMES].eq(0.0).all().all()
    ):
        raise ValueError("Invalid prediction geometry, emission or score")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["simdrive100", "geolife"])
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit-users", type=int)
    parser.add_argument("--prefix", type=int, default=66, choices=[33, 50, 66, 80])
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--geolife-source", help="Verified source CSV.gz from prepare_geolife.py")
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    if args.weights and (args.ablations or args.prefix != 66):
        parser.error("--weights requires a separate run at 66%")
    if not __debug__ or args.workers < 1 or (args.limit_users is not None and args.limit_users < 1):
        parser.error("Use positive counts and run without -O")
    from prepare_roads import verified

    verified(args.dataset)
    cfg = M.read_config(ROOT / "config/publication.json")
    cfg["experiment"]["observed_fraction"] = args.prefix / 100.0
    if args.dataset == "simdrive100":
        folder = ROOT / cfg["simdrive"]["directory"]
        people = inputs.simdrive_people(
            folder, json.loads((folder / "manifest.json").read_text())["parts"]
        )
    else:
        if args.geolife_source:
            cfg["datasets"][0]["path"] = args.geolife_source
        people = inputs.geolife_people(cfg)
    tasks = (
        (uid, trips, cfg, args.ablations, args.weights)
        for uid, trips in islice(people, args.limit_users)
    )
    frames = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, z in enumerate(pool.map(worker, tasks), 1):
            frames.append(z)
            if i % 10 == 0:
                print(f"{i} histories processed", flush=True)
    data = pd.concat(frames, ignore_index=True)
    arms = [FROZEN, TOP] + (P.ABLATIONS if args.ablations else [])
    if args.weights:
        import sensitivity

        arms += sensitivity.NAMES_W[1:]
    validate(data, arms)
    subset = "_sample" if args.limit_users else ""
    if not subset:
        expected = (100, 5249) if args.dataset == "simdrive100" else (103, 8466)
        if (data.driver_id.nunique(), len(data[data.arm == FROZEN])) != expected:
            raise ValueError("Unexpected cohort size")
    if args.weights:
        subset += "_weights"
    folder = ROOT / "outputs" / f"{args.dataset}_{args.prefix}{subset}"
    folder.mkdir(parents=True, exist_ok=True)
    data.to_csv(folder / "cases.csv.gz", index=False)
    print(folder.relative_to(ROOT), len(data), "case-by-arm records", flush=True)


if __name__ == "__main__":
    main()
