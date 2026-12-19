"""Aggregate matched predictions and compute user-clustered paired intervals."""

from functools import lru_cache
import argparse

import numpy as np
import pandas as pd

from run_motion import ROOT, KEY, NAMES, TOP, FROZEN, validate, P, M


@lru_cache(maxsize=6)
def draws(n):
    index = np.random.default_rng(20261020).integers(0, n, size=(10000, n))
    weights = np.zeros_like(index, dtype=float)
    np.add.at(weights, (np.arange(10000)[:, None], index), 1.0)
    return weights / n


def estimate(x, active, tag, rows, cols=NAMES):
    ok = np.asarray(active, dtype=bool)
    assert not (ok & ~x.coverage.eq(1).to_numpy()).any()
    scores = x[cols].values.astype(float)
    assert np.isfinite(scores).all() and scores.min() >= -1.0e-10 and scores.max() <= 1.0 + 1.0e-10
    masked = np.where(ok[:, None], scores, 0.0) * 100
    users = pd.DataFrame(masked, columns=cols).groupby(x.driver_id.to_numpy()).mean()
    result = dict(
        **tag, cases=len(x), users=len(users), issued=int(ok.sum()), **users.mean().to_dict()
    )
    for name, value in zip(cols, masked.mean(axis=0)):
        result["pooled_" + name] = value
        if name != "coverage":
            result["accepted_pooled_" + name] = value * len(x) / ok.sum() if ok.any() else np.nan
    rows.append(result)
    return users


def paired(a, b, tag, rows):
    assert a.index.equals(b.index) and a.columns.equals(b.columns)
    delta = a - b
    assert np.isfinite(delta).all().all()
    lo, hi = np.quantile(
        np.einsum("ij,jk->ik", draws(len(a)), delta.values), [0.025, 0.975], axis=0
    )
    for metric, mean, lower, upper in zip(delta.columns, delta.mean(), lo, hi):
        rows.append(dict(**tag, users=len(a), metric=metric, delta_pp=mean, lo95=lower, hi95=upper))


COLS = ["coverage", "ead", "dest1km", "short1km", "route", "route9"]
Q = M.read_config(ROOT / "config/publication.json")["experiment"]["abstain_confidence_threshold"]


def curve(v, key):
    # Average the errors within each block of ties before integrating.
    p = v[v.coverage == 1].sort_values(key, ascending=False)
    assert np.isfinite(p[key]).all()
    hits = p.groupby(key, sort=False)[COLS[1:]].transform("mean").values
    acc = hits.cumsum(axis=0) / np.arange(1, len(hits) + 1)[:, None]
    return acc, 1 - acc.mean(axis=0)


def emit(x):
    return x.coverage.eq(1) & x.q.ge(Q)


def confidence(m, tag, points, budget, auc):
    counts = set()
    for th in [
        0,
        0.2,
        0.3,
        0.4,
        0.45,
        Q,
        0.5,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        1.0,
    ]:
        keep = m.coverage.eq(1) & m.q.ge(th)
        estimate(m, keep, dict(**tag, threshold=th), points)
        counts.add(int(keep.sum()))
    anchor = int(emit(m).sum())
    for key in ["q", "s1"]:
        acc, area = curve(m, key)
        auc.append(
            dict(**tag, score=key, cases=len(m), feasible=len(acc), **dict(zip(COLS[1:], area)))
        )
        for n in sorted(counts | {round(k * len(m) / 100) for k in range(1, 101)}):
            if 0 < n <= len(acc):
                budget.append(
                    dict(
                        **tag,
                        score=key,
                        cases=len(m),
                        issued=n,
                        at_q048=int(n == anchor),
                        coverage=100 * n / len(m),
                        **dict(zip(COLS[1:], 100 * acc[n - 1])),
                    )
                )


def summaries(ds, data, threshold):
    metrics, contrasts, overlaps = [], [], []
    panels = list(data.groupby("split_label"))
    if ds == "geolife":
        panels.insert(0, ("both", data))
    for panel, part in panels:
        for group, mask in (
            ("all", part.arm.notna()),
            ("known", ~part.novel),
            ("new", part.novel),
            ("interior", part.interior),
        ):
            arms = {
                k: v.sort_values(KEY).reset_index(drop=True) for k, v in part[mask].groupby("arm")
            }
            for policy in ("admissible", "q048"):
                active = {
                    k: x.coverage.eq(1)
                    & ((policy == "admissible") | (k == TOP) | x.q.ge(threshold))
                    for k, x in arms.items()
                }
                left, right = active[FROZEN], active[TOP]
                tag = dict(dataset=ds, panel=panel, group=group, policy=policy)
                overlaps.append(
                    dict(
                        **tag,
                        cases=len(left),
                        both=(left & right).sum(),
                        only_motion_rank=(left & ~right).sum(),
                        only_top15=(right & ~left).sum(),
                        neither=(~left & ~right).sum(),
                    )
                )
                for scope in ("all", "common"):
                    keep = left & right if scope == "common" else left.notna()
                    if not keep.any():
                        continue
                    estimates = {}
                    for arm, x in arms.items():
                        if arm not in (FROZEN, TOP) and (scope != "all" or group != "all"):
                            continue
                        if not x[KEY].equals(arms[FROZEN][KEY]):
                            raise ValueError("Unmatched cases")
                        estimates[arm] = estimate(
                            x[keep], active[arm][keep], dict(**tag, scope=scope, arm=arm), metrics
                        )
                    for arm, b in estimates.items():
                        if arm != FROZEN:
                            paired(
                                estimates[FROZEN],
                                b,
                                dict(**tag, scope=scope, left=FROZEN, right=arm, cases=keep.sum()),
                                contrasts,
                            )
    return tuple(map(pd.DataFrame, (metrics, contrasts, overlaps)))


def check_reference(dataset, metrics, contrasts, overlaps):
    """Compare every full-cohort retrieval row, including disaggregated strata."""
    root = ROOT / "results/reference"
    base = ["dataset", "panel", "group", "policy"]
    for name, actual, keys in (
        ("metrics", metrics, base + ["scope", "arm"]),
        ("paired", contrasts, base + ["scope", "left", "right", "metric"]),
        ("overlap", overlaps, base),
    ):
        ref = pd.read_csv(root / f"retrieval_{name}.csv")
        ref = ref[
            (ref.dataset == dataset) & ref.panel.isin(["both", "chronological", "random_seed13"])
        ]
        expected = ref.set_index(keys, verify_integrity=True).sort_index()
        current = actual.set_index(keys, verify_integrity=True).loc[
            expected.index, expected.columns
        ]
        for col in expected:
            equal = np.isclose(current[col], expected[col], rtol=0.0, atol=1.0e-6, equal_nan=True)
            if not equal.all():
                row = expected.index[np.flatnonzero(~equal)[0]]
                raise ValueError(
                    f"{name}/{col} at {row}: {current.at[row, col]} vs {expected.at[row, col]}. "
                    "Check input, environment and boundary precision (scripts/README.md)."
                )
        print(f"{name}: {len(current)} reference rows verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["geolife", "simdrive100"])
    parser.add_argument("--prefix", type=int, choices=[33, 50, 66, 80], default=66)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--ablations", action="store_true")
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    folder = ROOT / "outputs" / f"{args.dataset}_{args.prefix}"
    if args.weights:
        if args.prefix != 66 or args.ablations:
            parser.error("--weights requires a separate run at 66%")
        folder = folder.with_name(folder.name + "_weights")
    z = pd.read_csv(folder / "cases.csv.gz", float_precision="round_trip")
    arms = [FROZEN, TOP] + (P.ABLATIONS if args.ablations else [])
    if args.weights:
        import sensitivity

        arms += sensitivity.NAMES_W[1:]
    validate(z, arms)
    threshold = Q
    points, budget, auc = [], [], []
    primary = z[z.arm == FROZEN].sort_values(KEY)
    panels = list(primary.groupby("split_label"))
    if args.dataset == "geolife":
        panels.insert(0, ("both", primary))
    for panel, y in panels:
        confidence(y, dict(dataset=args.dataset, panel=panel), points, budget, auc)
    for name, rows in (("thresholds", points), ("matched", budget), ("aurc", auc)):
        pd.DataFrame(rows).to_csv(
            folder / f"confidence_{name}.csv", index=False, float_format="%.10g"
        )
    if args.weights:
        matched = []
        size = int(emit(primary).sum())
        for arm, v in z[z.arm != TOP].groupby("arm"):
            acc, area = curve(v, "q")
            if size > len(acc):
                raise ValueError("Target coverage not attainable")
            matched.append(
                dict(
                    dataset=args.dataset,
                    arm=arm,
                    issued=size,
                    ead=100 * acc[size - 1, 0],
                    route=100 * acc[size - 1, 3],
                    aurc_ead=area[0],
                )
            )
        pd.DataFrame(matched).to_csv(folder / "weights_matched.csv", index=False)
    summaries_out = summaries(args.dataset, z, threshold)
    for name, df in zip(("metrics", "paired", "overlap"), summaries_out):
        df.to_csv(folder / f"{name}.csv", index=False, float_format="%.10g")
    primary = "both" if args.dataset == "geolife" else "chronological"
    m = summaries_out[0]
    print(
        m[(m.panel == primary) & (m.scope == "all") & (m.group == "all") & (m.policy == "q048")][
            ["arm", "cases", "issued", "coverage", "ead", "dest250", "dest1km", "short1km", "route"]
        ].to_string(index=False)
    )
    if args.check:
        if args.prefix != 66:
            parser.error("--check applies to the 66% reference only")
        check_reference(args.dataset, *summaries_out)


if __name__ == "__main__":
    main()
