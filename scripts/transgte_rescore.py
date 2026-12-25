"""Rescore TransGTE destination forecasts; never overwrite a training run.

This companion to neural_report exports anonymous seed-level means and checks
the original hit-then-average path. It reads no model checkpoints.
"""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer
import neural_score as score
import neural_report as report
from neural_grid import PRIVATE, SEEDS
from publication import read, REFERENCE, ROOT, INDEX


def rescore(panel, source, archived, aggregates, tables):
    x = pd.read_csv(PRIVATE / panel / "scores.csv.gz", float_precision="round_trip")
    keys = x[report.KEY[:2]].values
    assert not x.duplicated(report.KEY).any()
    paths = source / (panel.replace("simdrive100", "berlin") if archived else panel)
    predictions = []
    for seed in SEEDS:
        with np.load(
            paths / "seeds" / str(seed) / "predictions.npz", allow_pickle=False
        ) as z:
            np.testing.assert_array_equal(z["keys"], keys)
            predictions.append(z["author"].astype(float))
    pred = np.stack(predictions, axis=1)
    assert pred.shape == (len(x), len(SEEDS), 2) and np.isfinite(pred).all()
    hits = []
    for uid, tr, te, crs in score.cohort(panel):
        project = Transformer.from_crs(crs, 4326, always_xy=True)
        regions, _ = score.M.train_destination_clusters(tr, score.CFG, project)
        tf = Transformer.from_crs(4326, crs, always_xy=True)
        for t in te:
            j = len(hits)
            assert tuple(keys[j]) == (uid, t.trip_id)
            xy = np.column_stack(tf.transform(*pred[j].T))
            i = score.M.observed_index(t, 0.66)
            hits.append([score.outcome(t, i, regions, d) for d in xy])
    hits = np.asarray(hits)
    assert len(hits) == len(x)
    columns = [score.TG + "_" + c for c in score.DEST]
    if not archived:
        np.testing.assert_array_equal(hits.mean(axis=1), x[columns].values)
    x[columns] = hits.mean(axis=1)
    if panel.startswith("simdrive100"):
        x = report.histories(x, read("simdrive100"))
    report.city(panel, x, tables)
    for group, mask in [("all", x.index >= 0), ("known", ~x.novel), ("new", x.novel)]:
        for i, seed in enumerate(SEEDS):
            frame = pd.DataFrame(hits[:, i, :], columns=score.DEST)
            users = frame.loc[mask].groupby(x.driver_id[mask]).mean()
            aggregates.append(
                dict(
                    panel=panel,
                    group=group,
                    seed=seed,
                    users=len(users),
                    cases=int(mask.sum()),
                    **(100 * users.mean()).to_dict(),
                )
            )
    print(panel, len(x), "cases, five seeds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        help="Local original prediction tree (legacy Berlin panel name)",
    )
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Use a normal interpreter without -O")
    out = ROOT / "outputs" / ("archived_rescore" if args.archive else "tables/transgte")
    out.mkdir(exist_ok=True, parents=True)
    tables = defaultdict(list)
    rows = []
    for panel in score.PANELS[:3]:
        rescore(panel, args.archive or PRIVATE, args.archive is not None, rows, tables)
    pd.DataFrame(rows).to_csv(out / "seed_means.csv", index=False, float_format="%.12g")
    for name, records in tables.items():
        dest = out / (name + ".csv")
        pd.DataFrame(records).to_csv(dest, index=False, float_format="%.12g")
        if args.check:
            ref = pd.read_csv(REFERENCE / dest.name)
            keys = [c for c in INDEX if c in ref]

            def ordered(df):
                return df.set_index(keys, verify_integrity=True).sort_index()

            pd.testing.assert_frame_equal(
                ordered(pd.read_csv(dest)),
                ordered(ref),
                atol=1e-6,
                rtol=0,
                check_exact=False,
            )
            print("Verified", name, len(records))


if __name__ == "__main__":
    main()
