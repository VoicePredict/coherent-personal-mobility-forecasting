"""Numerical regression checks for the paper and supplementary tables."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import supplement
import verify_release as audit
from endpoint_errors import median_interval


class Supplement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = supplement.build(audit.REF)

    def test_release(self):
        manifest = audit.manifest()
        self.assertEqual(len(manifest), 58)
        for name in manifest:
            audit.keyed(audit.REF / name)
        audit.check_seeds(
            audit.REF / "transgte/seed_means.csv", audit.REF / "city_metrics.csv"
        )
        for name, frame in self.tables.items():
            published = pd.read_csv(audit.ROOT / "results/supplement" / (name + ".csv"))
            pd.testing.assert_frame_equal(
                audit.ordered(published, name),
                audit.ordered(frame, name),
                check_dtype=False,
                check_exact=False,
                atol=1e-6,
                rtol=0,
            )

    def test_invalid_totals_and_duplicates_are_rejected(self):
        # A duplicate key must never be treated as an additional independent observation.
        x = self.tables["S1_scores"]
        with self.assertRaises(ValueError):
            audit.ordered(pd.concat([x, x.iloc[:1]]), "S1_scores")
        paired = pd.read_csv(audit.REF / "mopsi/joint_contrasts.csv")
        scores = pd.read_csv(audit.REF / "mopsi/joint_performance.csv")
        scores.loc[0, "ead"] = np.nan
        with self.assertRaises(ValueError):
            supplement.contrast(
                scores, paired, ["panel", "group", "scope"], "selective", "joint"
            )

    def test_s1(self):
        frame = self.tables["S1_mopsi"]
        self.assertEqual(len(frame), 45)
        for split, n, u, delta, low, high in [
            ("chronological", 839, 29, 4.34, -5.94, 12.70),
            ("both", 1800, 31, 4.93, 0.59, 9.39),
        ]:
            row = frame.query(
                "panel==@split and group=='known' and metric=='route'"
            ).iloc[0]
            self.assertEqual((row.cases, row.users), (n, u))
            self.assertEqual(
                [round(x, 2) for x in (row.delta_pp, row.lo95, row.hi95)],
                [delta, low, high],
            )

    def test_s2(self):
        errors = self.tables["S2_endpoint_errors"]
        common = (
            errors.query("group=='known'")
            .set_index("dataset")
            .loc[["geolife", "simdrive100", "mopsi"]]
        )
        self.assertEqual(common.common.tolist(), [5935, 4839, 1677])
        self.assertEqual(common.lower_users.tolist(), [96, 100, 27])
        self.assertEqual(common.common_users.tolist(), [103, 100, 31])
        self.assertEqual(common.near_training_1m.tolist(), [611, 4365, 85])
        cols = [
            "selective_median_m",
            "joint_median_m",
            "reduction_m",
            "lo95_m",
            "hi95_m",
            "selective_p90_m",
            "joint_p90_m",
        ]
        np.testing.assert_array_equal(
            common[cols].round().values,
            [
                [130, 486, 356, 287, 460, 3559, 3073],
                [3, 200, 197, 186, 204, 784, 673],
                [89, 434, 345, 240, 518, 1618, 1603],
            ],
        )
        np.testing.assert_array_equal(
            common[["selective_100m_pct", "joint_100m_pct"]].round(2).values,
            [[43.13, 10.08], [75.02, 23.58], [52.71, 9.42]],
        )
        restricted = errors.query("group=='known_in_region_r200'")
        self.assertEqual(restricted.common.tolist(), [2499, 2832, 717])

    def test_paired_median(self):
        # The estimand is a difference of two medians, not a median of differences.
        x = pd.DataFrame(
            {
                "driver_id": [1, 1, 1],
                "selective": [1.0, 3.0, 15.0],
                "joint": [20.0, 2.0, 11.0],
            }
        )
        np.testing.assert_array_equal(median_interval(x, 10), [8, 8])

    def test_s3(self):
        returns = self.tables["S3A_returns"].set_index("group")
        x = returns.loc["no_returns_known"]
        self.assertEqual((x.users, x.cases, round(x.delta_pp, 2)), (30, 1243, 21.06))
        control = (
            self.tables["S3B_retrieval"]
            .query("dataset=='simdrive100' and scope=='common' and metric=='ead'")
            .iloc[0]
        )
        self.assertEqual(
            [round(x, 2) for x in (control.delta_pp, control.lo95, control.hi95)],
            [-0.06, -0.54, 0.41],
        )
        op = self.tables["S3C_threshold"]
        self.assertTrue((op.cases == op.no_candidate + op.filtered + op.issued).all())
        self.assertTrue((op.issued == op.retained + op.residual_errors).all())
        self.assertTrue((op.errors == op.withheld + op.residual_errors).all())
        self.assertEqual(
            op.query("panel=='both'").residual_errors.tolist(), [2024, 664]
        )
        self.assertEqual(
            op.query("panel=='both'").residual_error_pct.round(1).tolist(), [28.9, 28.0]
        )
        common = self.tables["S3C_overlap"]
        self.assertTrue(
            (
                common.cases
                == common.both
                + common.only_motion_rank
                + common.only_top15
                + common.neither
            ).all()
        )

    def test_s4(self):
        ranges = self.tables["S4_ranges"]
        self.assertEqual(
            ranges.query("block!='q_both'").groupby("dataset").variants.sum().tolist(),
            [48, 48],
        )
        self.assertEqual(
            ranges.query("block=='S'").ead_min.round(2).tolist(), [-1.87, -1.63]
        )
        np.testing.assert_array_equal(
            self.tables["S4_matched"][["ead_min", "ead_max"]].round(2).values,
            [[71.08, 71.22], [82.41, 82.41]],
        )


if __name__ == "__main__":
    unittest.main()
