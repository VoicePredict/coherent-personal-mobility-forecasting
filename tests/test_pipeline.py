"""Regression tests for the publication code and the redistributable inputs."""

import hashlib
import json
from pathlib import Path
import sys
import unittest
from dataclasses import replace

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import forecasting as M
import motion_rank as P
import report
import run_motion as run
import sensitivity


def fixture():
    x = np.arange(60, dtype=float) * 20
    return M.Trip(
        "simdrive100", 1, "1", 42, x / 1e6 + 52, x / 1e6 + 13, x, x, x, pd.Timestamp("2026-01-05")
    )


def motion(score=0.6):
    v = np.array([0.0, 250.0])
    return M.Candidate(
        "motion",
        "motion",
        250.0,
        250.0,
        52.0,
        13.0,
        None,
        None,
        score,
        score,
        0.4,
        None,
        "personal_motion",
        route_x=v,
        route_y=v,
    )


class PublicationTests(unittest.TestCase):
    def test_release_manifest(self):
        base = ROOT / "data/simdrive100"
        parts = json.loads((base / "manifest.json").read_text())["parts"]
        self.assertEqual(len(parts), 10)
        self.assertEqual(sum(r["rows"] for r in parts), 15923895)
        self.assertEqual(sum(r["trips"] for r in parts), 20841)
        for part in parts:
            self.assertEqual(
                hashlib.sha256((base / part["file"]).read_bytes()).hexdigest(), part["sha256"]
            )

    def test_configuration(self):
        cfg = M.read_config(ROOT / "config/publication.json")
        self.assertEqual(
            cfg["data_selection"]["official_archive_sha256"],
            "1107c5ac064d0a23c8d021a8736a77e53abc75b227062e6260342c6a8d86bdb6",
        )
        self.assertEqual(cfg["experiment"]["observed_fraction"], 0.66)
        self.assertEqual(cfg["experiment"]["abstain_confidence_threshold"], 0.48)
        self.assertEqual(len(sensitivity.VAR), 49)
        for _, _, weights in sensitivity.VAR:
            self.assertAlmostEqual(sum(weights), 1.0)

    def test_mask(self):
        trip = fixture()
        i = M.observed_index(trip, 0.66)
        hidden = P.masked(trip, i)
        for name in ("lat", "lon", "x", "y", "t_s"):
            a, b = getattr(trip, name), getattr(hidden, name)
            np.testing.assert_array_equal(a[: i + 1], b[: i + 1])
            self.assertTrue((b[i:] == a[i]).all())
        self.assertNotEqual(trip.endpoint_xy, hidden.endpoint_xy)

    def test_guard(self):
        geom = dict(route_start_gap_m=1000.0, grid_reached_destination=0)
        y = replace(motion(), dest_x=750.0)
        self.assertTrue(P.eligible(y, geom))
        self.assertFalse(P.eligible(replace(y, dest_x=750.01), geom))
        self.assertFalse(P.eligible(replace(y, family=P.GRID), geom))
        for gap in (float("nan"), float("inf"), 1000.01, -1.0):
            self.assertFalse(P.eligible(y, dict(geom, route_start_gap_m=gap)))

    def test_retrieval_uses_original_order(self):
        a, b, c = object(), object(), object()
        chosen, rank, count = P.first_admissible(
            [a, b, c],
            [(np.nan, 0), (500, 0), (0, 0)],
            max_start_gap_m=1000.0,
            max_endpoint_gap_m=500.0,
        )
        self.assertIs(chosen, b)
        self.assertEqual((rank, count), (2, 2))

    def test_ranking_and_emission_are_separate(self):
        a, b = motion(0.8), replace(motion(0.6), confidence=0.9)
        self.assertIsNone(P.choose([]))
        result = P.choose([(a, a, 0.0), (b, b, 0.0)])
        self.assertIs(result[0], a)
        self.assertLess(result[1].confidence, 0.48)
        self.assertEqual(P.adjust(a, 350.0).confidence, a.confidence)
        self.assertLess(P.adjust(a, 350.0).route_score, a.route_score)

    def test_validation(self):
        row = dict(
            driver_id=1,
            trip_id=1,
            alpha=66,
            split_label="chronological",
            family="direct",
            gap_m=0.0,
            endpoint_m=0.0,
            s1=0.5,
            q=0.7,
            **dict.fromkeys(P.NAMES, 1.0),
        )
        arms = [P.FROZEN, P.TOP]
        z = pd.DataFrame([dict(row, arm=k) for k in arms])
        run.validate(z, arms)
        for bad in (
            z.iloc[:1],
            z.iloc[[0, 0]],
            z.assign(q=np.nan),
            z.assign(gap_m=np.inf),
            z.assign(endpoint_m=np.nan),
            z.assign(coverage=0.0),
        ):
            with self.assertRaises(ValueError):
                run.validate(bad, arms)

    def test_metrics_and_denominators(self):
        x = pd.DataFrame(dict(driver_id=[1, 1, 1, 2], coverage=[1, 1, 1, 1], ead=[1, 1, 1, 0]))
        rows = []
        report.estimate(x, [True, True, False, True], {}, rows, ["coverage", "ead"])
        self.assertAlmostEqual(rows[0]["ead"], 100 / 3)
        self.assertAlmostEqual(rows[0]["pooled_ead"], 50.0)
        self.assertAlmostEqual(rows[0]["accepted_pooled_ead"], 200 / 3)

    def test_reference_totals(self):
        m = pd.read_csv(ROOT / "results/reference/retrieval_metrics.csv")
        main = m[
            (m.policy == "q048") & (m.arm == P.FROZEN) & (m.scope == "all") & (m.group == "all")
        ]
        for ds, panel, n, k, ead in [
            ("geolife", "both", 8466, 7017, 56.99),
            ("simdrive100", "chronological", 5249, 5230, 81.86),
        ]:
            row = main[(main.dataset == ds) & (main.panel == panel)]
            self.assertEqual(len(row), 1)
            rec = row.iloc[0]
            self.assertEqual((rec.cases, rec.issued), (n, k))
            self.assertEqual(round(rec.ead, 2), ead)
            self.assertAlmostEqual(rec.pooled_ead, rec.accepted_pooled_ead * k / n, places=6)


if __name__ == "__main__":
    unittest.main()
