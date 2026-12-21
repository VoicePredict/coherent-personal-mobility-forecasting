"""Regression tests for the publication code and the redistributable inputs."""

import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from collections import defaultdict
from dataclasses import replace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import forecasting as M
import motion_rank as P
import report
import run_motion as run
import sensitivity
from neural_data import prefix
from neural_score import medoid, shared_endpoints
import neural_report
import corridor

ROOT = Path(__file__).resolve().parents[1]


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
    def test_evaluation_only_labels(self):
        root = ROOT / "data/simdrive100"
        info = json.loads((root / "manifest.json").read_text())["evaluation_only"]
        path = root / info["file"]
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), info["sha256"])
        frame = pd.read_csv(path)
        self.assertEqual(list(frame), ["driver_id", "trip_id", "stop_group"])
        self.assertEqual(len(frame), info["rows"])
        self.assertFalse(frame.duplicated(["driver_id", "trip_id"]).any())
        self.assertEqual(frame.driver_id.nunique(), 100)
        self.assertTrue(frame.stop_group.gt(0).all())

    def test_audit_rejects_changed_forecasts(self):
        y = motion()
        original = {"selected": (y, y, 0.0)}
        run.check_mask(original, original)
        for altered in [
            None,
            (y, replace(y, confidence=0.1), 0.0),
            (replace(y, dest_score=0.5), y, 0.0),
        ]:
            with self.assertRaises(ValueError):
                run.check_mask({"selected": altered}, original)

    def test_neural_inputs(self):
        t = fixture()
        t = replace(t, lon=t.lon + 0.4, lat=t.lat + 0.5)
        j, g = prefix(t, False, "simdrive100")
        self.assertNotIn("target", j)
        self.assertNotIn("dest", g)
        i = M.observed_index(t, 0.66)
        self.assertEqual(j["prefix"], i + 1)
        mask_j, mask_g = prefix(P.masked(t, i), False, "simdrive100")
        np.testing.assert_array_equal(j["local_seq"], mask_j["local_seq"])
        np.testing.assert_array_equal(g["ids"], mask_g["ids"])
        self.assertEqual(prefix(t, True, "simdrive100")[0]["target"].shape, (10, 2))

    def test_joint_medoid(self):
        x = np.zeros((5, 1, 10, 2))
        x[:, 0, -1, 0] = [0.0, 100.0, 1.0, 3.0, 5.0]
        np.testing.assert_array_equal(medoid(x), x[3])
        x[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            medoid(x)

    def test_paired_neural_report_counts_abstention_as_zero(self):
        x = pd.DataFrame(
            dict(
                driver_id=[1, 1, 2, 2],
                issued=[1, 0, 0, 1],
                novel=[False, True, False, True],
                interior=[True, False, False, True],
                split_label=["chronological", "random_seed13"] * 2,
            )
        )
        for col in neural_report.NAMES:
            x["motion_rank_" + col] = x.issued.astype(float)
            x["Joint_Transformer_" + col] = 1.0
        tables = defaultdict(list)
        neural_report.joint(x, tables)
        perf = tables["geolife_joint_metrics"][0]
        self.assertEqual((perf["cases"], perf["issued"], perf["ead"]), (4, 4, 100.0))
        self.assertEqual(tables["geolife_joint_paired"][0]["delta_pp"], -50.0)

    def test_other_history_only(self):
        x = pd.DataFrame(dict(driver_id=[1, 2], tx=[0.0, 0.0], ty=[0.0, 0.0], novel=[True, True]))
        source = pd.DataFrame(
            dict(uid=[1, 1, 2, 2], lon=[0.0, 0.0, 1.0, 1.0], lat=[0.0, 0.0, 1.0, 1.0])
        )
        z = shared_endpoints(x, source, {1: 3857, 2: 3857})
        self.assertEqual(z.shared.tolist(), [False, True])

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

    def test_adjacency_before_normalization(self):
        cfg = M.read_config(ROOT / "config/publication.json")
        a = replace(fixture(), x=np.array([0, 350, 0, 1050]), y=np.array([0, 350, 0, 0]))
        spec = replace(M.dataset_specs(cfg)[0], epsg=32633)
        grid = M.build_grid_model(
            spec=spec,
            driver_id=1,
            driver_name="1",
            split_label="chronological",
            train_trips=[a],
            config=cfg,
        )
        self.assertEqual(grid.transition_counts, {"0:0": {"1:1": 1}, "1:1": {"0:0": 1}})
        self.assertEqual(grid.destination_counts, {"3:0": 1})
        self.assertEqual(M.transition_probabilities(grid, "0:0")[0][1], 1.0)

    def test_grid_refinement_preserves_destination_and_evidence(self):
        trip = P.masked(fixture(), 5)
        y = replace(
            motion(),
            family="grid_transition",
            route_x=np.array([175.0, 525.0]),
            route_y=np.array([175.0, 175.0]),
            dest_x=525.0,
            dest_y=175.0,
        )
        item = (y, y, 106.0)
        road = np.array([[100.0, 100.0], [510.0, 165.0]])
        with (
            patch.object(corridor.N, "network", return_value=None),
            patch.object(corridor, "convert") as solve,
        ):
            solve.return_value = ("fallback", None, 0.0, 0.0, "budget")
            self.assertIs(corridor.refine(item, trip, 5, None, None)[0], item)
            solve.return_value = ("standard", road, 0.0, 18.0, "road")
            refined, info = corridor.refine(
                item, trip, 5, 32633, M.Transformer.from_crs(32633, 4326, always_xy=True)
            )
            self.assertEqual(info["kind"], "standard")
            self.assertIs(refined[1], y)
            self.assertEqual(refined[2], 0.0)
            self.assertEqual((refined[0].dest_x, refined[0].dest_y), (525.0, 175.0))
            self.assertEqual((refined[0].lookahead_x, refined[0].lookahead_y), (510.0, 165.0))

    def test_road_reference_files(self):
        root = ROOT / "results/reference"
        hashes = (root / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(hashes), 40)
        for line in hashes:
            digest, name = line.split()
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), digest, name)
        for ds, counts in [("geolife", (1377, 1179, 198)), ("simdrive100", (288, 273, 15))]:
            x = pd.read_csv(root / f"adjacent_{ds}_usage.csv")
            a = x[
                x.policy.eq("q048") & x.panel.eq("both" if ds == "geolife" else "chronological")
            ].iloc[0]
            self.assertEqual((a.multi, a.road, a.fallback), counts)
            self.assertEqual(a.road, a.standard + a.flexible)
            self.assertEqual(a.grid, a.single + a.road + a.fallback)

    def test_reference_totals(self):
        m = pd.read_csv(ROOT / "results/reference/retrieval_metrics.csv")
        main = m[
            (m.policy == "q048") & (m.arm == P.FROZEN) & (m.scope == "all") & (m.group == "all")
        ]
        for ds, panel, n, k, ead in [
            ("geolife", "both", 8466, 7012, 56.87),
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
