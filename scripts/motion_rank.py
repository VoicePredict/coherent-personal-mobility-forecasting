"""Frozen motion_rank selection. Only observed coordinates and training records are used."""

from __future__ import annotations

from dataclasses import replace
from typing import Any
import math
import numpy as np

import forecasting as M
import geometry_guard as guard
import kinematic as kin
from kinematic import propose

SIGMA = 350.0
GRID = "grid_transition"
FROZEN = "motion_rank"
TOP = "top15_retrieval"
NAMES = [
    "coverage",
    "ead",
    "dest250",
    "dest500",
    "dest1km",
    "short250",
    "short500",
    "short1km",
    "route",
    "route9",
]
ABLATIONS = [
    "no_direct",
    "no_grid",
    "no_region",
    "no_motion",
    "no_soft",
    "equal_J",
    "no_attenuation",
]


def family(y):
    if y is None:
        return "missing"
    return {
        "route_analogue": "direct",
        "grid_transition": "grid",
        "motion": "motion",
        "destination_cluster": "region",
        "destination_prior": "region",
        "destination_cluster_topk": "region",
    }[y.family]


def choose(bank, weight=(0.50, 0.35, 0.15)):
    """Ordered tuples: (adjusted candidate, unmodified native candidate, gap_m)."""
    from math import exp

    best, score = None, -1.0
    for item in bank:
        y = item[0]
        j = (
            weight[0] * y.dest_score
            + weight[1] * y.route_score
            + weight[2] * exp(-M.candidate_conflict_m(y) / 500.0)
        )
        if j > score + (1.0e-12 if y.family == "motion" else 0.0):
            best, score = item, j
    return best


def motion_fit(train, fraction):
    if fraction == 0.66:
        return kin.fit(M, train)

    # No modification of the frozen kinematic module. The only modified
    # operation in the training reference is the observation boundary.
    class AtFraction:
        def __getattr__(self, key):
            return getattr(M, key)

        def observed_index(self, t, unused):
            return M.observed_index(t, fraction)

    return kin.fit(AtFraction(), train)


def samples(t, i, prefix):
    if prefix:
        return M.resample_polyline_xy(np.column_stack([t.x[: i + 1], t.y[: i + 1]]), 32)
    return M.resample_suffix_xy(t, i, 10)


def masked(t, i):
    # Preserve the experimental length only to reproduce observed_index.
    # No hidden coordinate or timestamp is made available to the predictor.
    return replace(
        t,
        **{
            k: np.pad(getattr(t, k)[: i + 1], (0, t.n - 1 - i), mode="edge")
            for k in ("x", "y", "lat", "lon", "t_s")
        },
    )


def shared_routes(eligible, aa, suffix):
    aa = aa[:15]
    scores = np.array([a.score for a in aa])
    refs = np.stack([suffix[a.trip.trip_id] for a in aa])
    shared = []
    for y in eligible:
        if y.family == "grid_transition":
            route = M.resample_polyline_xy(np.column_stack([y.route_x, y.route_y]), 10)
        else:
            route = suffix[y.route_trip.trip_id]
        assert np.isfinite(route).all()
        delta = refs - route
        frac = (np.hypot(delta[:, :, 0], delta[:, :, 1]) <= 350.0).mean(axis=1)
        support = float((scores * frac).max())
        if y.family == "route_analogue":
            assert support == y.route_score == aa[0].score
            q = support
        elif y.family == "grid_transition":
            q = 0.58 * y.dest_score + 0.42 * support
        else:
            q = 0.60 * y.dest_score + 0.40 * support
        shared.append(replace(y, route_score=support, confidence=q))
    return shared


def make_analogue_candidate(
    model: Any,
    analogue: Any,
    *,
    rank: int,
    cluster_scores: dict[int, float],
    trip_to_cluster: dict[int, int],
) -> Any:
    cluster_id = trip_to_cluster.get(int(analogue.trip.trip_id))
    analogue.cluster_id = cluster_id
    end_lat, end_lon = analogue.trip.endpoint_latlon
    end_x, end_y = analogue.trip.endpoint_xy
    return model.Candidate(
        name=f"route_analogue_top{rank}",
        family="route_analogue",
        dest_x=float(end_x),
        dest_y=float(end_y),
        dest_lat=float(end_lat),
        dest_lon=float(end_lon),
        route_trip=analogue.trip,
        route_index=int(analogue.index),
        dest_score=float(cluster_scores.get(cluster_id, analogue.score)),
        route_score=float(analogue.score),
        confidence=float(analogue.score),
        cluster_id=cluster_id,
        source="similarity_ranked_personal_route_analogue_top15",
    )


def candidate_geometry(
    model: Any, candidate: Any, test_trip: Any, prefix_idx: int
) -> tuple[float, float]:
    if candidate.route_trip is None or candidate.route_index is None:
        return float("nan"), float("nan")
    route_index = int(candidate.route_index)
    start_gap = model.euclid(
        float(test_trip.x[prefix_idx]),
        float(test_trip.y[prefix_idx]),
        float(candidate.route_trip.x[route_index]),
        float(candidate.route_trip.y[route_index]),
    )
    route_end_x, route_end_y = candidate.route_trip.endpoint_xy
    endpoint_gap = model.euclid(
        float(route_end_x),
        float(route_end_y),
        float(candidate.dest_x),
        float(candidate.dest_y),
    )
    return float(start_gap), float(endpoint_gap)


def first_admissible(
    candidates: list[Any],
    geometries: list[tuple[float, float]],
    *,
    max_start_gap_m: float,
    max_endpoint_gap_m: float,
) -> tuple[Any | None, int | None, int]:
    admissible_count = 0
    selected: Any | None = None
    selected_rank: int | None = None
    for rank, (candidate, (start_gap, endpoint_gap)) in enumerate(
        zip(candidates, geometries), start=1
    ):
        admissible = (
            math.isfinite(start_gap)
            and start_gap <= max_start_gap_m
            and math.isfinite(endpoint_gap)
            and endpoint_gap <= max_endpoint_gap_m
        )
        if admissible:
            admissible_count += 1
            if selected is None:
                selected = candidate
                selected_rank = rank
    return selected, selected_rank, admissible_count


def candidate(points, times, library, project):
    out = propose(points, times, library)
    if out is None:
        return None, 0
    m, d, r, q, k = out
    route = np.vstack([m.start, m.target])
    step = m.start + m.fraction * (m.target - m.start)
    lon, lat = project.transform(*route.T)
    slon, slat = project.transform(*step)
    assert np.isfinite(np.r_[route.ravel(), step, lon, lat, slon, slat]).all()
    y = M.Candidate(
        name="motion",
        family="motion",
        dest_x=m.target[0],
        dest_y=m.target[1],
        dest_lat=lat[-1],
        dest_lon=lon[-1],
        route_trip=None,
        route_index=None,
        dest_score=d,
        route_score=r,
        confidence=q,
        cluster_id=None,
        source="personal_motion",
        route_x=route[:, 0],
        route_y=route[:, 1],
        route_lon=lon,
        route_lat=lat,
        lookahead_x=step[0],
        lookahead_y=step[1],
        lookahead_lat=slat,
        lookahead_lon=slon,
    )
    # This is not a transition-grid path. Measure the actual start and endpoint.
    geometry = {"route_start_gap_m": M.euclid(*points[-1], y.route_x[0], y.route_y[0])}
    assert geometry["route_start_gap_m"] == 0 and M.candidate_conflict_m(y) == 0

    return y, k


def retrieval(analogues, test, i, labels, scores):
    cs = [
        make_analogue_candidate(M, a, rank=j + 1, cluster_scores=scores, trip_to_cluster=labels)
        for j, a in enumerate(analogues[:15])
    ]
    chosen, _, _ = first_admissible(
        cs,
        [candidate_geometry(M, c, test, i) for c in cs],
        max_start_gap_m=1000.0,
        max_endpoint_gap_m=500.0,
    )
    return chosen


def eligible(y, geom):
    start = geom["route_start_gap_m"]
    end = M.candidate_conflict_m(y)
    return (
        0 <= start <= 1000
        and 0 <= end <= 500
        and (y.family != GRID or geom["grid_reached_destination"] == 1)
    )


def individual(y):
    if y.family == "route_analogue":
        return replace(y, dest_score=max(y.dest_score, y.route_score))
    return y


def adjust(y, gap):
    if y.family == GRID:
        return y
    return replace(y, route_score=y.route_score * math.exp(-0.5 * (gap / SIGMA) ** 2))


def bank_for(pool, order, suffix, t, i, grid, cfg, motion):
    valid, dist = [], []
    for y in pool:
        geom = guard.candidate_geometry(M, y, t, i, grid, cfg)
        if eligible(y, geom):
            valid.append(y)
            dist.append(geom["route_start_gap_m"])
    shared = shared_routes(valid, order, suffix)
    raw = [(individual(y), v, d) for y, v, d in zip(shared, valid, dist)]
    bank = [(adjust(y, d), v, d) for y, v, d in raw]
    if motion is not None:
        item = motion, motion, 0.0
        raw.append(item)
        bank.append(item)
    return bank, raw


def decisions(t, i, tr, regs, labels, grid, cfg, suffix, lib, transform, abl):
    order = M.retrieve_analogues(t, tr, cfg)
    pool = M.make_candidates(t, tr, regs, labels, order, cfg, grid)
    pts = np.column_stack((t.x[: i + 1], t.y[: i + 1]))
    motion, _ = candidate(pts, t.t_s[: i + 1], lib, transform)
    bank, raw = bank_for(pool, order, suffix, t, i, grid, cfg, motion)
    best = choose(bank)
    control = retrieval(order, t, i, labels, M.cluster_scores(order, regs, labels, t, cfg))
    out = {FROZEN: best, TOP: None}
    if control:
        geom = guard.candidate_geometry(M, control, t, i, grid, cfg)
        assert eligible(control, geom)
        out[TOP] = control, control, geom["route_start_gap_m"]
    if abl:
        for fam in ("direct", "grid", "region", "motion"):
            out["no_" + fam] = choose([b for b in bank if family(b[0]) != fam])
        out["no_soft"] = choose(bank, (0.5, 0.35, 0.0))
        out["equal_J"] = choose(bank, (1 / 3,) * 3)
        out["no_attenuation"] = choose(raw)
    return out, order
