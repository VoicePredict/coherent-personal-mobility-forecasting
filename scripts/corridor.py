"""Prediction-only map refinement. No ground truth enters either road search."""

import math
from dataclasses import replace
import numpy as np
import forecasting as M
import road_network as N
import road_anchors as A


def first(net, pre, cells, crs, big, plain=False):
    go, back = N.frames(crs, N.FRAME["geolife" if big else "berlin"])
    obs, centres = (A.transform(go, t) for t in (pre, cells))
    if not all(np.isfinite(t).all() for t in (obs, centres)):
        return None, "outside_projection", 0.0
    raw, why = N.route(net, obs, centres, plain, big, False)
    if raw is None:
        return None, why, 0.0
    line = A.transform(back, raw)
    assert np.isfinite(line).all() and math.dist(line[0], pre[-1]) < 0.001
    line[0] = pre[-1]
    if not np.array_equal(np.floor(line[-1] / 350), np.floor(cells[-1] / 350)):
        return None, "outside_cell", 0.0
    i, x, _ = net.snap(obs[-1], N.heading(obs))
    pt = N.interp(net.lines[i], net.s[i], x)
    access = math.dist(back.transform(*pt), pre[-1])
    if access > 350.001:
        return None, "too_far_local", 0.0
    if A.length(line) > 1.5 * A.length(cells):
        return None, "budget", 0.0
    return line, "road", access


def convert(net, pre, cells, crs, big, plain=False):
    if len(cells) == 1:
        return "local", None, 0.0, 0.0, "one_cell"
    line, why, access = first(net, pre, cells, crs, big, plain)
    kind = "standard"
    if line is None:
        if why == "outside_projection":
            return "fallback", None, 0.0, 0.0, why
        # The extra directed anchors are considered only after the standard projection fails.
        # An over-budget original remains eligible for clipping on the last edge.
        opt = A.solve(net, pre, cells, crs, big, plain)
        if opt is None:
            return "fallback", None, 0.0, 0.0, why
        kind, line, access = "flexible", opt.path, opt.access
        assert not opt.start_new or access <= 50.0001
        assert not opt.end_new or opt.offset <= 100.0001
    assert np.isfinite(line).all() and np.array_equal(line[0], pre[-1])
    assert np.array_equal(np.floor(line[-1] / 350), np.floor(cells[-1] / 350))
    offset = math.dist(line[-1], cells[-1])
    assert offset <= 500 and 0 <= access <= 350.001
    assert 0 < A.length(line) <= 1.5 * A.length(cells)
    return kind, line, access, offset, why


def refine(item, trip, index, crs, project, plain=False):
    """Update only a selected grid route and its timed point. Preserve the native score."""
    if item is None or item[0].family != "grid_transition":
        return item, {}
    candidate, native, gap = item
    cells = np.column_stack([candidate.route_x, candidate.route_y])
    if len(cells) == 1:
        return item, {"kind": "local", "steps": 0}
    steps = np.abs(np.diff(cells, axis=0)).max(axis=1)
    if not np.allclose(steps, 350, rtol=0, atol=1e-6):
        raise ValueError("Non-adjacent selected grid transition")
    max_step = float(np.hypot(*np.diff(cells, axis=0).T).max())
    pre = np.column_stack((trip.x[: index + 1], trip.y[: index + 1]))
    dataset = "geolife" if trip.dataset == "geolife_ground" else trip.dataset
    net = N.network(dataset)
    kind, line, access, offset, reason = convert(
        net, pre, cells, str(crs), dataset == "geolife", plain
    )
    info = dict(
        kind=kind, access=access, offset=offset, reason=reason, steps=len(steps), max_step=max_step
    )
    if line is None:
        return item, info
    info["ratio"] = A.length(line) / A.length(cells)
    lon, lat = project.transform(*line.T)
    x, y = M.interpolate_polyline_by_distance(line, 300 * M.trip_speed(trip, 0, index))
    lng, phi = project.transform(x, y)
    road = replace(
        candidate,
        route_x=line[:, 0],
        route_y=line[:, 1],
        route_lon=lon,
        route_lat=lat,
        lookahead_x=x,
        lookahead_y=y,
        lookahead_lon=lng,
        lookahead_lat=phi,
    )
    assert M.candidate_conflict_m(road) <= 500
    return (road, native, 0.0), info
