"""One-block sensitivity analysis. Beam caches are local to one observed prefix."""

from dataclasses import replace
import math
import numpy as np
from motion_rank import M, FROZEN, kin, choose, family, bank_for, guard, candidate

BASE = {
    "S": [0.42, 0.18, 0.20, 0.10, 0.10],
    "D": [0.68, 0.22, 0.10],
    "G": [0.45, 0.30, 0.25],
    "J": [0.5, 0.35, 0.15],
    "q_region": [0.60, 0.40],
    "q_grid": [0.58, 0.42],
}


def variants():
    for block, values in BASE.items():
        yield block + "_equal", block, [1 / len(values)] * len(values)
        for j in range(len(values)):
            for f in (80, 120):
                v = values.copy()
                v[j] *= f / 100
                yield f"{block}_{j + 1}_x{f}", block, [x / sum(v) for x in v]
    yield "q_both_equal", "q_both", [0.5, 0.5]


def dot(w, x):
    return sum(a * b for a, b in zip(w, x))


VAR = list(variants())
BASE["q_motion"] = [1 / 3] * 3
for j in range(3):
    for scale in (0.80, 1.20):
        w = BASE["q_motion"].copy()
        w[j] *= scale
        VAR.append((f"q_motion_{j + 1}_x{int(scale * 100)}", "q_motion", [v / sum(w) for v in w]))
NAMES_W = [FROZEN] + [v[0] for v in VAR]
assert len(NAMES_W) == len(set(NAMES_W))


def training_q(train, library):
    ratios, refs = library
    pieces = []
    for j, t in enumerate(train):
        i = M.observed_index(t, 0.66)
        pts = np.column_stack((t.x, t.y))
        m = kin.estimate(pts[: i + 1], t.t_s[: i + 1], np.delete(ratios, j, axis=0))
        if not m.moving:
            continue
        d = kin.norm(m.target - pts[-1])
        step = m.start + m.fraction * (m.target - m.start)
        h = kin.norm(step - np.asarray(M.point_at_elapsed(t, i, 300.0)[:2]))
        pieces.append((float(d <= 1000), float(h <= 1000), refs[len(pieces), 5]))
    result = np.array(pieces).reshape(-1, 3)
    np.testing.assert_allclose(result.mean(axis=1), refs[:, 6], rtol=0, atol=1.0e-14)
    return result


def sweep(t, i, train, regions, labels, grid, cfg, suffix, lib, project, pieces, a, full):
    pts = np.column_stack((t.x[: i + 1], t.y[: i + 1]))
    motion, _ = candidate(pts, t.t_s[: i + 1], lib, project)
    if motion is not None:
        ix = kin.nearest(kin.features(pts, t.t_s[: i + 1])[0], lib[1][:, :4])
        support = pieces[ix].sum(axis=0) / (len(ix) + 1)
        assert abs(dot(BASE["q_motion"], support) - motion.confidence) < 1.0e-12
    exp = cfg["experiment"]
    # Preserve the frozen training order as the tie-break for every new S.
    by_id = {r.trip.trip_id: r for r in a}
    original = [by_id[r.trip_id] for r in train]
    features = [
        (
            math.exp(-r.current_distance_m / exp["analogue_current_sigma_m"]),
            math.exp(-r.start_distance_m / exp["analogue_start_sigma_m"]),
            r.direction_score,
            r.speed_score,
            r.time_score,
        )
        for r in original
    ]
    assert all(abs(dot(BASE["S"], x) - r.score) < 1e-14 for x, r in zip(features, original))
    times = {r.cluster_id: [] for r in regions}
    for r in a:
        if r.trip.trip_id in labels:
            times[labels[r.trip.trip_id]].append(r.time_score)
    mean_time = {k: float(np.mean(z)) if z else 0.0 for k, z in times.items()}
    max_support = max(r.support for r in regions)
    cell = M.grid_cell_id(grid, t.x[i], t.y[i])
    reach = M.transition_reachability(grid, cell, exp["grid_route_max_steps"])
    count = grid.destination_counts
    mx = max(count.values(), default=1)

    def components(aa):
        cm, gm = {}, {}
        for r in aa[:15]:
            key = r.trip.trip_id
            cid = labels.get(key)
            if cid is not None:
                cm[cid] = cm.get(cid, 0.0) + r.score
                r.cluster_id = cid
            seq = grid.train_sequences_by_trip.get(key, [])
            if seq:
                gm[seq[-1]] = gm.get(seq[-1], 0.0) + r.score
        cmax = max(cm.values(), default=0.0) or 1.0
        gmax = max(gm.values(), default=0.0) or 1.0
        d = {
            z.cluster_id: (
                cm.get(z.cluster_id, 0.0) / cmax,
                math.log1p(z.support) / math.log1p(max_support),
                mean_time[z.cluster_id],
            )
            for z in regions
        }
        g = {k: (reach.get(k, 0.0), v / mx, gm.get(k, 0.0) / gmax) for k, v in count.items()}
        return d, g

    d0, g0 = components(a)
    old = (
        M.cluster_scores,
        M.grid_destination_scores,
        M.beam_search_transition_route,
        guard.beam_reached_destination,
    )

    def memo(fn):
        cached = {}

        def get(*args, **kw):
            key = (kw["start_cell"], kw["destination_cell"], kw["max_steps"], kw["beam_width"])
            if key not in cached:
                cached[key] = fn(*args, **kw)
            return cached[key]

        return get

    M.beam_search_transition_route = memo(old[2])
    guard.beam_reached_destination = memo(old[3])

    def produce(aa, d, g, wd, wg):
        M.cluster_scores = lambda *args: {k: dot(wd, x) for k, x in d.items()}
        M.grid_destination_scores = lambda **kw: {k: dot(wg, x) for k, x in g.items()}
        pool = M.make_candidates(t, train, regions, labels, aa, cfg, grid)
        return bank_for(pool, aa, suffix, t, i, grid, cfg, motion)[0]

    def signature(v):
        if v is None:
            return None
        y, n, d = v
        return (
            y.name,
            y.dest_x,
            y.dest_y,
            y.dest_score,
            y.route_score,
            n.confidence,
            d,
            y.route_trip.trip_id if y.route_trip else -1,
        )

    try:
        frozen = produce(a, d0, g0, BASE["D"], BASE["G"])
        assert signature(choose(frozen)) == signature(full)
        selections = {FROZEN: full}
        for name, block, w in VAR:
            if block.startswith("q_"):
                item = full
                if full:
                    y, n, distance = full
                    f = family(n)
                    if block == "q_motion" and f == "motion":
                        item = y, replace(n, confidence=dot(w, support)), distance
                    if f in ("grid", "region") and block in ("q_both", "q_" + f):
                        item = (
                            y,
                            replace(n, confidence=dot(w, [n.dest_score, n.route_score])),
                            distance,
                        )
                selections[name] = item
            elif block == "J":
                selections[name] = choose(frozen, w)
            else:
                aa, d, g = a, d0, g0
                if block == "S":
                    aa = [
                        replace(r, score=dot(w, x), cluster_id=None)
                        for r, x in zip(original, features)
                    ]
                    aa.sort(key=lambda r: r.score, reverse=True)
                    d, g = components(aa)
                bank = produce(
                    aa, d, g, w if block == "D" else BASE["D"], w if block == "G" else BASE["G"]
                )
                selections[name] = choose(bank)
        assert set(selections) == set(NAMES_W)
        return selections
    finally:
        (
            M.cluster_scores,
            M.grid_destination_scores,
            M.beam_search_transition_route,
            guard.beam_reached_destination,
        ) = old
