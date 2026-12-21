"""Alternative projections after the primary directed search fails."""

import math
from collections import namedtuple
import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from road_network import frames, FRAME, heading, cum, interp, lineclip


def length(line):
    return float(np.hypot(*np.diff(line, axis=0).T).sum())


class Uniform:
    def query(self, pts, p):
        return np.zeros(len(pts)), None


Start = namedtuple("Start", "i x gap cost")
End = namedtuple("End", "i x gap")
Candidate = namedtuple("Candidate", "value path access offset start_new end_new")


def transform(tr, pts):
    return np.column_stack(tr.transform(*pts.T))


def projection(net, i, p):
    a = net.lines[i]
    d = np.diff(a, axis=0)
    f = np.clip(np.sum((p - a[:-1]) * d, axis=1) / np.maximum(1e-18, (d * d).sum(axis=1)), 0, 1)
    gaps = np.linalg.norm(a[:-1] + f[:, None] * d - p, axis=1)
    j = int(gaps.argmin())
    return float(net.s[i][j] + f[j] * np.diff(net.s[i])[j]), float(gaps[j])


def anchors(net, pre, goal, back, fix):
    h = heading(pre)
    rev = pre[::-1]
    run = cum(rev)
    offs = np.minimum([15.0, 30.0, 45.0], run[-1])
    recent = interp(rev, run, offs)

    def start(i, x, gap):
        a, s = net.lines[i], net.s[i]
        direction = interp(a, s, min(x + 5, s[-1])) - interp(a, s, max(x - 5, 0))
        direction /= max(np.linalg.norm(direction), 1.0e-9)
        # Compare displacements, so the offset to the road is not counted twice.
        miss = np.linalg.norm((recent - fix) + offs[:, None] * direction, axis=1).mean()
        return Start(i, x, gap, float(gap + 10 * (1 - h @ direction) + miss))

    a = start(*net.snap(fix, h))
    b = End(*net.snap(goal))

    def near(p, r):
        return np.unique(net.indices[net.tree.query_ball_point(p, r + 14.0)])

    starts = []
    for i in near(fix, 50):
        if i == a.i:
            continue
        x, gap = projection(net, i, fix)
        if gap <= 51:
            starts.append(start(int(i), x, gap))
    viable = []
    for z in [a] + sorted(starts, key=lambda u: (u.cost, u.i)):
        xy = interp(net.lines[z.i], net.s[z.i], z.x)
        dist = math.dist(back.transform(*xy), back.transform(*fix))
        if z != a and dist > 50:
            continue
        if z == a and (z.gap > 350 or dist > 350.001):
            continue
        viable.append(z)
        if sum(v.i != a.i for v in viable) >= 5:
            break
    ends = {b.i: b}
    for i in near(goal, 100):
        if i == b.i:
            continue
        y, gap = projection(net, i, goal)
        if gap <= 102:
            ends[i] = End(int(i), y, gap)
    return a, b, viable, sorted(ends.values())


def routes(net, z, ends, tree, budget, big):
    # One single-source search for all candidate terminal edges. Only an
    # interior optimum cheaper than the radius is certified in a subgraph.
    a = z.i

    def path(p, b):
        pts = list(lineclip(net.lines[a], net.s[a], z.x, net.s[a][-1]))
        for i, j in zip(p, p[1:]):
            pts.extend(net.turns[i, j])
            if j != b.i:
                pts.extend(net.lines[j])
        pts.extend(lineclip(net.lines[b.i], net.s[b.i], 0, b.x))
        return np.asarray(pts)

    pending = []
    for b in ends:
        if b.i == a:
            if b.x > z.x + 1:
                yield b, lineclip(net.lines[a], net.s[a], z.x, b.x), 0.0
        else:
            pending.append(b)
    radius = max(1500.0, budget * 2.0) if big else math.inf
    while pending:
        if radius > 25000:
            radius = math.inf
        if radius == math.inf:
            ids = None
            origin = a
            mat = net.mat.copy()
            block = net.bidx
            mid = net.mid
        else:
            ids = np.sort(net.centree.query_ball_point(net.mid[a], radius))
            origin = int(np.searchsorted(ids, a))
            mat = net.mat[ids, :][:, ids]
            block = np.repeat(np.arange(len(ids)), np.diff(mat.indptr))
            mid = net.mid[ids]
        penalty = 1.0 + np.clip((tree.query(mid, p=np.inf)[0] - 175.0) / 525.0, 0.0, 1.0)
        mat.data *= 0.5 * (penalty[block] + penalty[mat.indices])
        dist, parent = dijkstra(mat, indices=origin, directed=True, return_predecessors=True)
        again = []
        for b in pending:
            j = b.i if ids is None else int(np.searchsorted(ids, b.i))
            if ids is not None and (j >= len(ids) or ids[j] != b.i or dist[j] >= radius):
                again.append(b)
                continue
            assert np.isfinite(dist[j])
            p = [j]
            while p[-1] != origin:
                p.append(int(parent[p[-1]]))
                assert p[-1] >= 0 and len(p) <= len(mid)
            p = p[::-1] if ids is None else ids[p[::-1]]
            line = path(p, b)
            yield b, line, len(line) - len(lineclip(net.lines[b.i], net.s[b.i], 0, b.x))
        pending = again
        radius *= 2.0


def quality(line, start, offset, tree):
    # Same spatial multiplier as the decoder, evaluated on the clipped
    # road segments. The access gap and recent-motion penalty enter once.
    road = line[1:]
    mids = 0.5 * (road[1:] + road[:-1])
    dist = tree.query(mids, p=np.inf)[0]
    cost = (1 + np.clip((dist - 175.0) / 525.0, 0.0, 1.0)) @ np.linalg.norm(
        np.diff(road, axis=0), axis=1
    )
    return float(cost + start.cost + offset)


def within_budget(line, k, budget):
    run = cum(line)
    if run[-1] <= budget:
        return line, False
    # The only flexible part here is the final road edge, never a turn
    # curve or the GPS access line. Leave one cm for roundoff.
    if run[k] >= budget - 0.01:
        return None, True
    return lineclip(line, run, 0, budget - 0.01), True


def solve(net, pre, cells, crs, big, plain=False):
    if len(cells) == 1:
        return None
    project, back = frames(crs, FRAME["geolife" if big else "berlin"])
    obs, centres = [transform(project, arr) for arr in (pre, cells)]
    budget = 1.5 * length(cells)
    a, b, starts, ends = anchors(net, obs, centres[-1], back, obs[-1])
    tree = Uniform() if plain else cKDTree(centres)
    options = []

    def add(line, z, new_end):
        assert np.isfinite(line).all()
        offset = math.dist(line[-1], cells[-1])
        if new_end and offset > 100:
            return
        if not np.array_equal(np.floor(cells[-1] / 350), np.floor(line[-1] / 350)):
            return
        assert offset <= 500 and math.dist(line[0], pre[-1]) < 0.001
        if length(line) > budget:
            return
        options.append(
            Candidate(
                quality(transform(project, line), z, offset, tree),
                line,
                float(math.dist(pre[-1], back.transform(*interp(net.lines[z.i], net.s[z.i], z.x)))),
                offset,
                bool(z.i != a.i),
                bool(new_end),
            )
        )

    for z in starts:
        for end, road, k in routes(net, z, ends, tree, budget, big):
            if end.i == b.i and end.gap > 350:
                continue
            if length(road) < 1:
                continue
            line = np.vstack([pre[-1], transform(back, road)])
            line, clipped = within_budget(line, int(k) + 1, budget)
            if line is None or length(line[1:]) < 1:
                continue
            # The original start/end pair is never reconstructed
            # from an alternative tie. A clipped end is a new road anchor.
            new_end = clipped or end.i != b.i
            if not new_end and z.i == a.i:
                continue
            keep = np.r_[True, True, np.linalg.norm(np.diff(line[1:], axis=0), axis=1) > 1.0e-6]
            line = line[keep]
            add(line, z, new_end)

    return min(options, key=lambda c: (c.value, c.offset), default=None)
