"""Directed road graph and edge-state Dijkstra search for a selected grid sequence."""

import math
import xml.etree.ElementTree as ET
from collections import defaultdict
from functools import lru_cache
from types import SimpleNamespace
import numpy as np
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra as shortest
from scipy.spatial import cKDTree
from prepare_roads import FRAME as FRAME, verified


def berlin_graph():
    # One motor lane per edge and explicit SUMO turning connections. Interior turn traces retained.
    net = verified("simdrive100")
    lanes = {}
    byroad = defaultdict(list)
    cross = {}
    steps = []
    for _, r in ET.iterparse(net, events=["end"]):
        if r.tag == "location":
            offset = np.array(r.attrib["netOffset"].split(","), float)
        if r.tag == "edge":
            name = r.get("id")
            for lane in r.findall("lane"):
                if (
                    "passenger" not in lane.get("allow", "passenger").split()
                    or "passenger" in lane.get("disallow", "").split()
                ):
                    continue
                line = (
                    np.array([v.split(",")[:2] for v in lane.get("shape").split()], float) - offset
                )
                if len(line) < 2:
                    continue
                lanes[lane.get("id")] = line
                if not name.startswith(":"):
                    byroad[name].append(lane.get("id"))
            r.clear()
        if r.tag == "connection":
            a, b = r.get("from"), r.get("to")
            x = a + "_" + r.get("fromLane")
            y = b + "_" + r.get("toLane")
            if (
                x in lanes
                and y in lanes
                and "passenger" in r.get("allow", "passenger").split()
                and "passenger" not in r.get("disallow", "").split()
            ):
                if a.startswith(":"):
                    cross[x, y] = r.get("via")
                else:
                    steps.append((a, b, r.get("via"), y))
            r.clear()
    turns = defaultdict(dict)
    for a, b, v, y in steps:
        if b in turns[a]:
            continue
        curves = []
        while v and v in lanes:
            curves.extend(lanes[v])
            v = cross.get((v, y))
        turns[a][b] = curves
    for a in byroad:
        yield a, lanes[byroad[a][0]], list(turns[a].items())


def cum(pts):
    return np.r_[0, np.hypot(*np.diff(pts, axis=0).T).cumsum()]


def interp(pts, s, q):
    return np.stack([np.interp(q, s, w) for w in pts.T], axis=-1)


def lineclip(a, s, start, stop):
    return np.vstack([interp(a, s, start), a[(s > start) & (s < stop)], interp(a, s, stop)])


def heading(pre):
    rev = pre[::-1]
    p = rev[0] - interp(rev, cum(rev), 45)
    return p / max(np.linalg.norm(p), 10)


class Network:
    def __init__(self, src):
        lines = list(src)
        ix = {k: i for i, (k, _, _) in enumerate(lines)}
        self.lines = [v for _, v, _ in lines]
        self.s = [cum(v) for v in self.lines]
        lengths = np.array([s[-1] for s in self.s])
        ids = []
        cost = []
        turns = {}
        for i, (_, a, links) in enumerate(lines):
            for target, curve in links:
                if target not in ix:
                    continue
                j = ix[target]
                if (i, j) in turns:
                    continue
                turns[i, j] = curve
                ids.append((i, j))
                gap = cum(np.array([a[-1], *curve, self.lines[j][0]]))[-1]
                cost.append(max(0.01, (lengths[i] + lengths[j]) / 2 + gap))
        self.turns = turns
        a, b = np.array(ids).T
        self.mat = csr_matrix((cost, (a, b)), shape=(len(lines), len(lines)))
        _, label = connected_components(self.mat, directed=True, connection="strong")
        self.ok = np.flatnonzero(label == np.argmax(np.bincount(label)))
        self.mid = np.array([interp(v, s, s[-1] / 2) for v, s in zip(self.lines, self.s)])
        pieces = []
        indices = []
        for i in self.ok:
            v = self.lines[i]
            s = self.s[i]
            q = np.linspace(0, s[-1], max(2, math.ceil(s[-1] / 12) + 1))
            pieces.append(interp(v, s, q))
            indices.extend([i] * len(q))
        self.tree = cKDTree(np.concatenate(pieces))
        self.indices = np.asarray(indices)
        self.centree = cKDTree(self.mid)
        self.bidx = np.repeat(np.arange(len(lines)), np.diff(self.mat.indptr))
        print("directed edges, turns, main edges", len(lines), len(turns), len(self.ok), flush=True)

    def snap(self, point, h=None):
        d, j = self.tree.query(point, k=32 if h is not None else 4)
        opts = []
        for i in np.unique(self.indices[j]):
            v = self.lines[i]
            s = self.s[i]
            delta = np.diff(v, axis=0)
            lens = np.maximum(1e-8, np.diff(s))
            units = delta / lens[:, None]
            rel = np.clip(((point - v[:-1]) * units).sum(axis=1), 0, lens)
            proj = v[:-1] + rel[:, None] * units
            gaps = np.linalg.norm(proj - point, axis=1)
            scores = gaps if h is None else gaps + 10 * (1 - units @ h)
            j = int(scores.argmin())
            opts.append((float(scores[j]), int(i), float(s[j] + rel[j]), float(gaps[j])))
        return min(opts)[1:]

    def decode(self, pre, centers):
        here = pre[-1]
        last = centers[-1]
        a, x, gap = self.snap(here, heading(pre))
        b, y, goal = self.snap(last)
        if max(gap, goal) > 350:
            return None, "too_far"
        if a == b:
            if y <= x + 1:
                return None, "no_forward_segment"
            pts = lineclip(self.lines[a], self.s[a], x, y)
        else:
            mat = self.mat.copy()
            # Soft corridor. A street in a predicted cell has cost equal to its physical length.
            # The next ring has a decreasing preference. No forced visits to cell centres.
            ids = self.centree.query_ball_point(centers, 700, p=np.inf)
            ix = np.unique(np.concatenate(ids).astype(int))
            dist = cKDTree(centers).query(self.mid[ix], p=np.inf)[0]
            factor = np.full(len(self.mid), 2.0)
            factor[ix] = 1 + np.clip((dist - 175) / 525, 0, 1)
            mat.data *= 0.5 * (factor[self.bidx] + factor[mat.indices])
            ds, parent = dijkstra(mat, indices=a, directed=True, return_predecessors=True)
            assert np.isfinite(ds[b])
            path = [b]
            while path[-1] != a:
                path.append(int(parent[path[-1]]))
                assert 0 <= path[-1] < len(parent) and len(path) <= len(parent)
            path.reverse()
            pts = list(lineclip(self.lines[a], self.s[a], x, self.s[a][-1]))
            for i, j in zip(path, path[1:]):
                pts.extend(self.turns[i, j])
                pts.extend(self.lines[j] if j != b else lineclip(self.lines[b], self.s[b], 0, y))
        pts = np.vstack([here, pts])
        run = cum(pts)
        if run[-1] - gap < 1:
            return None, "no_forward_segment"
        keep = np.r_[True, np.diff(run) > 1e-6]
        v = pts[keep]
        assert np.allclose(v[0], here) and abs(dist2(v[-1], last) - goal) < 0.001
        return v, "road"


dist2 = math.dist


class Wider(Exception):
    pass


def dijkstra(mat, indices, **kwargs):
    # A connector plus half the two road lengths is at least the distance
    # between their arc midpoints. Factors never fall below 1. Thus no path
    # leaving this disk can beat an in-disk path cheaper than its radius.
    d, parent = shortest(mat, indices=indices, **kwargs)
    if d[bound.target] >= bound.radius:
        raise Wider
    return d, parent


bound = SimpleNamespace()


class Empty:
    # Empty corridor -> uniform multiplier 2, i.e. shortest length.
    def query_ball_point(self, *args, **kwargs):
        return [[]]


class NoTurns:
    def __getitem__(self, key):
        return ()


def streets():
    """Same edge-state graph as Network.__init__, vectorized for OSM."""
    f = verified("geolife")
    with np.load(f) as z:
        pts, ends, ptr = z["points"], z["ends"], z["ptr"]
    net = Network.__new__(Network)
    n = len(ends)
    a, b = ends.T
    # Edges i,j are connected iff end(i) == start(j). The gap is zero.
    incoming = csr_matrix((np.ones(n), (np.arange(n), b)), shape=(n, int(ends.max()) + 1))
    outgoing = csr_matrix((np.ones(n), (a, np.arange(n))), shape=incoming.T.shape)
    net.mat = (incoming @ outgoing).tocsr()
    net.mat.sort_indices()
    net.bidx = np.repeat(np.arange(n), np.diff(net.mat.indptr))
    net.turns = NoTurns()
    _, labels = connected_components(net.mat, directed=True, connection="strong")
    net.ok = np.flatnonzero(labels == np.argmax(np.bincount(labels)))
    print("Beijing directed edges, transitions, main edges", n, net.mat.nnz, len(net.ok))
    net.lines = [pts[i:j] for i, j in zip(ptr, ptr[1:])]
    net.s = [cum(v) for v in net.lines]
    lengths = np.array([s[-1] for s in net.s])
    assert np.all(lengths > 0)
    net.mat.data = np.maximum(0.01, (lengths[net.bidx] + lengths[net.mat.indices]) / 2)
    net.mid = np.array([interp(v, s, s[-1] / 2) for v, s in zip(net.lines, net.s)])
    net.centree = cKDTree(net.mid)
    sizes = np.maximum(2, np.ceil(lengths[net.ok] / 12).astype(int) + 1)
    net.indices = np.repeat(net.ok, sizes)
    samples = np.empty((len(net.indices), 2))
    k = 0
    for i, sz in zip(net.ok, sizes):
        samples[k : k + sz] = interp(net.lines[i], net.s[i], np.linspace(0, lengths[i], sz))
        k += sz
    net.tree = cKDTree(samples)
    print("Beijing snap samples", k)
    return net


class Subset:
    def __init__(self, data, idx):
        self.data, self.idx = data, idx

    def __getitem__(self, i):
        return self.data[self.idx[i]]


def route(net, pre, centers, plain, big, check):
    start = net.snap(pre[-1], heading(pre))
    end = net.snap(centers[-1])
    a, b = start[0], end[0]
    if max(start[2], end[2]) > 350:
        return None, "too_far"
    radius = (
        max(1000.0, math.dist(net.mid[a], net.mid[b]) * 1.8 + 500.0) if big and a != b else math.inf
    )
    while True:
        if radius > 30000:
            radius = math.inf
        if radius == math.inf:
            sub = net
            bound.target = b
        else:
            ids = np.sort(net.centree.query_ball_point(net.mid[a], radius))
            u, v = map(int, np.searchsorted(ids, [a, b]))
            assert ids[u] == a and ids[v] == b
            sub = Network.__new__(Network)
            sub.lines, sub.s = Subset(net.lines, ids), Subset(net.s, ids)
            sub.mat = net.mat[ids, :][:, ids]
            sub.bidx = np.repeat(np.arange(len(ids)), np.diff(sub.mat.indptr))
            sub.mid = net.mid[ids]
            sub.turns = net.turns
            sub.centree = cKDTree(sub.mid)
            sub.snap = lambda point, h=None: (v, *end[1:]) if h is None else (u, *start[1:])
            bound.target = v
        bound.radius = radius
        idx = sub.centree
        if plain:
            sub.centree = Empty()
        try:
            result = sub.decode(pre, centers)
        except Wider:
            assert radius < math.inf
            radius *= 2.0
            continue
        finally:
            sub.centree = idx
        break
    if check and radius < math.inf and not plain:
        bound.radius = math.inf
        bound.target = b
        full, reason = net.decode(pre, centers)
        assert reason == result[1]
        np.testing.assert_allclose(full, result[0], rtol=0.0, atol=1.0e-6)
        print("full-graph decoder parity", len(full))
    return result


@lru_cache(maxsize=3)
def frames(local, city):
    return [Transformer.from_crs(a, b, always_xy=True) for a, b in [(local, city), (city, local)]]


@lru_cache(maxsize=1)
def network(dataset):
    if dataset == "simdrive100":
        return Network(berlin_graph())
    if dataset == "geolife":
        return streets()
    raise ValueError(dataset)
