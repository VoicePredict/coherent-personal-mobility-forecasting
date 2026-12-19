"""Fixed panels and city grid indexing shared by preparation and training."""

from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = ROOT / "outputs/neural"
AUTHOR = ROOT / "outputs/vendor/TransGTE"
REV = "1c4e72f6dbc68e9bf385c68925f6ed971de83fc4"
SEEDS = tuple(range(20260810, 20260815))
PANELS = (
    "simdrive100_chronological",
    "beijing_chronological",
    "beijing_random_seed13",
    "geolife_chronological",
    "geolife_random_seed13",
)
# West, south, east, north, grid side. No test-dependent rescaling.
BOX = {
    "simdrive100": (13.33, 52.45, 13.48, 52.55, 50),
    "beijing": (116.20, 39.80, 116.55, 40.06, 70),
}


def inside(t, name):
    w, s, e, n, _ = BOX[name]
    return t.lon.min() >= w and t.lon.max() <= e and t.lat.min() >= s and t.lat.max() <= n


def geometry(name):
    w, s, e, n, g = BOX[name]
    origin = np.array([w, s])
    step = (np.array([e, n]) - origin) / g
    j = np.arange(g * g)
    centers = origin + (np.column_stack((j % g, j // g)) + 0.5) * step
    assert np.array_equal(grid_ids(centers, name), j)
    return centers, step * np.pi / 180 * 6371008.8 * [np.cos(np.deg2rad((s + n) / 2)), 1.0]


def grid_ids(xy, name):
    w, s, e, n, g = BOX[name]
    a = (xy - np.array([w, s])) / [e - w, n - s]
    assert np.isfinite(a).all() and (a >= 0).all() and (a <= 1).all()
    ix, iy = np.minimum((a * g).astype(int), g - 1).T
    return iy * g + ix
