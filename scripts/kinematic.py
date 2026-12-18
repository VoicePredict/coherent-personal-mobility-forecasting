"""Personal motion extrapolation and leave-one-trip-out reliability estimates."""

from dataclasses import dataclass
import numpy as np


def norm(v):
    return np.hypot(v[..., 0], v[..., 1])


def unit(v):
    return v / max(float(norm(v)), 1.0e-9)


def cumulative(points):
    return np.r_[0.0, np.cumsum(norm(np.diff(points, axis=0)))]


def at(points, distance):
    s = cumulative(points)
    return np.array([np.interp(distance, s, v) for v in points.T])


def features(points, times):
    elapsed = max(1.0, times[-1] - times[0])
    s = cumulative(points)
    speed = s[-1] / elapsed
    j = min(len(times) - 2, np.searchsorted(times, times[-1] - 90.0))
    recent = (s[-1] - s[j]) / max(1.0, times[-1] - times[j])
    straight = norm(points[-1] - points[0]) / max(1.0, s[-1])
    features = np.r_[np.log1p([elapsed, speed, recent]), straight]
    return features, s[-1], elapsed


def example(points, times, i):
    # Training labels only: remaining time, length and displacement/length.
    f, past, dt = features(points[: i + 1], times[: i + 1])
    rest = cumulative(points[i:])[-1]
    return np.r_[
        f,
        (times[-1] - times[i]) / dt,
        rest / max(1.0, past),
        norm(points[-1] - points[i]) / max(1.0, rest),
    ]


@dataclass(frozen=True)
class Motion:
    start: np.ndarray
    heading: np.ndarray
    length: float
    advance: float
    fraction: float
    moving: bool

    @property
    def target(self):
        return self.start + self.heading * self.advance


def estimate(points, times, train):
    assert len(points) == len(times) and len(points) >= 2
    f, past, elapsed = features(points, times)
    ix = np.argsort(((train[:, :4] - f) ** 2).sum(axis=1), kind="stable")[:15]
    t_ratio, d_ratio, directness = np.median(train[ix, 4:], axis=0)
    remaining = np.clip(t_ratio, 0.125, 2.0) * elapsed
    length = float(np.clip(past * np.clip(d_ratio, 0.125, 2.0), 50.0, 8000.0))
    # Blend recent street direction with a longer trend rather than a single GPS step.
    local = points[-1] - at(points, max(0.0, past - 150.0))
    trend = points[-1] - at(points, max(0.0, past - 600.0))
    heading = unit(2 * unit(local) + unit(trend))
    moving = (
        norm(local) >= 25
        and norm(heading) > 0.99
        and 0 < past / elapsed <= 55
        and times[-1] - times[-2] <= 90
    )
    return Motion(
        points[-1],
        heading,
        length,
        length * np.clip(directness, 0.25, 1.0),
        float(min(1.0, 300 / max(1.0, remaining))),
        bool(moving),
    )


def nearest(f, features):
    return np.argsort(((features - f) ** 2).sum(axis=1), kind="stable")[:15]


def fit(model, train):
    """Case-deleted forecasts on outer training trips. No held-out trip in the library."""
    assert len(train) >= 2 and len({t.trip_id for t in train}) == len(train)
    data = [(t, model.observed_index(t, 0.66), np.column_stack((t.x, t.y))) for t in train]
    ratios = np.stack([example(xy, t.t_s, i) for t, i, xy in data])
    refs = []
    for j, (t, i, xy) in enumerate(data):
        # Exclude this trip from the ratios used to forecast its own continuation.
        m = estimate(xy[: i + 1], t.t_s[: i + 1], np.delete(ratios, j, axis=0))
        if not m.moving:
            continue
        error = norm(m.target - xy[-1])
        step = m.start + m.fraction * (m.target - m.start)
        short = norm(step - np.asarray(model.point_at_elapsed(t, i, 300.0)[:2]))
        ahead = np.linspace(m.start, m.target, 10)[1:]
        actual = model.resample_suffix_xy(t, i, 10)[1:]
        route = np.mean(norm(ahead - actual) <= 350.0)
        # Never reward the shared origin in the internal route evidence.
        refs.append(
            [
                *ratios[j, :4],
                np.exp(-error / 500.0),
                route,
                (float(error <= 1000.0) + float(short <= 1000.0) + route) / 3.0,
            ]
        )
    refs = np.asarray(refs, dtype=float).reshape(-1, 7)
    assert np.isfinite(ratios).all() and np.isfinite(refs).all()
    return ratios, refs


def propose(points, times, library):
    ratios, refs = library
    m = estimate(points, times, ratios)
    if not m.moving or not len(refs):
        return None
    f = features(points, times)[0]
    neighbors = nearest(f, refs[:, :4])
    # One zero-evidence pseudo-observation for sparse personal histories.
    d, r, q = refs[neighbors, 4:].sum(axis=0) / (len(neighbors) + 1)
    assert np.isfinite([d, r, q]).all() and 0 <= min(d, r, q) <= max(d, r, q) <= 1
    return m, float(d), float(r), float(q), len(neighbors)
