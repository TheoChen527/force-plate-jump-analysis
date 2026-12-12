"""Shared signal-processing steps used by every test."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

G = 9.80665

# Defaults (all can be overridden per call)
FLIGHT_THRESHOLD_N = 60.0   # below this the athlete is considered airborne
MIN_FLIGHT_S = 0.150        # an airborne period must last at least this long
QUIET_WINDOW_S = 1.0        # quiet-stance window used for body weight / baseline
ONSET_SD = 5.0              # movement onset = deviation of 5 SD from body weight
ONSET_BACKTRACK_S = 0.030   # step back 30 ms from the 5 SD crossing (Owen et al., 2014)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, stop) index pairs of consecutive True values (stop exclusive)."""
    m = np.concatenate([[False], mask.astype(bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def flight_phases(force: np.ndarray, fs: float, threshold: float = FLIGHT_THRESHOLD_N,
                  min_s: float = MIN_FLIGHT_S) -> list[tuple[int, int]]:
    """Airborne periods: force below ``threshold`` for at least ``min_s``.

    Take-off is the first sample of the period and landing the first sample
    after it. A relatively high threshold (60 N) is used on purpose: after
    take-off the plates ring (e.g. a dip to -40 N then back above +15 N), and
    a low threshold would push take-off ~25 ms late, integrating -BW over that
    time and underestimating take-off velocity.
    """
    return [(a, b) for a, b in runs(force < threshold) if (b - a) / fs >= min_s]


def zero_offset(force: np.ndarray, fs: float, phases=None) -> tuple[np.ndarray, float]:
    """Remove the plate offset using the median of the airborne phase(s).

    The middle 60 % of each flight is used so that take-off ringing and
    landing are excluded. Returns (corrected force, offset).
    """
    phases = phases if phases is not None else flight_phases(force, fs)
    if not phases:
        return force, 0.0
    parts = []
    for a, b in phases:
        n = b - a
        parts.append(force[a + int(0.2 * n): b - int(0.2 * n)])
    offset = float(np.median(np.concatenate(parts)))
    return force - offset, offset


@dataclass
class Quiet:
    start: int
    stop: int
    mean: float
    sd: float


def quietest_window(force: np.ndarray, fs: float, end: int | None = None,
                    window_s: float = QUIET_WINDOW_S, min_level: float = 200.0) -> Quiet:
    """Find the window (default 1 s) with the lowest SD before index ``end``.

    Windows whose mean is below ``min_level`` N (nobody on the plate) are ignored.
    """
    n = int(round(window_s * fs))
    end = len(force) if end is None else end
    seg = force[:end]
    if len(seg) < n:
        raise ValueError("Not enough data before the movement for a quiet window")
    c1 = np.concatenate([[0], np.cumsum(seg)])
    c2 = np.concatenate([[0], np.cumsum(seg ** 2)])
    s1 = c1[n:] - c1[:-n]
    s2 = c2[n:] - c2[:-n]
    mean = s1 / n
    var = np.maximum(s2 / n - mean ** 2, 0)
    var[mean < min_level] = np.inf
    i = int(np.argmin(var))
    if not np.isfinite(var[i]):
        raise ValueError("No quiet stance found (force never above min_level)")
    return Quiet(i, i + n, float(mean[i]), float(np.sqrt(var[i])))


def movement_onset(force: np.ndarray, fs: float, quiet: Quiet, before: int,
                   n_sd: float = ONSET_SD, backtrack_s: float = ONSET_BACKTRACK_S,
                   min_band: float = 0.0) -> int:
    """First sample after the quiet window deviating more than ``n_sd`` SD from it."""
    band = max(n_sd * quiet.sd, min_band)
    idx = np.flatnonzero(np.abs(force[quiet.stop:before] - quiet.mean) > band)
    if not len(idx):
        raise ValueError("Movement onset not found")
    return max(quiet.stop + int(idx[0]) - int(round(backtrack_s * fs)), quiet.start)


def cumtrapz(y: np.ndarray, dt: float) -> np.ndarray:
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum((y[1:] + y[:-1]) * dt / 2)
    return out


def flight_time_height(t_flight: float) -> float:
    """Jump height (m) from flight time: h = g t^2 / 8."""
    return G * t_flight ** 2 / 8


def asymmetry_pct(a: float, b: float) -> float:
    """Between-plate asymmetry (max - min) / max * 100 (0 % = symmetrical)."""
    hi = max(a, b)
    return float((hi - min(a, b)) / hi * 100) if hi > 0 else float("nan")


def zero_plates(plates: dict, fs: float, phases=None) -> tuple[dict, np.ndarray, float]:
    """Zero every plate on the airborne phase(s) of the summed signal.

    Returns (corrected plates, corrected total, total offset).
    """
    total = np.sum(list(plates.values()), axis=0)
    phases = phases if phases is not None else flight_phases(total, fs)
    out, off = {}, 0.0
    for k, v in plates.items():
        out[k], o = zero_offset(v, fs, phases)
        off += o
    return out, np.sum(list(out.values()), axis=0), off
