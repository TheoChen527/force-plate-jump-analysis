"""Synthetic force-plate recordings with known answers (for examples and tests).

Signals are generated from a prescribed acceleration profile, so the true
take-off velocity and jump height are known exactly. Plate offset, noise and
post-take-off plate ringing are added to mimic real Capstone exports.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import G

FS = 1000
PLATES = ("101-102", "201-202")


def _ringing(n, fs, amp=40.0, f=35.0, tau=0.025):
    t = np.arange(n) / fs
    return -amp * np.sin(2 * np.pi * f * t) * np.exp(-t / tau)


def _landing(bw, fs, peak_bw=4.0, quiet_s=1.5):
    impact = np.concatenate([np.linspace(0, peak_bw * bw, int(0.02 * fs), endpoint=False),
                             np.linspace(peak_bw * bw, 1.8 * bw, int(0.04 * fs), endpoint=False)])
    t2 = np.arange(int(0.5 * fs)) / fs
    settle = bw + 0.8 * bw * np.exp(-t2 / 0.12) * np.cos(2 * np.pi * 3 * t2)
    return np.concatenate([impact, settle, np.full(int(quiet_s * fs), bw)])


def cmj(mass=70.0, v_to=2.6, fs=FS, seed=0):
    """Return (force, true take-off velocity, true height m)."""
    bw = mass * G
    t1, t2, taper = 0.30, 0.35, 0.04
    a1 = 4.0
    # take-off velocity = -a1*2*t1/pi + a2*2*t2/pi - g*taper/2  -> solve for a2
    a2 = (v_to + a1 * 2 * t1 / np.pi + G * taper / 2) * np.pi / (2 * t2)
    tt1 = np.arange(int(t1 * fs)) / fs
    tt2 = np.arange(int(t2 * fs)) / fs
    tt3 = np.arange(int(taper * fs)) / fs
    acc = np.concatenate([-a1 * np.sin(np.pi * tt1 / t1), a2 * np.sin(np.pi * tt2 / t2), -G * tt3 / taper])
    contact = mass * (G + acc)
    v_true = np.sum((acc[1:] + acc[:-1]) / 2) / fs
    t_flight = 2 * v_true / G
    nf = int(round(t_flight * fs))
    flight = np.zeros(nf)
    flight[:60] += _ringing(60, fs)
    f = np.concatenate([np.full(2 * fs, bw), contact, flight, _landing(bw, fs)])
    return f, v_true, v_true ** 2 / (2 * G)


def dropjump(mass=70.0, box_m=0.30, ct=0.25, v_to=2.4, fs=FS):
    """Return (force, true contact time, true height m)."""
    bw = mass * G
    v_td = np.sqrt(2 * G * box_m)
    n = int(round(ct * fs))
    t = np.arange(n) / fs
    spike = 1.5 * bw * np.exp(-((t - 0.025) / 0.008) ** 2)
    shape = np.sin(np.pi * t / ct)
    need = mass * (v_to + v_td) + mass * G * ct          # required force impulse
    k = (need - spike.sum() / fs) / (shape.sum() / fs)
    contact = k * shape + spike
    nf = int(round(2 * v_to / G * fs))
    flight = np.zeros(nf)
    flight[:60] += _ringing(60, fs)
    f = np.concatenate([np.zeros(int(0.5 * fs)), contact, flight, _landing(bw, fs)])
    return f, ct, (nf / fs) ** 2 * G / 8


def imtp(mass=70.0, peak_net=1800.0, lean_N=0.0, dip_N=0.0, fs=FS):
    """Return force. ``lean_N`` lowers the baseline, ``dip_N`` adds a pre-pull countermovement."""
    bw = mass * G
    base = bw - lean_N
    quiet = np.full(2 * fs, base)
    t = np.arange(int(3.5 * fs)) / fs
    pull = base + peak_net * (1 - np.exp(-t / 0.18))
    rel = np.linspace(pull[-1], bw, int(0.2 * fs))
    f = np.concatenate([quiet, pull, rel, np.full(fs, bw)])
    if dip_N:
        i = 2 * fs - int(0.15 * fs)
        tt = np.arange(len(f))
        f = f - dip_N * np.exp(-((tt - i) / (0.05 * fs)) ** 2)
    return f


def split(force, left=0.5, offsets=(-4.0, -3.0), noise=2.0, seed=0):
    """Split a total force into two plates, add offset and noise."""
    rng = np.random.default_rng(seed)
    a = force * left + offsets[0] + rng.normal(0, noise, len(force))
    b = force * (1 - left) + offsets[1] + rng.normal(0, noise, len(force))
    return {PLATES[0]: a, PLATES[1]: b}


def write_capstone_csv(path: Path, runs: list[dict], fs=FS, blank_vf=None):
    """Write runs (list of plate dicts) in a Capstone-like wide layout.

    Each plate gets 4 beam columns plus a Vertical Force column. ``blank_vf``
    = (run_index, plate_name) leaves part of that VF column empty to exercise
    the beam-sum fallback.
    """
    cols = {}
    w = np.array([0.27, 0.24, 0.26, 0.23])
    for r, plates in enumerate(runs, 1):
        n = len(next(iter(plates.values())))
        cols[f"Time (s) Run #{r}"] = np.round(np.arange(n) / fs, 3)
        for p, v in plates.items():
            for b in range(4):
                cols[f"Beam {b + 1} Force (N) {p} Run #{r}"] = np.round(v * w[b], 2)
            vf = np.round(v, 2).astype(object)
            if blank_vf and blank_vf == (r - 1, p):
                vf[n // 3: n // 2] = None
            cols[f"Vertical Force (N) {p} Run #{r}"] = vf
    df = pd.DataFrame({k: pd.Series(v) for k, v in cols.items()})
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
