"""Isometric mid-thigh pull (IMTP).

Implements the main recommendations of Comfort et al. (2019, Strength Cond J
41(2):57-79): 1 s quiet baseline, onset at baseline + 5 SD, time-specific
forces and RFD from onset, and rejection of trials with pre-tension/leaning or
a countermovement (dip) before the pull.
"""
from __future__ import annotations

import numpy as np

from .common import G, ONSET_SD, asymmetry_pct, quietest_window, zero_plates
from .io import Trial

BASELINE_TOLERANCE_N = 50.0   # baseline vs standing body weight
DIP_MIN_N = 20.0              # minimum dip below baseline counted as a countermovement
EPOCHS_MS = (50, 100, 150, 200, 250)


def analyse_imtp(trial: Trial, mass_kg: float | None = None) -> dict:
    fs = trial.fs
    plates, force, offset = zero_plates(trial.plates, fs)
    flags: list[str] = list(trial.notes)
    ipk = int(np.argmax(force))
    q = quietest_window(force, fs, end=ipk)
    base, sd = q.mean, q.sd
    band = ONSET_SD * sd
    up = np.flatnonzero(force[q.stop:ipk] > base + band)
    if not len(up):
        return {"trial": trial.name, "valid": False, "flags": "pull onset not found"}
    onset = q.stop + int(up[0])

    standing = mass_kg * G if mass_kg else None
    bw = standing if standing else base
    mass = bw / G
    valid = True
    if standing is not None and abs(base - standing) > BASELINE_TOLERANCE_N:
        valid = False
        flags.append(f"baseline {base:.0f} N differs from body weight {standing:.0f} N by "
                     f"{base - standing:+.0f} N (> {BASELINE_TOLERANCE_N:.0f} N: leaning/pre-tension)")
    pre = force[q.start:onset]
    dip = base - float(pre.min()) if len(pre) else 0.0
    if dip > max(band, DIP_MIN_N):
        valid = False
        flags.append(f"countermovement before pull ({dip:.0f} N dip)")
    if sd > 15:
        flags.append(f"unstable baseline (SD {sd:.1f} N)")
    i_back = max(onset, ipk - int(0.5 * fs))
    if (force[ipk] - force[i_back]) > 0.10 * (force[ipk] - base) and ipk - onset > 0.5 * fs:
        flags.append("force still rising at peak (pull too short?)")

    f0 = force[onset]
    res = {
        "trial": trial.name,
        "valid": valid,
        "fs_Hz": fs,
        "offset_N": round(offset, 1),
        "baseline_N": round(base, 1),
        "baseline_sd_N": round(sd, 2),
        "body_weight_N": round(bw, 1),
        "peak_force_N": round(float(force[ipk]), 0),
        "net_peak_force_N": round(float(force[ipk]) - bw, 0),
        "relative_peak_N_kg": round(float(force[ipk]) / mass, 1),
        "time_to_peak_s": round((ipk - onset) / fs, 3),
    }
    for ms in EPOCHS_MS:
        i = onset + int(round(ms / 1000 * fs))
        if i < len(force):
            res[f"F{ms}_N"] = round(float(force[i]), 0)
            res[f"RFD0-{ms}_N_s"] = round((float(force[i]) - f0) / (ms / 1000), 0)
    pk = {k: float(v[ipk]) for k, v in plates.items()}
    names = list(plates)
    res["peak_asym_pct"] = round(asymmetry_pct(pk[names[0]], pk[names[-1]]), 1)
    res["higher_plate"] = max(pk, key=pk.get)
    res["flags"] = "; ".join(flags)
    res["_curves"] = {"time": trial.time, "force": force, "onset": onset, "peak": ipk,
                      "bw": bw, "baseline": base, "quiet": (q.start, q.stop),
                      "plates": plates}
    return res
