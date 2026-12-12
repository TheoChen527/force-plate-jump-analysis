"""Drop jump: contact time, flight-time jump height and reactive strength index.

The athlete steps off a box onto the plates, so the recording starts unloaded.
Touchdown velocity is not measured, so jump height comes from flight time
only (the impulse-momentum method is not applicable without it).
"""
from __future__ import annotations

import numpy as np

from .common import (G, asymmetry_pct, flight_phases, flight_time_height,
                     quietest_window, zero_plates)
from .io import Trial

CONTACT_THRESHOLD_N = 20.0
LONG_CONTACT_S = 0.35   # contacts longer than this are flagged (deep / slow, not reactive)


def analyse_dropjump(trial: Trial, mass_kg: float | None = None,
                     contact_threshold: float = CONTACT_THRESHOLD_N) -> dict:
    fs = trial.fs
    plates, force, offset = zero_plates(trial.plates, fs)
    flags: list[str] = list(trial.notes)
    on = np.flatnonzero(force > contact_threshold)
    if not len(on):
        return {"trial": trial.name, "valid": False, "flags": "no contact found"}
    contact = int(on[0])
    if contact == 0:
        flags.append("recording starts with load on the plate (stepped off box early?)")
    later = [p for p in flight_phases(force, fs) if p[0] > contact]
    if not later:
        return {"trial": trial.name, "valid": False, "flags": "no flight after contact"}
    takeoff, landing = later[0]
    ct = (takeoff - contact) / fs
    tf = (landing - takeoff) / fs
    h = flight_time_height(tf)

    bw = None
    if mass_kg:
        bw = mass_kg * G
    elif len(force) - landing > 1.2 * fs:
        q = quietest_window(force[landing:], fs)
        if q.sd < 15:
            bw = q.mean
    if bw is None:
        flags.append("no body weight (give --mass or record 1 s quiet stance after landing)")
    if ct > LONG_CONTACT_S:
        flags.append(f"long contact ({ct:.2f} s): not a reactive drop jump")
    if landing >= len(force):
        flags.append("recording ends before landing")

    contact_seg = force[contact:takeoff]
    pk = float(contact_seg.max())
    pf = {k: float(v[contact:takeoff].max()) for k, v in plates.items()}
    names = list(plates)
    res = {
        "trial": trial.name,
        "valid": "recording ends before landing" not in flags,
        "fs_Hz": fs,
        "offset_N": round(offset, 1),
        "contact_time_s": round(ct, 3),
        "flight_time_s": round(tf, 3),
        "height_flight_time_cm": round(h * 100, 1),
        "rsi": round(h / ct, 2),
        "peak_force_N": round(pk, 0),
        "peak_force_BW": round(pk / bw, 2) if bw else None,
        "body_weight_N": round(bw, 1) if bw else None,
        "peak_force_asym_pct": round(asymmetry_pct(pf[names[0]], pf[names[-1]]), 1),
        "higher_plate": max(pf, key=pf.get),
        "flags": "; ".join(flags),
    }
    res["_curves"] = {"time": trial.time, "force": force, "contact": contact,
                      "takeoff": takeoff, "landing": landing, "bw": bw}
    return res
