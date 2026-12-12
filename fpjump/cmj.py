"""Countermovement jump (with or without arm swing)."""
from __future__ import annotations

import numpy as np

from .common import (G, asymmetry_pct, cumtrapz, flight_phases, flight_time_height,
                     movement_onset, quietest_window, zero_plates)
from .io import Trial

MAX_QUIET_SD_N = 10.0        # weighing period noisier than this is flagged
MAX_METHOD_GAP_M = 0.05      # flight-time vs impulse height disagreement flagged above 5 cm


def analyse_cmj(trial: Trial) -> dict:
    fs = trial.fs
    dt = 1.0 / fs
    plates, force, offset = zero_plates(trial.plates, fs)
    phases = flight_phases(force, fs)
    flags: list[str] = list(trial.notes)
    if not phases:
        return {"trial": trial.name, "valid": False, "flags": "no flight phase found"}

    takeoff, landing = max(phases, key=lambda p: p[1] - p[0])
    if landing >= len(force):
        flags.append("recording ends before landing")
    quiet = quietest_window(force, fs, end=takeoff)
    onset = movement_onset(force, fs, quiet, before=takeoff)
    bw = quiet.mean
    mass = bw / G

    seg = force[onset:takeoff + 1]
    acc = (seg - bw) / mass
    vel = cumtrapz(acc, dt)
    disp = cumtrapz(vel, dt)
    v_to = float(vel[-1])
    power = seg * vel

    t_flight = (landing - takeoff) / fs
    h_imp = v_to ** 2 / (2 * G) if v_to > 0 else float("nan")
    h_ft = flight_time_height(t_flight)
    ttt = (takeoff - onset) / fs

    pf = {k: float(np.max(v[onset:takeoff])) for k, v in plates.items()}
    stance = {k: float(np.mean(v[quiet.start:quiet.stop])) for k, v in plates.items()}
    names = list(trial.plates)

    if quiet.sd > MAX_QUIET_SD_N:
        flags.append(f"unsteady weighing (SD {quiet.sd:.1f} N)")
    if abs(h_ft - h_imp) > MAX_METHOD_GAP_M:
        flags.append("flight-time and impulse heights differ > 5 cm (check landing posture / take-off detection)")

    res = {
        "trial": trial.name,
        "valid": not any("ends before" in f for f in flags),
        "fs_Hz": fs,
        "offset_N": round(offset, 1),
        "body_weight_N": round(bw, 1),
        "mass_from_plate_kg": round(mass, 1),
        "weighing_sd_N": round(quiet.sd, 2),
        "takeoff_velocity_m_s": round(v_to, 3),
        "height_impulse_cm": round(h_imp * 100, 1),
        "flight_time_s": round(t_flight, 3),
        "height_flight_time_cm": round(h_ft * 100, 1),
        "time_to_takeoff_s": round(ttt, 3),
        "rsi_mod": round(h_imp / ttt, 3),
        "countermovement_depth_cm": round(-float(disp.min()) * 100, 1),
        "peak_force_N": round(float(seg.max()), 1),
        "peak_force_BW": round(float(seg.max()) / bw, 2),
        "peak_power_W": round(float(power.max()), 0),
        "peak_power_W_kg": round(float(power.max()) / mass, 1),
        "stance_split_pct": "/".join(f"{100 * stance[k] / sum(stance.values()):.0f}" for k in names),
        "peak_force_asym_pct": round(asymmetry_pct(pf[names[0]], pf[names[-1]]), 1),
        "higher_plate": max(pf, key=pf.get),
        "flags": "; ".join(flags),
    }
    res["_curves"] = {"time": trial.time, "force": force, "onset": onset, "takeoff": takeoff,
                      "landing": landing, "bw": bw, "quiet": (quiet.start, quiet.stop),
                      "vel_t": trial.time[onset:takeoff + 1], "vel": vel}
    return res
