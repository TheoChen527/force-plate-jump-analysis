"""Force-time figures with the detected events marked."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK, MUTED, ACCENT, WARN = "#1f2933", "#7b8794", "#2563eb", "#d97706"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e4e7eb", linewidth=0.8)
    ax.set_xlabel("Time (s)")


def _event(ax, t, label, color=MUTED):
    ax.axvline(t, color=color, linestyle="--", linewidth=1)
    ax.annotate(label, (t, 1), xycoords=("data", "axes fraction"), rotation=90,
                va="top", ha="right", fontsize=8, color=color)


def plot_trial(test: str, res: dict, out: Path) -> Path:
    c = res["_curves"]
    t, f = c["time"], c["force"]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=150)
    if test == "imtp":
        for name, v in c["plates"].items():
            ax.plot(t, v, linewidth=1, alpha=0.6, label=name)
    ax.plot(t, f, color=ACCENT, linewidth=1.4, label="total")
    if c.get("bw"):
        ax.axhline(c["bw"], color=MUTED, linewidth=0.8)
    if test == "cmj":
        _event(ax, t[c["onset"]], "onset")
        _event(ax, t[c["takeoff"]], "take-off")
        if c["landing"] < len(t):
            _event(ax, t[c["landing"]], "landing")
        sub = (f"h impulse {res['height_impulse_cm']} cm | h flight {res['height_flight_time_cm']} cm"
               f" | RSImod {res['rsi_mod']}")
    elif test == "dj":
        _event(ax, t[c["contact"]], "contact")
        _event(ax, t[c["takeoff"]], "take-off")
        if c["landing"] < len(t):
            _event(ax, t[c["landing"]], "landing")
        sub = f"CT {res['contact_time_s']} s | h {res['height_flight_time_cm']} cm | RSI {res['rsi']}"
    else:
        _event(ax, t[c["onset"]], "onset")
        _event(ax, t[c["peak"]], "peak", ACCENT)
        sub = f"peak {res['peak_force_N']:.0f} N | {res['relative_peak_N_kg']} N/kg | asym {res['peak_asym_pct']} %"
    status = "" if res["valid"] else "  [INVALID]"
    _style(ax, f"{test.upper()} {res['trial']}{status}\n{sub}")
    ax.set_ylabel("Vertical force (N)")
    if test == "imtp":
        ax.legend(frameon=False, fontsize=8, loc="center right")
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    return out
