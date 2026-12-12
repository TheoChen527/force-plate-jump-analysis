"""Load PASCO Capstone force-plate exports (.csv / .xlsx).

Capstone exports put every run side by side. Each run is a block of columns
that starts with a time column, followed by the channels of each plate
(beam forces and, when enabled, a "Vertical Force" column). The exact header
text depends on the Capstone version and language, so the parser works on
keywords instead of fixed names:

* a column whose header contains "time" starts a new run block;
* plates inside a block are identified by a serial-like token (e.g. "824-834")
  when present, otherwise the remaining columns are split evenly between the
  plates in the order they appear;
* inside a plate, a header containing "vertical" is the total vertical force;
  every other column is treated as a beam (load cell) channel. Where the
  vertical-force column is empty, the sum of the beams is used instead.

Header text may span several rows above the first numeric row; all rows are
joined per column before matching.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

SERIAL_RE = re.compile(r"\b(\d{2,4}-\d{2,4})\b")


@dataclass
class Trial:
    """One run: time vector and the vertical force of each plate (N)."""

    name: str
    time: np.ndarray
    plates: dict[str, np.ndarray]
    notes: list[str] = field(default_factory=list)

    @property
    def fs(self) -> float:
        dt = np.median(np.diff(self.time))
        return float(round(1.0 / dt))

    @property
    def total(self) -> np.ndarray:
        return np.sum(list(self.plates.values()), axis=0)


def _read_raw(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, header=None, dtype=object)
    return pd.read_csv(path, header=None, dtype=object, sep=None, engine="python")


def _is_number(x) -> bool:
    try:
        float(str(x).replace(",", "."))
        return str(x).strip() != "" and str(x).lower() != "nan"
    except ValueError:
        return False


def _split_header(raw: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    first_data = None
    for i in range(min(len(raw), 50)):
        row = raw.iloc[i]
        filled = row.dropna()
        if len(filled) and all(_is_number(v) for v in filled):
            first_data = i
            break
    if first_data is None:
        raise ValueError("No numeric data rows found")
    head = raw.iloc[:first_data].fillna("").astype(str)
    headers = [" ".join(h for h in head[c] if h).strip() for c in raw.columns]
    data = raw.iloc[first_data:].apply(pd.to_numeric, errors="coerce")
    return headers, data


def _plate_groups(headers: list[str], cols: list[int], n_plates: int) -> dict[str, list[int]]:
    serials = [SERIAL_RE.search(headers[c]) for c in cols]
    if all(serials):
        groups: dict[str, list[int]] = {}
        for c, m in zip(cols, serials):
            groups.setdefault(m.group(1), []).append(c)
        return groups
    if len(cols) % n_plates:
        raise ValueError(f"Cannot split {len(cols)} channels into {n_plates} plates")
    k = len(cols) // n_plates
    return {f"plate{i + 1}": cols[i * k:(i + 1) * k] for i in range(n_plates)}


def load_capstone(path: str | Path, n_plates: int = 2) -> list[Trial]:
    """Return one :class:`Trial` per run found in a Capstone export."""
    path = Path(path)
    headers, data = _split_header(_read_raw(path))
    time_cols = [i for i, h in enumerate(headers) if "time" in h.lower() and "date" not in h.lower()]
    if not time_cols:
        raise ValueError("No time column found")
    bounds = time_cols + [len(headers)]
    trials = []
    for r, (t0, t1) in enumerate(zip(bounds[:-1], bounds[1:])):
        chan = [c for c in range(t0 + 1, t1) if "date" not in headers[c].lower() and data[c].notna().any()]
        if not chan:
            continue
        time = data[t0].to_numpy(float)
        valid = ~np.isnan(time)
        notes: list[str] = []
        plates = {}
        for pname, pcols in _plate_groups(headers, chan, n_plates).items():
            vf = [c for c in pcols if "vertical" in headers[c].lower()]
            beams = [c for c in pcols if c not in vf]
            beam_sum = data[beams].to_numpy(float).sum(axis=1) if beams else None
            if vf:
                f = data[vf[0]].to_numpy(float)
                missing = np.isnan(f) & valid
                if missing.any() and beam_sum is not None:
                    f = np.where(missing, beam_sum, f)
                    notes.append(f"{pname}: {missing.sum()} empty vertical-force samples filled with beam sum")
            else:
                f = beam_sum
            plates[pname] = f
        m = re.search(r"run\s*#?\s*(\d+)", headers[t0], re.I)
        name = f"Run {m.group(1)}" if m else f"Run {r + 1}"
        for k in plates:
            valid &= ~np.isnan(plates[k])
        trials.append(Trial(name, time[valid], {k: v[valid] for k, v in plates.items()}, notes))
    return trials
