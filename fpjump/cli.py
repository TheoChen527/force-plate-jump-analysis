"""Command line: fpjump {cmj,dj,imtp} FILE [FILE ...] [--mass KG] [--out DIR]"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from .cmj import analyse_cmj
from .dropjump import analyse_dropjump
from .imtp import analyse_imtp
from .io import load_capstone
from .plots import plot_trial


def analyse_file(test: str, path: Path, mass: float | None = None) -> list[dict]:
    out = []
    for trial in load_capstone(path):
        if test == "cmj":
            r = analyse_cmj(trial)
        elif test == "dj":
            r = analyse_dropjump(trial, mass_kg=mass)
        else:
            r = analyse_imtp(trial, mass_kg=mass)
        r = {"file": path.name, **r}
        out.append(r)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="fpjump", description="Dual force-plate CMJ / drop jump / IMTP analysis")
    p.add_argument("test", choices=["cmj", "dj", "imtp"], help="cmj also covers CMJ with arm swing")
    p.add_argument("files", nargs="+", type=Path, help="PASCO Capstone .csv or .xlsx exports")
    p.add_argument("--mass", type=float, help="body mass from a scale (kg); used for DJ BW and IMTP baseline check")
    p.add_argument("--out", type=Path, default=Path("results"), help="output folder (default: results)")
    p.add_argument("--no-plots", action="store_true")
    a = p.parse_args(argv)

    rows = []
    for f in a.files:
        for r in analyse_file(a.test, f, a.mass):
            if "_curves" in r and not a.no_plots:
                slug = re.sub(r"\W+", "_", f"{f.stem}_{r['trial']}").strip("_")
                plot_trial(a.test, r, a.out / "plots" / f"{a.test}_{slug}.png")
            r.pop("_curves", None)
            rows.append(r)
    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    csv = a.out / f"{a.test}_summary.csv"
    df.to_csv(csv, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 12):
        print(df.drop(columns=["flags"], errors="ignore").to_string(index=False))
    bad = df[df["flags"].fillna("") != ""]
    for _, r in bad.iterrows():
        print(f"! {r['file']} {r['trial']}: {r['flags']}")
    print(f"\nSummary: {csv}")


if __name__ == "__main__":
    main()
