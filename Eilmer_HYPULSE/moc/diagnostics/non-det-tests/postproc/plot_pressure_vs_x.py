#!/usr/bin/env python3
"""
plot_pressure_vs_x.py

Purpose
-------
Generate a publication-quality plot of pressure vs position (p vs x) in the
same visual style used for the residual plots.

Input formats supported
-----------------------
1) Eilmer-style whitespace ".data" file (>= 20 columns):
   col 1 -> x (pos.x), col 9 -> p (Pa) [0-based: 0 and 8]
2) CSV file with columns: x[m], p[Pa] (and optionally T[K], u[m/s], x_contact[m])

Configuration
-------------
Edit the CONFIG block below to point to your files, labels, and output paths.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter


# ==========================
# CONFIG (edit in-file)
# ==========================
# Define one or more series to plot. Supported kinds: "data" (Eilmer .data) or "csv".
SERIES: List[Dict] = [
    {
        "path": Path("profile_1300.data"),
        "kind": "data",                     # "data" for Eilmer .data, "csv" for CSV profile
        "label": "Eilmer profile (t=1.6ms)",   # legend label
    },
    # You can add more series like:
    # {"path": Path("driver_profile.csv"), "kind": "csv", "label": "CSV profile"},
]

OUT_BASE = Path("pressure_vs_x")  # Output base filename (no extension)
FIGSIZE = (7.0, 4.0)                        # inches
APPLY_CONTACT_LINE = True                   # If any CSV series has a scalar x_contact[m], draw a vertical line


# ==========================
# Data structures & I/O
# ==========================
@dataclass
class Profile:
    x: np.ndarray      # [m]
    p: np.ndarray      # [Pa]
    x_contact: Optional[float] = None  # optional contact position (scalar)


def read_csv_profile(path: Path) -> Profile:
    """Read CSV profile: requires x[m], p[Pa]; x_contact[m] optional (scalar or series)."""
    df = pd.read_csv(path)
    for col in ("x[m]", "p[Pa]"):
        if col not in df.columns:
            raise ValueError(f"CSV file {path} missing required column {col!r}")
    x = df["x[m]"].to_numpy(dtype=float)
    p = df["p[Pa]"].to_numpy(dtype=float)

    x_contact = None
    if "x_contact[m]" in df.columns:
        vals = df["x_contact[m]"].to_numpy(dtype=float)
        if np.allclose(vals, vals[0]):
            x_contact = float(vals[0])

    return Profile(x=x, p=p, x_contact=x_contact)


def read_eilmer_data_profile(path: Path) -> Profile:
    """Read Eilmer .data profile (whitespace, >=20 columns).
       Assumes:
         col 1 -> x (index 0), col 9 -> p (index 8) [Pa].
    """
    df = pd.read_csv(path, delim_whitespace=True, comment="#", header=None)
    if df.shape[1] < 20:
        raise ValueError(f"Expected at least 20 columns in {path.name}; got {df.shape[1]}")
    x = df.iloc[:, 0].to_numpy(dtype=float)
    p = df.iloc[:, 8].to_numpy(dtype=float)
    return Profile(x=x, p=p, x_contact=None)


# ==========================
# Plotting helpers
# ==========================
def _apply_axis_style(ax, ylabel: str):
    ax.grid(True, which="major", linestyle="--", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("x [m]")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))


def make_figure(profiles: List[Profile], labels: List[str], outbase: Path):
    plt.rcParams.update({
        "figure.figsize": (FIGSIZE[0], FIGSIZE[1]),
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "lines.linewidth": 1.8,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })

    fig, ax = plt.subplots(figsize=FIGSIZE)

    # Plot each series
    for prof, lab in zip(profiles, labels):
        ax.plot(prof.x, prof.p, label=lab)

    _apply_axis_style(ax, ylabel="Pressure, p [Pa]")
    if len(labels) > 1:
        ax.legend(loc="best")

    # Optional contact line: draw if any CSV-sourced profile provided a scalar x_contact
    if APPLY_CONTACT_LINE:
        # Pick the first available contact line that lies within x-range
        for prof in profiles:
            if prof.x_contact is not None:
                xc = prof.x_contact
                x_min = min([np.nanmin(p.x) for p in profiles if p.x.size])
                x_max = max([np.nanmax(p.x) for p in profiles if p.x.size])
                if np.isfinite(xc) and (x_min <= xc <= x_max):
                    ax.axvline(xc, linestyle=":", linewidth=1.0)
                    ax.text(xc, 0.98, "contact", transform=ax.get_xaxis_transform(),
                            va="top", ha="left", rotation=90)
                    break  # draw only once

    png_path = outbase.with_suffix(".png")
    pdf_path = outbase.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png_path)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[OK] Wrote: {png_path}")
    print(f"[OK] Wrote: {pdf_path}")


# ==========================
# Main
# ==========================
def main():
    if not SERIES:
        print("[ERROR] No input series configured.")
        return

    profiles: List[Profile] = []
    labels: List[str] = []

    for item in SERIES:
        path = Path(item["path"])
        if not path.exists():
            print(f"[WARN] Skipping missing file: {path}")
            continue
        kind = str(item.get("kind", "data")).lower()
        label = str(item.get("label", path.name))
        try:
            if kind == "csv":
                prof = read_csv_profile(path)
            elif kind == "data":
                prof = read_eilmer_data_profile(path)
            else:
                print(f"[WARN] Unknown kind={kind!r} for {path}; skipping")
                continue
            profiles.append(prof)
            labels.append(label)
        except Exception as e:
            print(f"[WARN] Failed to read {path}: {e}")

    if not profiles:
        print("[ERROR] No valid profiles to plot.")
        return

    make_figure(profiles, labels, OUT_BASE)


if __name__ == "__main__":
    main()
