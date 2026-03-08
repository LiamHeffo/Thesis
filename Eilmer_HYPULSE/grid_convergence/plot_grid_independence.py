#!/usr/bin/env python3
"""
Grid-independence figure: primary shock speed vs distance (x) and % difference vs finest grid.

Assumptions
-----------
- Root directory contains subfolders named exactly: "2e3", "3e3", "8e3", "3e4".
- Each subfolder contains "pressure_jump_per_sensor.csv" with columns:
    * "x_m"          : distance coordinate (m)
    * "Us_calc_mps"  : primary shock speed (m/s)
- The finest grid is "3e4" and is used as the reference for % difference plots.
- x locations may not match perfectly between folders; we interpolate the reference
  onto each comparison's x-grid before computing percentage differences.

Outputs
-------
- Saves a high-resolution (dpi=800) PNG figure to:
    "grid_independence_shock_speed.png"
- Also saves a PDF alongside it for vector-friendly publication:
    "grid_independence_shock_speed.pdf"
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================
# CONFIG — EDIT HERE
# ==========================
ROOT_DIR = Path(".")            # folder containing '2e3', '3e3', '8e3', '3e4'
SUBFOLDERS = ["2e3", "3e3", "8e3", "3e4"]
CSV_NAME = "pressure_jump_per_sensor.csv"
X_COL = "x_m"
U_COL = "Us_calc_mps"
REF_NAME = "3e4"                # finest grid for % diff baseline
OUT_PNG = "grid_independence_shock_speed.png"
OUT_PDF = "grid_independence_shock_speed.pdf"

# Plot appearance
LINEWIDTH = 1.4
MARKER_SIZE = 3.5
CAPTION_A = "(a)"
CAPTION_B = "(b)"


def _load_one(folder: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load (x, U) from the csv file in a given folder."""
    csv_path = folder / CSV_NAME
    if not csv_path.exists():
        raise FileNotFoundError(f"Missing file: {csv_path}")
    df = pd.read_csv(csv_path)
    if X_COL not in df.columns or U_COL not in df.columns:
        missing = {X_COL, U_COL} - set(df.columns)
        raise KeyError(f"Columns {missing} not found in {csv_path}")
    x = np.asarray(df[X_COL], dtype=float)
    u = np.asarray(df[U_COL], dtype=float)
    # Sort by x to ensure monotone grids (important for interpolation & plotting aesthetics)
    order = np.argsort(x)
    return x[order], u[order]


def load_all(root: Path, subfolders: list[str]) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for name in subfolders:
        folder = (root / name).resolve()
        x, u = _load_one(folder)
        data[name] = (x, u)
    return data


def percent_diff_vs_ref(x: np.ndarray, u: np.ndarray, x_ref: np.ndarray, u_ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute percent difference relative to the reference series:
        100 * (u - u_ref_interp) / u_ref_interp
    The reference is interpolated onto x with np.interp (linear).
    """
    # Ensure reference x is strictly increasing for interp (we sorted earlier)
    u_ref_interp = np.interp(x, x_ref, u_ref)
    with np.errstate(divide="ignore", invalid="ignore"):
        pdiff = 100.0 * (u - u_ref_interp) / u_ref_interp
    return x, pdiff


def main() -> int:
    # ---- Load data
    data = load_all(ROOT_DIR, SUBFOLDERS)
    print(f"Loaded data for grids: {list(data.keys())}")
    if REF_NAME not in data:
        raise ValueError(f"Reference '{REF_NAME}' not loaded. Check SUBFOLDERS={SUBFOLDERS}.")

    x_ref, u_ref = data[REF_NAME]

    # ---- Build figure (2x1 stacked)
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(6.8, 7.8), dpi=800, constrained_layout=False)
    ax_top, ax_bot = axes

    # Top plot: absolute Us vs x
    for name in SUBFOLDERS:
        x, u = data[name]
        print(f"Plotting grid {name} with {len(x)} points.")
        ax_top.plot(x, u, marker='o', markersize=MARKER_SIZE, linewidth=LINEWIDTH, label=name)

    ax_top.set_xlabel("Distance, x (m)")
    ax_top.set_ylabel(r"Primary shock speed, $U_s$ (m/s)")
    ax_top.set_title("Shock speed convergence by grid resolution", pad=10.0)
    ax_top.grid(True, which="both", linewidth=0.6, alpha=0.4)
    ax_top.minorticks_on()
    # Legend outside/inside depending on data density
    ax_top.legend(title="Cells", ncol=4, frameon=True, fontsize=8, title_fontsize=9, loc="best")

    # Subplot label
    ax_top.text(0.01, 1.08, CAPTION_A, transform=ax_top.transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    # Bottom plot: % difference vs finest (3e4) for lower three
    compare = [n for n in SUBFOLDERS if n != REF_NAME]
    for name in compare:
        print(f"Computing % difference for grid {name} vs {REF_NAME}.")
        x, u = data[name]
        xd, pdiff = percent_diff_vs_ref(x, u, x_ref, u_ref)
        print(f"  - {name}: min %diff={np.nanmin(pdiff):.3f}, max %diff={np.nanmax(pdiff):.3f}")
        ax_bot.plot(xd, pdiff, marker='o', markersize=MARKER_SIZE, linewidth=LINEWIDTH, label=f"{name} vs {REF_NAME}")

    ax_bot.axhline(0.0, linewidth=1.0)
    ax_bot.set_xlabel("Distance, x (m)")
    ax_bot.set_ylabel(r"Percent difference vs. 3e4 (%)")
    ax_bot.set_title("Percentage difference relative to finest grid", pad=10.0)
    ax_bot.grid(True, which="both", linewidth=0.6, alpha=0.4)
    ax_bot.minorticks_on()
    ax_bot.legend(ncol=3, frameon=True, fontsize=8, loc="best")

    # Subplot label
    ax_bot.text(0.01, 1.08, CAPTION_B, transform=ax_bot.transAxes, va="top", ha="left", fontsize=11, fontweight="bold")

    # Shared layout polish
    plt.tight_layout()

    # Save high-res outputs
    fig.savefig(OUT_PNG, dpi=800, bbox_inches="tight")
    fig.savefig(OUT_PDF, bbox_inches="tight")

    print(f"Saved figure: {OUT_PNG}")
    print(f"Saved figure: {OUT_PDF}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        raise