
#!/usr/bin/env python3
"""
state_variable_comparison_manual_eilmer.py
------------------------------------------
Generates three figures (u, a, rho), each with a 2×2 grid of subplots for
shots: shot68, shot75, shot90, shot93. Each subplot shows three curves:
Eilmer (manual inputs), Pitot3 (manual inputs), and L1d (read from CSV-like
'cells.data' with tindx=0). Because tindx=0 states are constant, each curve is
plotted as a horizontal line across x.

WHAT YOU EDIT (search for "CONFIG:"):
- CONFIG: SHOTS                       -> which four shot names to plot
- CONFIG: EILMER_MANUAL               -> per-shot scalar values for u, a, rho
- CONFIG: EILMER_XGRID_MANUAL (opt.)  -> optional x-grid per shot for Eilmer lines
- CONFIG: PITOT3_STATES               -> per-shot scalar values for u, a, rho
- CONFIG: L1D_FILE_TMPL               -> path template for slug-0000-cells.data
- CONFIG: PLOTTING                    -> style, optional y-limits per variable

If EILMER_XGRID_MANUAL is not provided for a shot, the code uses the L1d xmid
vector if available (preferred), otherwise a default linspace.

Outputs:
- ./figs/state_u.(png|pdf)
- ./figs/state_a.(png|pdf)
- ./figs/state_rho.(png|pdf)
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

# --------------------
# CONFIG: shots
# --------------------
SHOTS = ["shot68", "shot75", "shot90", "shot93"]

# --------------------
# CONFIG: manual Eilmer values (scalars, tindx=0)
# Units: u [J/kg], a [m/s], rho [kg/m^3]
# --------------------
EILMER_MANUAL: Dict[str, Dict[str, float]] = {
    # Example placeholders; replace with your values.
    "shot68": {"u": 7.28607e6, "a": 1.3300e3, "rho": 2.294e1},
    "shot75": {"u": 3.028e6, "a": 1.093e3, "rho": 1.56e1},
    "shot90": {"u": 3.9106e6, "a": 1.14886e3, "rho": 17.924},
    "shot93": {"u": 3.9161e6, "a": 1.14912e3, "rho": 17.77944},
}

# --------------------
# CONFIG: optional manual x-grid for Eilmer lines (per shot)
# If omitted for a shot, the L1d xmid is used if available,
# else a default np.linspace(0, 1, 500).
# --------------------
EILMER_XGRID_MANUAL: Dict[str, np.ndarray] = {
    # "shot68": np.linspace(0.0, 2.5, 800),
}

# --------------------
# CONFIG: Pitot3 manual values
# You can compute u from h, p, rho using h_to_u() if helpful.
# --------------------
def h_to_u(h: float, p: float, rho: float) -> float:
    return h - p * (1.0 / rho)

PITOT3_STATES: Dict[str, Dict[str, float]] = {
    # Example values you provided earlier; change as needed.
    "shot68": {"u": h_to_u(8.55e6, 34.76e6, 22.90), "a": 1333.0, "rho": 22.90},
    "shot75": {"u": h_to_u(3.01e6, 15.07e6, 14.31), "a": 1230.0, "rho": 14.31},
    "shot90": {"u": h_to_u(3.65e6, 19.26e6, 16.02), "a": 1295.0, "rho": 16.02},
    "shot93": {"u": h_to_u(3.65e6, 19.61e6, 16.31), "a": 1295.0, "rho": 16.31},
}

# --------------------
# CONFIG: L1d file template (tindx=0)
# --------------------
L1D_FILE_TMPL = "./{shot}/l1d/state_variables/slug-0000-cells.data"

# --------------------
# CONFIG: plotting
# --------------------
FIGSIZE = (10.5, 8.0)  # per figure
DPI = 300
OUTDIR = Path("./figs")
OUTDIR.mkdir(parents=True, exist_ok=True)

# Optional y-limits per variable (None -> autoscale)
YLIMS = {
    "u": None,        # e.g., (0.0, 1.0e7)
    "a": None,        # e.g., (1000, 2000)
    "rho": None,      # e.g., (10, 30)
}

# --------------------
# L1d reader (slug-0000-cells.data, tindx=0)
# --------------------
def get_l1d_scalar_and_x(shot: str, var: str) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """
    Reads the first row value (tindx=0) for 'var' and the full xmid column to build an x-grid.
    Expected header includes names such as: xmid, rho, u, a, ...
    """
    fpath = Path(L1D_FILE_TMPL.format(shot=shot))
    if not fpath.exists():
        print(f"[L1D] Missing: {fpath}")
        return None, None

    # Header lines:
    # line 1: "# xmid volume vel L_bar rho p T u a ..."
    # line 2: "# tindx 0"
    with fpath.open("r") as f:
        header = f.readline().strip("# \n").split()
        _ = f.readline()  # "# tindx 0" (ignored)

    try:
        data = np.loadtxt(str(fpath), comments="#")
    except Exception as e:
        print(f"[L1D] Could not load {fpath}: {e}")
        return None, None

    have = header
    if "xmid" not in have:
        print(f"[L1D] 'xmid' column not found in {fpath}. Header: {have}")
        xgrid = None
    else:
        xgrid = data[:, have.index("xmid")]

    if var not in have:
        print(f"[L1D] '{var}' not found in {fpath}. Header: {have}")
        return None, xgrid

    val = float(data[0, have.index(var)])
    return val, xgrid

# --------------------
# Manual getters
# --------------------
def get_eilmer_scalar(shot: str, var: str) -> Optional[float]:
    d = EILMER_MANUAL.get(shot, {})
    return d.get(var, None)

def get_pitot3_scalar(shot: str, var: str) -> Optional[float]:
    d = PITOT3_STATES.get(shot, {})
    return d.get(var, None)

def xgrid_for_shot(shot: str, fallback_l1d_x: Optional[np.ndarray]) -> np.ndarray:
    if shot in EILMER_XGRID_MANUAL:
        xg = EILMER_XGRID_MANUAL[shot]
        return np.asarray(xg, dtype=float)
    if fallback_l1d_x is not None:
        return np.asarray(fallback_l1d_x, dtype=float)
    return np.linspace(0.0, 1.0, 500)

# --------------------
# Plotting
# --------------------
def plot_grid_for_var(varname: str, ylabel: str, fname_stub: str):
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=False, sharey=False)
    axes = axes.ravel()
    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)
        ax.tick_params(axis="both", labelsize=10)

    for i, shot in enumerate(SHOTS):
        ax = axes[i]

        # Gather scalars
        e_val = get_eilmer_scalar(shot, varname)
        l_val, l_x = get_l1d_scalar_and_x(shot, varname)
        p_val = get_pitot3_scalar(shot, varname)

        # Build x-grid
        xgrid = xgrid_for_shot(shot, l_x)

        labels = []
        if e_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, e_val, dtype=float), lw=1.8, label="Eilmer")
            labels.append("Eilmer")
        if p_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, p_val, dtype=float), lw=1.8, linestyle="--", label="Pitot3")
            labels.append("Pitot3")
        if l_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, l_val, dtype=float), lw=1.8, linestyle=":", label="L1d")
            labels.append("L1d")

        ax.set_title(shot, fontsize=12, pad=8)
        ax.set_xlabel("x (m)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)

        if YLIMS.get(varname):
            ax.set_ylim(*YLIMS[varname])

        if labels:
            ax.legend(loc="center right", frameon=False, fontsize=10)
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")

    fig.suptitle(f"{varname} comparison (Eilmer vs Pitot3 vs L1d)", fontsize=14, y=0.98)
    fig.tight_layout()
    out_png = OUTDIR / f"state_{fname_stub}.png"
    out_pdf = OUTDIR / f"state_{fname_stub}.pdf"
    fig.savefig(out_png, dpi=DPI, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] Wrote {out_png} and {out_pdf}")

def main():
    plot_grid_for_var("u", ylabel="u (J/kg)", fname_stub="u")
    plot_grid_for_var("a", ylabel="a (m/s)", fname_stub="a")
    plot_grid_for_var("rho", ylabel=r"$\rho$ (kg/m$^3$)", fname_stub="rho")

if __name__ == "__main__":
    main()
