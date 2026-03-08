
#!/usr/bin/env python3
"""
state_variable_comparison_manual_eilmer_v3.py
---------------------------------------------
Adds:
  • CONFIG: THEORETICAL_SOUND_SPEED — optional per-shot scalars for a_th to overlay on the 'a' plot.
  • CONFIG: DRIVER_LENGTH_M (default for all shots) and DRIVER_LENGTHS (per-shot overrides).
  • X-axis is limited to [0, driver_length] for each subplot.

Retains:
  • Manual Eilmer inputs (u, a, rho).
  • L1d reader for tindx=0 values from slug-0000-cells.data.
  • Pitot3 manual inputs.

Outputs:
  ./figs/state_u.(png|pdf), ./figs/state_a.(png|pdf), ./figs/state_rho.(png|pdf)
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
# CONFIG: driver length (x-axis span)
# If DRIVER_LENGTHS has an entry for a shot, it overrides DRIVER_LENGTH_M.
# --------------------
DRIVER_LENGTH_M: float = 2.5  # default applied to all shots unless overridden
DRIVER_LENGTHS: Dict[str, float] = {
    "shot68": 2.44 + 9.804,
    "shot75": 2.44 + 10.117,
    "shot90": 2.44 + 9.804,
    "shot93": 2.44 + 7.68,
}

def driver_length_for(shot: str) -> float:
    return float(DRIVER_LENGTHS.get(shot, DRIVER_LENGTH_M))

# --------------------
# CONFIG: manual Eilmer values (scalars, tindx=0)
# Units: u [J/kg], a [m/s], rho [kg/m^3]
# --------------------
EILMER_MANUAL: Dict[str, Dict[str, float]] = {
    # Example placeholders; replace with your values.
    "shot68": {"u": 7.28607e6, "a": 1.3300e3, "rho": 2.30108e1},
    "shot75": {"u": 3.028e6,  "a": 1.0930e3, "rho": 1.560e1},
    "shot90": {"u": 3.9106e6, "a": 1.14886e3,"rho": 1.7924e1},
    "shot93": {"u": 3.9161e6, "a": 1.14912e3,"rho": 1.777944e1},
}

# --------------------
# CONFIG: optional manual x-grid for Eilmer lines (per shot)
# If omitted for a shot, the L1d xmid (clipped to driver length) is used if available,
# else a default np.linspace(0, L_driver, 500).
# --------------------
EILMER_XGRID_MANUAL: Dict[str, np.ndarray] = {
    # "shot68": np.linspace(0.0, 2.5, 800),
}

# --------------------
# CONFIG: theoretical sound speed overlay (only used on the 'a' plot)
# Provide per-shot scalar values for theoretical a (m/s). If a shot is omitted,
# no theory curve is drawn for that subplot.
# --------------------
THEORETICAL_SOUND_SPEED: Dict[str, float] = {
    "shot68": 1333.0,
    "shot75": 1093.0,
    "shot90": 1148.0,
    "shot93": 1148.0,
}

# --------------------
# CONFIG: Pitot3 manual values
# You can compute u from h, p, rho using h_to_u() if helpful.
# --------------------
def h_to_u(h: float, p: float, rho: float) -> float:
    return h - p * (1.0 / rho)

PITOT3_STATES: Dict[str, Dict[str, float]] = {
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
    xgrid = data[:, have.index("xmid")] if "xmid" in have else None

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
    L = driver_length_for(shot)
    if shot in EILMER_XGRID_MANUAL:
        xg = np.asarray(EILMER_XGRID_MANUAL[shot], dtype=float)
        return xg[(xg >= 0.0) & (xg <= L)]
    if fallback_l1d_x is not None:
        xg = np.asarray(fallback_l1d_x, dtype=float)
        return xg[(xg >= 0.0) & (xg <= L)]
    return np.linspace(0.0, L, 500)

# --------------------
# Plotting
# --------------------
def plot_grid_for_var(varname: str, ylabel: str, fname_stub: str):
    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE, sharex=False, sharey=False)
    axes = axes.ravel()
    for i, shot in enumerate(SHOTS):
        ax = axes[i]
        ax.grid(True, which="both", alpha=0.25)
        ax.tick_params(axis="both", labelsize=10)

        # Scalars
        e_val = get_eilmer_scalar(shot, varname)
        l_val, l_x = get_l1d_scalar_and_x(shot, varname)
        p_val = get_pitot3_scalar(shot, varname)

        # X-grid limited to driver length
        xgrid = xgrid_for_shot(shot, l_x)
        L = driver_length_for(shot)
        ax.set_xlim(0.0, L)

        # Plot series as horizontal lines if available
        labels = []
        if e_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, e_val, dtype=float), lw=1.9, label="Eilmer")
            labels.append("Eilmer")
        if p_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, p_val, dtype=float), lw=1.9, linestyle="--", label="Pitot3")
            labels.append("Pitot3")
        if l_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, l_val, dtype=float), lw=1.9, linestyle=":", label="L1d")
            labels.append("L1d")

        # Theoretical sound speed overlay for 'a' only
        if varname == "a":
            a_th = THEORETICAL_SOUND_SPEED.get(shot, None)
            if a_th is not None:
                ax.plot(xgrid, np.full_like(xgrid, a_th, dtype=float),
                        lw=1.6, linestyle="dashdot", label="a (theory)")
                labels.append("a (theory)")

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
    plot_grid_for_var("u",   ylabel="u (J/kg)",           fname_stub="u")
    plot_grid_for_var("a",   ylabel="a (m/s)",            fname_stub="a")
    plot_grid_for_var("rho", ylabel=r"$\rho$ (kg/m$^3$)", fname_stub="rho")

if __name__ == "__main__":
    main()
