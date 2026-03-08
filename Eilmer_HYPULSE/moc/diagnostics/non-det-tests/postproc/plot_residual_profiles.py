#!/usr/bin/env python3
"""
plot_residual_profiles.py

Purpose
-------
Compute and plot residuals (profile_B - profile_A) for Temperature and Pressure
at matched x-locations from two profile files.

Column assumptions:
- CSV profile has columns: x[m], p[Pa], T[K], (optional) u[m/s], (optional) x_contact[m]
  (e.g., "driver_profile.csv")
- Eilmer-style whitespace ".data" profile with (at least) 20 columns where:
    col 1  -> x (pos.x)
    col 9  -> p (pressure, Pa)
    col 20 -> T (temperature, K)

Figure
------
Creates a 2×2 figure:
- Column 1: full-scale residuals (top: ΔT, bottom: Δp)
- Column 2: median-limited residuals (top: ΔT, bottom: Δp)
  where y-limits are set to ±(median residual magnitude).
  (By default, we use the median of |residual| for a meaningful scale; toggle below.)

Residual definition:
    residual = (B - A) evaluated on A's x-grid (B interpolated linearly onto A.x).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, ScalarFormatter


# ==========================
# CONFIG (edit in-file)
# ==========================
CSV_PATH  = Path("driver_profile.csv")
DATA_PATH = Path("profile_1600.data")

LABEL_A = "MoC profile"
LABEL_B = "Eilmer profile"

OUT_BASE = Path("residuals_temp_pressure_2x2")

# Median-limit settings
# If True: y-limit uses median(|residual|); else uses abs(median(residual)).
USE_ABS_MEDIAN = True
# Minimum y-limits (to avoid degenerate axes when the median ~ 0).
MIN_YLIM_T = 1.0   # [K]
MIN_YLIM_P = 1e3   # [Pa]

# Visual settings
APPLY_CONTACT_LINE = True     # draw vertical dotted line at x_contact (if provided in CSV)
PANEL_TITLES = True           # show a title on the top row
ADD_PANEL_LETTERS = True      # add "(a) ... (d)" panel labels
FIGSIZE = (8.0, 6.0)          # inches

# --- Normalisation robustness (avoid divide-by-near-zero) ---
USE_RELATIVE_EPS = True       # if True, use a relative threshold built from median(|B|)
REL_EPS_T = 1e-6              # relative threshold for T_B
REL_EPS_P = 1e-6              # relative threshold for p_B
ABS_EPS_T = 1e-12             # absolute fallback threshold (K)
ABS_EPS_P = 1e-12             # absolute fallback threshold (Pa)

# Median-limit settings for Column 2 (dimensionless y-limits)
# If True: y-limit uses median(|r|); else uses abs(median(r)).
USE_ABS_MEDIAN = True
MIN_YLIM_RT = 1            # floor for ΔT/T_B axis
MIN_YLIM_RP = 2.3            # floor for Δp/p_B axis

# ==========================
# Data structures & I/O
# ==========================
@dataclass
class Profile:
    x: np.ndarray  # [m]
    p: np.ndarray  # [Pa]
    T: np.ndarray  # [K]
    meta: dict     # e.g., {"x_contact": 0.5}


def read_csv_profile(path: Path) -> Profile:
    """Read CSV profile: required columns x[m], p[Pa], T[K]; optional x_contact[m]."""
    df = pd.read_csv(path)
    required = ["x[m]", "p[Pa]", "T[K]"]
    for c in required:
        if c not in df.columns:
            raise ValueError(f"CSV file {path} missing required column: {c!r}")
    x = df["x[m]"].to_numpy(dtype=float)
    p = df["p[Pa]"].to_numpy(dtype=float)
    T = df["T[K]"].to_numpy(dtype=float)
    meta = {}
    if "x_contact[m]" in df.columns:
        vals = df["x_contact[m]"].to_numpy(dtype=float)
        meta["x_contact"] = float(vals[0]) if np.allclose(vals, vals[0]) else vals
    return Profile(x=x, p=p, T=T, meta=meta)


def read_eilmer_data_profile(path: Path) -> Profile:
    """Read Eilmer .data profile (whitespace, 20+ columns).
       Assumes:
         col 1  -> x  (index 0)
         col 9  -> p  (index 8)  [Pa]
         col 20 -> T  (index 19) [K]
    """
    df = pd.read_csv(path, delim_whitespace=True, comment="#", header=None)
    if df.shape[1] < 20:
        raise ValueError(f"Expected at least 20 columns in {path.name}; got {df.shape[1]}")
    x = df.iloc[:, 0].to_numpy(dtype=float)
    p = df.iloc[:, 8].to_numpy(dtype=float)
    T = df.iloc[:, 19].to_numpy(dtype=float)
    return Profile(x=x, p=p, T=T, meta={})


# ==========================
# Alignment & residuals
# ==========================
def interpolate_onto(x_src: np.ndarray, y_src: np.ndarray, x_tgt: np.ndarray) -> np.ndarray:
    """Linear interpolate y(x) defined on (x_src, y_src) onto x_tgt. No extrapolation (NaN outside)."""
    x_min, x_max = np.min(x_src), np.max(x_src)
    y_out = np.full_like(x_tgt, fill_value=np.nan, dtype=float)
    mask = (x_tgt >= x_min) & (x_tgt <= x_max)
    if np.count_nonzero(mask) > 0:
        y_out[mask] = np.interp(x_tgt[mask], x_src, y_src)
    return y_out


@dataclass
class Residuals:
    x: np.ndarray    # positions where residuals are valid (overlap domain)
    dT: np.ndarray   # [K]  (B - A)
    dP: np.ndarray   # [Pa] (B - A)


@dataclass
class Residuals:
    x: np.ndarray     # overlap domain positions
    rT: np.ndarray    # normalised temp residual: (T_B - T_A)/T_B
    rP: np.ndarray    # normalised pressure residual: (p_B - p_A)/p_B

def _norm_residuals(A: np.ndarray, B: np.ndarray, rel_eps: float, abs_eps: float) -> np.ndarray:
    """Compute (B - A)/B with robust handling for near-zero denominators.
       Returns NaN where |B| is too small.
    """
    B = B.astype(float)
    A = A.astype(float)

    med = np.nanmedian(np.abs(B))
    if not np.isfinite(med) or med <= 0.0:
        med = np.nanmax(np.abs(B))
    if not np.isfinite(med) or med <= 0.0:
        med = 1.0  # final fallback

    thresh = max(abs_eps, rel_eps * med) if rel_eps is not None else abs_eps
    mask_valid = np.abs(B) > thresh
    out = np.full_like(B, np.nan, dtype=float)
    out[mask_valid] = (B[mask_valid] - A[mask_valid]) / B[mask_valid]
    return out

def compute_normalised_residuals(A: Profile, B: Profile) -> Residuals:
    """Compute normalised residuals (B - A)/B at A.x over the overlapping domain."""
    T_B_on_A = interpolate_onto(B.x, B.T, A.x)
    P_B_on_A = interpolate_onto(B.x, B.p, A.x)
    valid = np.isfinite(T_B_on_A) & np.isfinite(P_B_on_A)
    x = A.x[valid]
    rT = _norm_residuals(A.T[valid], T_B_on_A[valid], REL_EPS_T if USE_RELATIVE_EPS else None, ABS_EPS_T)
    rP = _norm_residuals(A.p[valid], P_B_on_A[valid], REL_EPS_P if USE_RELATIVE_EPS else None, ABS_EPS_P)
    return Residuals(x=x, rT=rT, rP=rP)



# ==========================
# Plotting
# ==========================
def _apply_common_axis_style(ax, ylabel=None):
    ax.grid(True, which="major", linestyle="--", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    # Scientific formatting for y
    ax.yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))


def _panel_label(ax, text: str):
    ax.text(0.0, 1.02, text, transform=ax.transAxes, ha="left", va="bottom", fontsize=11, fontweight="bold")


def _median_ylim(arr: np.ndarray, use_abs: bool, min_limit: float) -> Tuple[float, float]:
    if arr.size == 0 or not np.isfinite(arr).any():
        return (-1.0, 1.0)
    if use_abs:
        m = np.nanmedian(np.abs(arr))*5
    else:
        # Use magnitude of raw median to define a symmetric window about zero
        m = abs(np.nanmedian(arr))*5
    m = float(m)
    if not np.isfinite(m) or m < min_limit:
        m = float(min_limit)
    print(f"[INFO] median-limit for y-axis: ±{m:.6g} ({'median(|res|)' if use_abs else '|median(res)|'})")
    return (-m, m)


def make_figure(res: Residuals, A: Profile, label_a: str, label_b: str, outbase: Path):
    """Create a 2×2 subplot figure and save PNG+PDF.

    Col 1: full scale; Col 2: ± median(|res|) limited.
    Row 1: ΔT [K]; Row 2: Δp [Pa].
    """
    # Matplotlib style (journal-friendly)
    plt.rcParams.update({
        "figure.figsize": (FIGSIZE[0], FIGSIZE[1]),
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "lines.linewidth": 1.6,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
    })

    fig, axs = plt.subplots(nrows=2, ncols=2, sharex="col", figsize=FIGSIZE)
    (axT_full, axT_med), (axP_full, axP_med) = axs

    # --- Column 1: Full scale ---
    axT_full.plot(res.x, res.rT*100.0)
    axT_full.axhline(0.0, linewidth=1.0, color='black', linestyle='--')
    _apply_common_axis_style(axT_full, ylabel="ΔT [%]")
    if PANEL_TITLES:
        axT_full.set_title("Temperature residuals")
    if ADD_PANEL_LETTERS:
        _panel_label(axT_full, "(a)")

    axP_full.plot(res.x, res.rP*100)
    axP_full.axhline(0.0, linewidth=1.0, color='black', linestyle='--')
    _apply_common_axis_style(axP_full, ylabel="Δp [%]")
    axP_full.set_xlabel("x [m]")
    if PANEL_TITLES:
        axP_full.set_title("Pressure residuals")
    if ADD_PANEL_LETTERS:
        _panel_label(axP_full, "(c)")
    # axP_full.legend(loc="best")

    # --- Column 2: Median-limited ---
    axT_med.plot(res.x, res.rT*100.0)
    axT_med.axhline(0.0, linewidth=1.0, color='black', linestyle='--')
    _apply_common_axis_style(axT_med, ylabel="ΔT [%]")
    if ADD_PANEL_LETTERS:
        _panel_label(axT_med, "(b)")
    # Set y-limits using median-based rule
    axT_med.set_ylim(*_median_ylim(res.rT, USE_ABS_MEDIAN, MIN_YLIM_RT))
    if PANEL_TITLES:
        axT_med.set_title("ΔT limited to ± median res.")

    axP_med.plot(res.x, res.rP*100)
    axP_med.axhline(0.0, linewidth=1.0, color='black', linestyle='--')
    _apply_common_axis_style(axP_med, ylabel="Δp [%]")
    axP_med.set_xlabel("x [m]")
    if ADD_PANEL_LETTERS:
        _panel_label(axP_med, "(d)")
    axP_med.set_ylim(*_median_ylim(res.rP, USE_ABS_MEDIAN, MIN_YLIM_RP))
    if PANEL_TITLES:
        axP_med.set_title("Δp limited to ± median res.")
    # axP_med.legend(loc="best")

    # Optional: mark contact surface (if present and scalar) across all panels
    x_contact = None
    if APPLY_CONTACT_LINE:
        xc = A.meta.get("x_contact", None)
        if isinstance(xc, (float, int)):
            x_contact = float(xc)

    if x_contact is not None and (res.x.min() <= x_contact <= res.x.max()):
        for ax in (axT_full, axP_full, axT_med, axP_med):
            ax.axvline(x_contact, linestyle=":", linewidth=1.0)
        axT_full.text(x_contact, 0, "  contact", va="bottom", ha="left", rotation=90)

    png_path = outbase.with_suffix(".png")
    pdf_path = outbase.with_suffix(".pdf")
    fig.tight_layout()
    fig.savefig(png_path, dpi=800)
    fig.savefig(pdf_path, dpi=800)
    plt.close(fig)

    # Console summary
    def _summ(arr):
        finite = np.isfinite(arr)
        if finite.any():
            return (float(np.mean(arr[finite])), float(np.median(arr[finite])),
                    float(np.min(arr[finite])), float(np.max(arr[finite])),
                    float(np.sqrt(np.mean(arr[finite]**2))))
        return (np.nan, np.nan, np.nan, np.nan, np.nan)

    mT, medT, minT, maxT, L2T = _summ(res.rT)
    mP, medP, minP, maxP, L2P = _summ(res.rP)

    print(f"[OK] Wrote: {png_path}")
    print(f"[OK] Wrote: {pdf_path}")
    print("[INFO] Residual definition: (profile_B - profile_A) @ matched x")
    print(f"[SUMMARY] ΔT [K]: mean={mT:.6g}, median={medT:.6g}, min={minT:.6g}, max={maxT:.6g}, L2={L2T:.6g}")
    print(f"[SUMMARY] Δp [Pa]: mean={mP:.6g}, median={medP:.6g}, min={minP:.6g}, max={maxP:.6g}, L2={L2P:.6g}")
    print(f"[YLIM] ΔT median-limit used: {'median(|ΔT|)' if USE_ABS_MEDIAN else '|median(ΔT)|'}, min clamp={MIN_YLIM_T}")
    print(f"[YLIM] Δp median-limit used: {'median(|Δp|)' if USE_ABS_MEDIAN else '|median(Δp)|'}, min clamp={MIN_YLIM_P}")


def main():
    # Sanity checks
    if not CSV_PATH.exists():
        print(f"[ERROR] CSV not found: {CSV_PATH}")
        return
    if not DATA_PATH.exists():
        print(f"[ERROR] DATA not found: {DATA_PATH}")
        return

    A = read_csv_profile(CSV_PATH)
    B = read_eilmer_data_profile(DATA_PATH)
    res = compute_normalised_residuals(A, B)


    if res.x.size == 0:
        print("[ERROR] No overlapping x-domain between profiles after interpolation.")
        return

    make_figure(res, A, LABEL_A, LABEL_B, OUT_BASE)


if __name__ == "__main__":
    main()