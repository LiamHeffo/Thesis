#!/usr/bin/env python3
"""
compare_shock_speeds.py  (CONFIG-in-file version)

Creates a 2×2 figure comparing shock-speed results for four experimental conditions
(shot75, shot90, shot93, shot68). Each subplot shows four traces:
1) Experimental TOF speeds (from a CSV typically named "tof_speeds_theoretical.csv").
2) L1d median shock speed (horizontal line; derived from l1d/arrival_by_history.csv).
3) Eilmer median shock speed (horizontal line; derived from eilmer/arrival_by_history.csv).
4) PITOT3 shock speed (horizontal line; provided per-shot in CONFIG).

IMPORTANT CHANGES (per user request)
------------------------------------
• All parameters (static driver distance, detonation driver distance, PITOT3 speed)
  are specified **inside this file**, per-shot, via the CONFIG dictionary.
  There are no command-line arguments.
• Data is expected under:    ./shotXX/l1d/arrival_by_history.csv
                             ./shotXX/eilmer/arrival_by_history.csv
  (This was already supported; TOF CSV is searched under ./shotXX/ by default.)

Normalised distance:
    xi = (x - (L_SD + L_DD)) / L_DD
where L_SD = static driver distance, L_DD = detonation driver distance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================== USER CONFIG ================================= #
# Fill in the per-shot parameters here. Units: metres for distances, m/s for speeds.
CONFIG: Dict[str, Dict[str, float]] = {
    "shot75": {
        "L_SD": 2.44,   
        "L_DD": 10.177,    
        "PITOT3": 2230,  
    },
    "shot90": {
        "L_SD": 2.44,    
        "L_DD": 9.804,    
        "PITOT3": 2454,  
    },
    "shot93": {
        "L_SD": 2.44,    
        "L_DD": 7.68,    
        "PITOT3": 2828,  
    },
    "shot68": {
        "L_SD": 2.44,    
        "L_DD": 9.804,    
        "PITOT3": 2641,   
    },
}

# Figure output file:
OUTPUT_FIG = "shock_speed_comparison.png"
# ============================================================================= #


@dataclass
class ShotData:
    name: str
    root: Path
    tof_csv: Optional[Path]     # experimental TOF speeds CSV found under the shot root
    l1d_csv: Optional[Path]     # arrival_by_history.csv under shot/l1d
    eilmer_csv: Optional[Path]  # arrival_by_history.csv under shot/eilmer


# --------------------------- CSV parsing utilities --------------------------- #
def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None


def discover_shot_paths(shot_root: Path) -> ShotData:
    """Discover expected files for a given shot folder."""
    # TOF CSV search: primarily in the shot root; allow common name variants.
    candidate_tof_names = [
        "tof_speeds_theoretical.csv",
        "tof_speeds_theoretical.CSV",
        "tof_speeds.csv",
        "tof_speeds_experimental.csv",
        "tof.csv",
    ]
    tof_candidates = [shot_root / name for name in candidate_tof_names]
    more_tof = sorted(shot_root.glob("tof*theoretical*.csv"))
    tof_csv = _first_existing(list(dict.fromkeys(tof_candidates + more_tof)))

    # If not found in the shot root, try (rarely) inside known subfolders as a fallback.
    if tof_csv is None:
        for sub in ("l1d", "eilmer"):
            more = list((shot_root / sub).glob("tof*theoretical*.csv"))
            cand = _first_existing(more)
            if cand is not None:
                tof_csv = cand
                break

    l1d_csv = _first_existing([shot_root / "l1d" / "arrival_by_history.csv"])
    eilmer_csv = _first_existing([
        shot_root / "eilmer" / "arrival_by_history.csv",
        shot_root / "eilmer" / "pressure_jump_per_sensor.csv",
    ])

    return ShotData(
        name=shot_root.name,
        root=shot_root,
        tof_csv=tof_csv,
        l1d_csv=l1d_csv,
        eilmer_csv=eilmer_csv,
    )


def _coerce_numeric(series: pd.Series, factor: float = 1.0) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    if factor != 1.0:
        s = s * factor
    return s


def load_experimental_tof(csv_path: Path) -> pd.DataFrame:
    """
    Load experimental TOF speeds from CSV and return a DataFrame with columns:
        x_m (float), speed_mps (float)

    Header-flexible; will try common column names and fallbacks by index if needed.
    """
    df = pd.read_csv(csv_path)

    # Try common x location column candidates (case-insensitive match).
    x_candidates = [
        "x_mid_m", "x_mid", "x_mid_meters", "x_location_m", "x_location", "x_m", "x"
    ]
    speed_candidates = [
        "experimental_shock_speed", "shock_speed_experimental", "shock_speed",
        "u_shock", "V_shock", "speed", "speed_mps", "u_shock_mps", "Us_pjump_mps"
    ]

    # Case-insensitive mapping
    cols_lower = {c.lower(): c for c in df.columns}

    def find_col(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        return None

    x_col = find_col(x_candidates)
    s_col = find_col(speed_candidates)

    # Fallback to index-based if headers are missing/ambiguous.
    if x_col is None:
        if df.shape[1] >= 3:
            x_col = df.columns[2]  # Column C (0-based idx=2)
        else:
            raise ValueError(f"Could not identify x column in {csv_path}")
    if s_col is None:
        if df.shape[1] >= 4:
            s_col = df.columns[3]  # Column D (0-based idx=3)
        else:
            raise ValueError(f"Could not identify speed column in {csv_path}")

    x_m = _coerce_numeric(df[x_col])
    # If "speed" might be in km/s or similar, assume m/s unless header includes 'km/s'.
    scale = 1.0
    if "km/s" in s_col.lower():
        scale = 1000.0
    speed_mps = _coerce_numeric(df[s_col], factor=scale)

    out = pd.DataFrame({"x_m": x_m, "speed_mps": speed_mps})
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out


def _detect_columns_for_arrival(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    """
    For arrival_by_history.csv, try to find (x_m, speed_mps, t_arrival_s/ms) columns.
    Return a tuple of (x_col, speed_col, t_col). Any may be None if not found.
    """
    cols_lower = {c.lower(): c for c in df.columns}

    def find_one(cands: List[str]) -> Optional[str]:
        for cand in cands:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        return None

    x_col = find_one(["x_m", "x", "x_location_m", "x_location"])
    speed_col = find_one([
        "shock_speed", "shock_speed_mps", "u_shock", "u_shock_mps", "speed", "speed_mps", "Us_pjump_mps"
    ])
    # arrival time candidates
    t_col = find_one([
        "t_arr_ms", "t_arrival_ms", "arrival_time_ms", "t_ms", "t_arrival",
        "t_arrival_s", "arrival_time_s", "t_s", "arrival_ms"
    ])
    return x_col, speed_col, t_col


def median_speed_from_arrival(csv_path: Path) -> Tuple[float, Tuple[float, float]]:
    """
    Return (median_speed_mps, (xmin_m, xmax_m)) extracted from arrival_by_history.csv.
    If a speed column does not exist, compute speeds from finite differences of x and t.

    Handles t in milliseconds or seconds (auto-detect by column name).
    """
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"No data in {csv_path}")

    x_col, speed_col, t_col = _detect_columns_for_arrival(df)
    if x_col is None:
        x_col = df.columns[0]

    x_m = _coerce_numeric(df[x_col])
    x_m = x_m.replace([np.inf, -np.inf], np.nan).dropna()

    xmin = float(np.nanmin(x_m.values))
    xmax = float(np.nanmax(x_m.values))

    if speed_col is not None:
        speeds = _coerce_numeric(df[speed_col]).replace([np.inf, -np.inf], np.nan)
        median_speed = float(np.nanmedian(speeds))
        if np.isnan(median_speed):
            raise ValueError(f"All speeds are NaN in {csv_path}")
        return median_speed, (xmin, xmax)

    if t_col is None:
        raise ValueError(
            f"Could not find shock speed or arrival time columns in {csv_path}. "
            "Expected one of ['shock_speed', 't_arr_ms', 't_arrival_ms', 't_s', ...]."
        )

    t = _coerce_numeric(df[t_col])
    # Detect units by name
    if "ms" in t_col.lower():
        t_s = t / 1e3
    else:
        t_s = t

    good = pd.DataFrame({"x_m": x_m, "t_s": t_s}).replace([np.inf, -np.inf], np.nan).dropna()
    good = good.sort_values("x_m")
    if len(good) < 2:
        raise ValueError(f"Not enough finite (x,t) pairs to compute speeds in {csv_path}")

    dx = np.diff(good["x_m"].values)
    dt = np.diff(good["t_s"].values)
    with np.errstate(divide="ignore", invalid="ignore"):
        speeds = dx / dt
    speeds = speeds[np.isfinite(speeds) & (speeds > 0)]
    if speeds.size == 0:
        raise ValueError(f"Could not compute finite positive speeds from diffs in {csv_path}")

    return float(np.median(speeds)), (xmin, xmax)


# ------------------------------- Plot utilities ------------------------------ #
def make_subplot(ax: plt.Axes,
                 shot: ShotData,
                 L_SD: float,
                 L_DD: float,
                 pitot3_speed: Optional[float]) -> None:
    """Render one shot's comparison on the provided Axes."""
    # 1) Experimental TOF speeds (scatter/line)
    if shot.tof_csv is None:
        ax.text(0.02, 0.95, "No TOF CSV found", transform=ax.transAxes, va="top", ha="left")
        experimental_xi = np.array([])
    else:
        tof_df = load_experimental_tof(shot.tof_csv)
        xi = (tof_df["x_m"].values - (L_SD + L_DD)) / L_DD
        ax.plot(xi, tof_df["speed_mps"].values, marker="o", linestyle="-", label="TOF (experimental)")
        experimental_xi = xi

    # Determine x-span for horizontal lines: use experimental xi if available;
    # otherwise fall back to spans from arrival files (converted to xi below).
    xi_min, xi_max = None, None
    if experimental_xi.size > 0:
        xi_min, xi_max = float(np.nanmin(experimental_xi)), float(np.nanmax(experimental_xi))

    # 2) L1d median speed
    if shot.l1d_csv is not None:
        l1d_median, (xmin, xmax) = median_speed_from_arrival(shot.l1d_csv)
        if xi_min is None:
            xi_min = (xmin - (L_SD + L_DD)) / L_DD
            xi_max = (xmax - (L_SD + L_DD)) / L_DD
        ax.hlines(l1d_median, xi_min, xi_max, linestyles="--", label="L1d median")
        ax.text(0.98, 0.90, f"L1d μ ≈ {l1d_median:.0f} m/s", transform=ax.transAxes, ha="right", va="top")
    else:
        ax.text(0.02, 0.90, "No L1d arrival_by_history.csv", transform=ax.transAxes, va="top", ha="left")

    # 3) Eilmer median speed
    if shot.eilmer_csv is not None:
        eilmer_median, (xmin, xmax) = median_speed_from_arrival(shot.eilmer_csv)
        if xi_min is None:
            xi_min = (xmin - (L_SD + L_DD)) / L_DD
            xi_max = (xmax - (L_SD + L_DD)) / L_DD
        ax.hlines(eilmer_median, xi_min, xi_max, linestyles=":", label="Eilmer median")
        ax.text(0.98, 0.84, f"Eilmer μ ≈ {eilmer_median:.0f} m/s", transform=ax.transAxes, ha="right", va="top")
    else:
        ax.text(0.02, 0.84, "No Eilmer arrival_by_history.csv", transform=ax.transAxes, va="top", ha="left")

    # 4) PITOT3 speed
    if pitot3_speed is not None and np.isfinite(pitot3_speed):
        if xi_min is None:
            xi_min, xi_max = -0.25, 1.25
        ax.hlines(pitot3_speed, xi_min, xi_max, linestyles="-.", label="PITOT3")
        ax.text(0.98, 0.78, f"PITOT3 ≈ {pitot3_speed:.0f} m/s", transform=ax.transAxes, ha="right", va="top")

    ax.set_title(shot.name)
    ax.grid(True, which="both", linestyle=":")
    ax.set_ylabel("Shock speed (m/s)")
    ax.legend(loc="center right")


def main() -> None:
    # Root is the folder containing this script; expects ./shot75, ./shot90, ./shot93 under it.
    root = Path(__file__).resolve().parent
    shots = ["shot75", "shot90", "shot93", "shot68"]

    # Discover files for each shot
    discovered = [discover_shot_paths(root / s) for s in shots]

    # Validate CONFIG completeness
    for s in shots:
        if s not in CONFIG:
            raise KeyError(f"Missing CONFIG for {s}")
        for key in ("L_SD", "L_DD"):
            if CONFIG[s].get(key, None) is None:
                raise ValueError(f"CONFIG['{s}']['{key}'] must be set (metres)")

    # Create figure
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 10), sharex=True)
    for ax, sd in zip(axes.flatten(), discovered):
        params = CONFIG[sd.name]
        make_subplot(
            ax,
            sd,
            L_SD=float(params["L_SD"]),
            L_DD=float(params["L_DD"]),
            pitot3_speed=float(params.get("PITOT3", np.nan)),
        )

    # X label and a nicer normalised axis description
    fig.suptitle("Shock speed comparison across simulations (shot75, shot90, shot93, shot68)", y=0.98)
    fig.supxlabel(r"Normalised distance  $\xi = \frac{x - (L_{\mathrm{SD}} + L_{\mathrm{DD}})}{L_{\mathrm{DD}}}$")

    # Tight layout and save
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = Path(OUTPUT_FIG)
    fig.savefig(out_path, dpi=800)
    plt.show()
    print(f"Saved figure to: {out_path.resolve()}")

if __name__ == "__main__":
    main()
