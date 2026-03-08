#!/usr/bin/env python3
"""
percent_error_from_intercept.py  —  BAR CHART VERSION

Fits a straight line to the experimental TOF shock-speed data for each shot;
uses the fitted intercept at the diaphragm location (xi = 0) as the experimental
reference speed; then computes percent error of three comparison values:

    error_% = 100 * (value - intercept) / intercept

Values compared (per shot):
  • PITOT3 (from CONFIG)
  • L1d median shock speed (shot/l1d/arrival_by_history.csv)
  • Eilmer median shock speed (shot/eilmer/arrival_by_history.csv)

Visualisation:
  • 2×2 grid: each subplot is a bar chart of the three percent errors.

Notes:
  - xi = (x - (L_SD + L_DD)) / L_DD is used only to compute the intercept at the
    diaphragm location (xi=0). The bar chart itself does not depend on xi.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================== USER CONFIG ================================= #
# Per-shot parameters. Units: metres for distances; m/s for PITOT3 speed.
CONFIG: Dict[str, Dict[str, float]] = {
    "shot75": {"L_SD": 2.44, "L_DD": 10.177, "PITOT3": 2230},
    "shot90": {"L_SD": 2.44, "L_DD": 9.804,  "PITOT3": 2454},
    "shot93": {"L_SD": 2.44, "L_DD": 7.68,   "PITOT3": 2828},
    "shot68": {"L_SD": 2.44, "L_DD": 9.804,  "PITOT3": 2632},
}

# Output figure
OUTPUT_FIG = "shock_speed_percent_error_bars.png"
# ============================================================================= #


@dataclass
class ShotData:
    name: str
    root: Path
    tof_csv: Optional[Path]     # experimental TOF speeds CSV under the shot root
    l1d_csv: Optional[Path]     # shot/l1d/arrival_by_history.csv
    eilmer_csv: Optional[Path]  # shot/eilmer/arrival_by_history.csv or pressure_jump_per_sensor.csv


# --------------------------- CSV parsing utilities --------------------------- #
def _first_existing(paths: Iterable[Path]) -> Optional[Path]:
    for p in paths:
        if p.is_file():
            return p
    return None


def discover_shot_paths(shot_root: Path) -> ShotData:
    """Discover expected files for a given shot folder."""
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

# Panel tags for subfigure headings
_PANEL_TAGS = list("abcdefghijklmnopqrstuvwxyz")

def _panel_label(idx: int) -> str:
    """Return 'a', 'b', ... for 0-based idx; falls back to 1-based numbers if needed."""
    return _PANEL_TAGS[idx] if idx < len(_PANEL_TAGS) else str(idx + 1)

def load_experimental_tof(csv_path: Path) -> pd.DataFrame:
    """
    Load experimental TOF speeds from CSV and return DataFrame with columns:
        x_m (float), speed_mps (float)
    """
    df = pd.read_csv(csv_path)

    x_candidates = [
        "x_mid_m", "x_mid", "x_mid_meters", "x_location_m", "x_location", "x_m", "x"
    ]
    speed_candidates = [
        "experimental_shock_speed", "shock_speed_experimental", "shock_speed",
        "u_shock", "V_shock", "speed", "speed_mps", "u_shock_mps", "Us_pjump_mps"
    ]

    cols_lower = {c.lower(): c for c in df.columns}

    def find_col(candidates: List[str]) -> Optional[str]:
        for cand in candidates:
            if cand.lower() in cols_lower:
                return cols_lower[cand.lower()]
        return None

    x_col = find_col(x_candidates)
    s_col = find_col(speed_candidates)

    if x_col is None:
        if df.shape[1] >= 3:
            x_col = df.columns[2]
        else:
            raise ValueError(f"Could not identify x column in {csv_path}")
    if s_col is None:
        if df.shape[1] >= 4:
            s_col = df.columns[3]
        else:
            raise ValueError(f"Could not identify speed column in {csv_path}")

    x_m = _coerce_numeric(df[x_col])
    scale = 1.0
    if "km/s" in s_col.lower():
        scale = 1000.0
    speed_mps = _coerce_numeric(df[s_col], factor=scale)

    out = pd.DataFrame({"x_m": x_m, "speed_mps": speed_mps})
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    return out


def _detect_columns_for_arrival(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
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
    t_col = find_one([
        "t_arr_ms", "t_arrival_ms", "arrival_time_ms", "t_ms", "t_arrival",
        "t_arrival_s", "arrival_time_s", "t_s", "arrival_ms"
    ])
    return x_col, speed_col, t_col


def median_speed_from_arrival(csv_path: Path) -> Tuple[float, Tuple[float, float]]:
    """Return (median_speed_mps, (xmin_m, xmax_m)) from arrival_by_history.csv (or fallback)."""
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
    t_s = t / 1e3 if "ms" in t_col.lower() else t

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


# ---------------------------- Regression & errors ---------------------------- #
def experimental_intercept(tof_df: pd.DataFrame, L_SD: float, L_DD: float) -> float:
    """
    Compute intercept b by OLS on (xi, speed), with xi = (x - (L_SD + L_DD))/L_DD.
    Returns b (m/s).
    """
    xi = (tof_df["x_m"].values - (L_SD + L_DD)) / L_DD
    y = tof_df["speed_mps"].values
    mask = np.isfinite(xi) & np.isfinite(y)
    xi, y = xi[mask], y[mask]
    if xi.size < 2:
        raise ValueError("Need at least two experimental points for a linear fit.")
    m, b = np.polyfit(xi, y, deg=1)  # y = m*xi + b
    return float(b)


def percent_error(value: float, ref: float) -> float:
    return float(100.0 * (value - ref) / ref)


def compute_errors_for_shot(shot: ShotData, L_SD: float, L_DD: float, pitot3_speed: float):
    """Return dict with errors and intercept."""
    out = {
        "err_l1d": np.nan,
        "err_eilmer": np.nan,
        "err_pitot": np.nan,
        "intercept_b": np.nan,
    }
    if shot.tof_csv is None:
        return out

    tof = load_experimental_tof(shot.tof_csv)

    # Intercept
    b = experimental_intercept(tof, L_SD, L_DD)
    out["intercept_b"] = b

    # Median speeds
    if shot.l1d_csv is not None:
        l1d_median, _ = median_speed_from_arrival(shot.l1d_csv)
        if np.isfinite(l1d_median):
            out["err_l1d"] = percent_error(l1d_median, b)

    if shot.eilmer_csv is not None:
        eilmer_median, _ = median_speed_from_arrival(shot.eilmer_csv)
        if np.isfinite(eilmer_median):
            out["err_eilmer"] = percent_error(eilmer_median, b)

    if np.isfinite(pitot3_speed):
        out["err_pitot"] = percent_error(pitot3_speed, b)

    return out


# --------------------------------- Plotting ---------------------------------- #
def _add_bar_labels(ax: plt.Axes, rects):
    """Attach a text label above each bar displaying its height."""
    for r in rects:
        h = r.get_height()
        if not np.isfinite(h):
            continue
        ax.text(r.get_x() + r.get_width()/2.0, h,
                f"{h:+.1f}%", ha="center", va="bottom", fontsize=9)


def make_subplot_bars(ax: plt.Axes,
                      shot_name: str,
                      errors: Dict[str, float],
                      intercept_b: float,
                      panel_tag: Optional[str] = None) -> None:
    """Draw one subplot as a bar chart for the given shot, with optional '(a)' tag."""
    labels = ["L1d", "Eilmer", "PITOT3"]
    values = [
        errors.get("err_l1d", np.nan),
        errors.get("err_eilmer", np.nan),
        errors.get("err_pitot", np.nan),
    ]

    # Drop NaNs by masking labels/values together
    mask = [np.isfinite(v) for v in values]
    labels = [lab for lab, ok in zip(labels, mask) if ok]
    values = [v for v, ok in zip(values, mask) if ok]

    if not values:
        ax.text(0.5, 0.5, "No percent-error data", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        return

    x = np.arange(len(labels))
    rects = ax.bar(x, values, width=0.6, color=["C0", "C1", "C2"], alpha=0.8)
    _add_bar_labels(ax, rects)

    ax.axhline(0.0, color="0.2", lw=1.0)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Percent error (%)")
    title = f"({panel_tag}) {shot_name}" if panel_tag else shot_name
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.8)

    # Intercept annotation for context
    if np.isfinite(intercept_b):
        ax.text(0.98, 0.0, f"Intercept = {intercept_b:.0f} m/s",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=9)



def main() -> None:
    root = Path(__file__).resolve().parent
    shots = ["shot75", "shot90", "shot93", "shot68"]

    # Discover files for each shot
    discovered = [discover_shot_paths(root / s) for s in shots]

    # Compute errors per shot and collect for global y-limits
    results = {}
    all_errs: List[float] = []
    for sd in discovered:
        params = CONFIG.get(sd.name, {})
        L_SD = float(params.get("L_SD", np.nan))
        L_DD = float(params.get("L_DD", np.nan))
        pitot = float(params.get("PITOT3", np.nan))

        if not (np.isfinite(L_SD) and np.isfinite(L_DD)):
            results[sd.name] = {"errors": {}, "intercept_b": np.nan}
            continue

        out = compute_errors_for_shot(sd, L_SD, L_DD, pitot)
        results[sd.name] = {"errors": out, "intercept_b": out.get("intercept_b", np.nan)}

        # Collect finite errors for global scale
        for k in ("err_l1d", "err_eilmer", "err_pitot"):
            v = out.get(k, np.nan)
            if np.isfinite(v):
                all_errs.append(float(v))

    # Global y-range with a small margin
    if all_errs:
        y_min, y_max = min(all_errs), max(all_errs)
        pad = 0.08 * max(1.0, (y_max - y_min))
        global_ymin = y_min - pad
        global_ymax = y_max + pad
    else:
        global_ymin, global_ymax = -10.0, 10.0

    # Create figure and bar charts
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(11, 9))
    for i, (ax, sd) in enumerate(zip(axes.flatten(), discovered)):
        res = results.get(sd.name, {"errors": {}, "intercept_b": np.nan})
        errs = res["errors"] if isinstance(res["errors"], dict) else {}
        make_subplot_bars(
            ax,
            sd.name,
            errs,
            res.get("intercept_b", np.nan),
            panel_tag=_panel_label(i)
        )
        ax.set_ylim(global_ymin, global_ymax)

    # fig.suptitle("Percent error vs experimental intercept — bar charts", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    out_path = Path(OUTPUT_FIG)
    fig.savefig(out_path, dpi=800, bbox_inches="tight")
    print(f"Saved percent-error bar figure to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
