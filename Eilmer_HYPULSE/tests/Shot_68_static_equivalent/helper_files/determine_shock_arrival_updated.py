"""
Post-processing for shock arrival that computes shock speed from pressure jump.
Fixes P2 estimation: we now take the *first post-shock peak* (or early-window max)
after the detected arrival time, instead of the global maximum later in the record.
"""
import os, math, json
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cantera as ct
from sdtoolbox.thermo import soundspeed_fr
from sdtoolbox.postshock import PostShock_eq
from scipy.optimize import newton
import csv
import re

# ---------------- USER SETTINGS ----------------
SHOT_LABEL = "HYPULSE-shot-68"

# Geometry / normalisation
static_driver_length = 2.44  # [m] static driver length (for plotting)
X0 = 10.117       # [m] x-position at SENSOR_START
DX = 0.5           # [m] spacing between successive sensors
L_DRIVER = 10.177  # [m] normalisation length L for t*a1/L
L_SHOCKTUBE = 12.068  # [m] static driver length

# ---- Y filter settings ----
REQUIRED_Y_M = 0.025       # only process files whose final column (y) ~= this, in metres
Y_TOL = 1e-6              # absolute tolerance, metres
ENABLE_Y_FILTER = True    # set False to disable quickly

# ---- Time-of-flight (TOF) sensors & tolerances ----
# Sensor x-positions in metres:
_S26 = 10.804+static_driver_length
TOF_SENSORS_X = {
    26: _S26,
    27: _S26 + 2.210,
    28: _S26 + 2.210 + 2.286,
    29: _S26 + 2.210 + 2.286 + 2.286,
    30: _S26 + 2.210 + 2.286 + 2.286 + 2.286,
    31: _S26 + 2.210 + 2.286 + 2.286 + 2.286 + 1.295,
}
TOF_X_TOL = 0.005  # [m] match tolerance when comparing file x to these locations

EXPERIMENTAL_TOF_CSV = Path("helper_files/experimental_sensor_location.csv")

# Sensors (inclusive)
SENSOR_START = 0
SENSOR_END   = math.floor((L_SHOCKTUBE) / DX) + SENSOR_START
SENSORS = list(range(SENSOR_START, SENSOR_END + 1))

# Gas / constants
a1 = 334.0         # [m/s] driven-gas sound speed (fill)
T1_ASSUMED_K = 300.0

# Arrival detection parameters (applied to all sensors)
DEFAULT_ARRIVAL_RULE = {
    "mode": "multiplier",
    "factor": 10.0,        # threshold (× baseline)
    "smooth": False,
    "sustain_ms": 0.02,
    "baseline_frac": 0.10,
    "baseline_stat": "median",
}

ARRIVAL_OVERRIDES = {
    s: DEFAULT_ARRIVAL_RULE.copy()
    for s in SENSORS
    if s not in (0, 1)
}


# Where to read/write:
BASE_DIRS = [Path("."), Path("hist")]     # where your Sxx files live
OUTPUT_DIR = Path("postproc")             # write results here
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVER_PROFILE_CSV = Path("driver_profile.csv")

# Optional: absolute positions by sensor
X_BY_SENSOR = {s: X0 + (s - SENSOR_START) * DX for s in SENSORS}

# ----------------- I/O helpers -----------------
def find_file(sensor: int) -> Optional[Path]:
    fname = f"{SHOT_LABEL}-S{sensor}.dat"
    for b in BASE_DIRS:
        p = b / fname
        if p.is_file():
            return p
    return None

def load_series(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    # whitespace or CSV, ignore lines starting with '#'
    try:
        df = pd.read_csv(path, comment="#", header=None, delim_whitespace=True, engine="python")
        if df.shape[1] >= 2:
            return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
    except Exception:
        pass
    df = pd.read_csv(path, comment="#", header=None)
    return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)

def load_y_value(path: Path) -> Optional[float]:
    """
    Read the file and return the y value (last column) in metres.
    If the last column varies, we return its median and warn.
    """
    try:
        # Try whitespace-delimited first
        df = pd.read_csv(path, comment="#", header=None, delim_whitespace=True, engine="python")
    except Exception:
        # Fallback: generic CSV
        df = pd.read_csv(path, comment="#", header=None)

    if df.shape[1] < 1 or len(df) == 0:
        print(f"[INFO] {path.name}: no data columns; skipping.")
        return None

    ycol = df.iloc[:, -1].to_numpy(float)
    if not np.all(np.isfinite(ycol)):
        print(f"[INFO] {path.name}: non-finite y values; skipping.")
        return None

    y_ptp = float(np.nanmax(ycol) - np.nanmin(ycol))
    if y_ptp > max(Y_TOL, 1e-9):
        print(f"[WARN] {path.name}: y not constant (Δ={y_ptp:g}). Using median={np.median(ycol):.9g} m.")

    return float(np.median(ycol))

def load_x_value(path: Path) -> Optional[float]:
    """
    Return the x value (second-to-last column) in metres.
    Falls back to scanning for a constant column that isn't y.
    """
    # Try whitespace-delimited first
    try:
        df = pd.read_csv(path, comment="#", header=None, delim_whitespace=True, engine="python")
    except Exception:
        df = pd.read_csv(path, comment="#", header=None)

    if df.shape[1] < 2 or len(df) == 0:
        return None

    # Preferred: second-to-last column is x, last is y
    try:
        xcol = df.iloc[:, -2].to_numpy(float)
        x_ptp = float(np.nanmax(xcol) - np.nanmin(xcol))
        if np.all(np.isfinite(xcol)) and x_ptp <= max(TOF_X_TOL, 1e-9):
            return float(np.nanmedian(xcol))
    except Exception:
        pass

    # Fallback: find a constant column that's not equal to y
    yval = None
    try:
        ycol = df.iloc[:, -1].to_numpy(float)
        if np.all(np.isfinite(ycol)):
            yval = float(np.nanmedian(ycol))
    except Exception:
        pass

    for j in range(df.shape[1]):
        col = df.iloc[:, j].to_numpy(float)
        if not np.all(np.isfinite(col)):
            continue
        if float(np.nanmax(col) - np.nanmin(col)) <= max(TOF_X_TOL, 1e-9):
            v = float(np.nanmedian(col))
            if yval is None or not math.isclose(v, yval, abs_tol=TOF_X_TOL):
                return v
    return None


def parse_experimental_tof(csv_path: Path) -> pd.DataFrame:
    """
    Parse experimental TOF speeds between S26..S31 from a CSV where:
      - Column 'Station' contains 'S26', 'S27', ... markers (may be embedded in strings)
      - Column 'Us (m/s)' holds speeds on the rows BETWEEN those station markers
    Returns df with columns: sensor_i, sensor_j, x_mid_m, Us_exp_mps
    """
    if not csv_path or not csv_path.exists():
        return pd.DataFrame(columns=["sensor_i", "sensor_j", "x_mid_m", "Us_exp_mps"])

    # Read CSV (robust to extra columns/formatting)
    df = pd.read_csv(csv_path, engine="python")

    # Find the Station and Us columns (robust to case/whitespace)
    station_col = None
    us_col = None
    for c in df.columns:
        cl = str(c).strip().lower()
        if station_col is None and cl.startswith("station"):
            station_col = c
        if us_col is None and ("us" in cl) and ("m/s" in cl):
            us_col = c
    # Fallbacks if headers are unexpected
    if station_col is None:
        station_col = df.columns[0]
    if us_col is None:
        # Prefer 5th column (Excel column E) if present, else last column
        us_col = df.columns[4] if len(df.columns) >= 5 else df.columns[-1]

    # Build a map of station -> row index (first occurrence)
    target_ids = [26, 27, 28, 29, 30, 31]
    row_by_sid: dict[int, int] = {}
    s_series = df[station_col].astype(str)

    for sid in target_ids:
        mask = s_series.str.contains(fr"\bS\s*{sid}\b", case=False, regex=True, na=False)
        if mask.any():
            row_by_sid[sid] = int(mask[mask].index[0])

    # Walk consecutive pairs; pick the first finite 'Us' between their rows
    rows_out = []
    for sid_i, sid_j in zip(target_ids[:-1], target_ids[1:]):
        if sid_i not in row_by_sid or sid_j not in row_by_sid:
            continue
        r_i = row_by_sid[sid_i]
        r_j = row_by_sid[sid_j]
        if r_j <= r_i + 1:
            continue  # nothing between them

        us_slice = pd.to_numeric(df.loc[r_i+1:r_j-1, us_col], errors="coerce")
        us_vals = us_slice[us_slice.replace([np.inf, -np.inf], np.nan).notna()]
        if us_vals.empty:
            continue
        us_exp = float(us_vals.iloc[0])

        # x midpoint from your TOF sensor map
        x1 = TOF_SENSORS_X.get(sid_i, np.nan)
        x2 = TOF_SENSORS_X.get(sid_j, np.nan)
        if not (np.isfinite(x1) and np.isfinite(x2)):
            continue

        rows_out.append({
            "sensor_i": sid_i,
            "sensor_j": sid_j,
            "x_mid_m": 0.5 * (x1 + x2),
            "Us_exp_mps": us_exp,
        })

    if rows_out:
        return pd.DataFrame(rows_out)
    return pd.DataFrame(columns=["sensor_i", "sensor_j", "x_mid_m", "Us_exp_mps"])


# ---------------- signal processing ----------------
def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window == 1: return x.copy()
    pad = window // 2
    xpad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window)/window
    y = np.convolve(xpad, kernel, mode="same")
    return y[pad:-pad]

def estimate_arrival_time_ms(t_ms: np.ndarray, p_MPa: np.ndarray) -> float:
    """
    Robust slope/threshold heuristic to estimate the arrival time (ms).
    - Smooths pressure (short moving-average).
    - Uses dp/dt threshold from early-window baseline.
    - Returns mid-level crossing time near the first exceedance.
    """
    # ---- 1) Sanitize inputs
    t_ms = np.asarray(t_ms, dtype=float)
    p_MPa = np.asarray(p_MPa, dtype=float)
    if t_ms.ndim != 1 or p_MPa.ndim != 1 or t_ms.size != p_MPa.size:
        return float("nan")

    finite = np.isfinite(t_ms) & np.isfinite(p_MPa)
    if finite.sum() < 5:
        return float("nan")

    t_ms = t_ms[finite]
    p_MPa = p_MPa[finite]

    # Ensure strictly increasing time (drop non-increasing duplicates)
    if t_ms.size < 5: 
        return float("nan")
    dt = np.diff(t_ms)
    keep = np.r_[True, dt > 0]
    t_ms = t_ms[keep]
    p_MPa = p_MPa[keep]
    n = t_ms.size
    if n < 5:
        return float("nan")

    # ---- 2) Light smoothing (length-preserving)
    win = max(5, int(0.005*n))
    pad = win // 2
    if win > 1:
        xpad = np.pad(p_MPa, (pad, pad), mode="edge")
        kernel = np.ones(win, dtype=float) / win
        p_s = np.convolve(xpad, kernel, mode="same")[pad:-pad]
    else:
        p_s = p_MPa.copy()

    # ---- 3) Derivative (sec)
    t_s = t_ms * 1e-3
    try:
        dpdt = np.gradient(p_s, t_s)
    except Exception:
        # If spacing array causes issues, fall back to uniform spacing
        dpdt = np.gradient(p_s)

    # ---- 4) Early baseline stats (first 10% of samples)
    k = max(5, int(0.1*n))
    base = dpdt[:k]
    base = base[np.isfinite(base)]
    if base.size == 0:
        return float("nan")

    mu  = float(np.mean(base))
    sd  = float(np.std(base, ddof=1)) if base.size > 2 else float(np.std(base))
    thr = mu + 5.0*sd if (np.isfinite(sd) and sd > 0.0) else float(np.nanpercentile(base, 99.0))

    # ---- 5) Pick the first exceedance; fallback to global finite argmax
    idx = np.where(dpdt > thr)[0]
    if idx.size:
        i_arr = int(idx[0])
    else:
        finite_dp = np.where(np.isfinite(dpdt), dpdt, -np.inf)
        i_arr = int(np.argmax(finite_dp))

    i_arr = max(1, min(i_arr, n-2))  # guard edges

    # ---- 6) Mid-level crossing for sub-sample arrival time
    p_lo = float(np.nanmean(p_s[:k]))
    tail = p_s[max(i_arr, k):]
    p_hi = float(np.nanpercentile(tail, 95.0)) if tail.size >= 5 else float(np.nanmax(p_s))
    mid  = 0.5*(p_lo + p_hi)

    i0 = max(1, i_arr - max(5, int(0.02*n)))
    i1 = min(n-2, i_arr + max(5, int(0.02*n)))

    for j in range(i0, i1+1):
        a, b = float(p_s[j-1]), float(p_s[j])
        if np.isfinite(a) and np.isfinite(b) and (a <= mid < b):
            t1, t2 = float(t_ms[j-1]), float(t_ms[j])
            if b == a:
                return float(t2)
            frac = (mid - a) / (b - a)
            return float(t1 + frac*(t2 - t1))

    # Fallback: timestamp at selected index
    return float(t_ms[i_arr])



# ---------------- P1/P2 and shock speed ----------------
def estimate_p1_p2_for_sensor(
    t_ms: np.ndarray,
    p_MPa: np.ndarray,
    t_arr_ms: float,
    *,
    baseline_frac: float = 0.10,
    baseline_stat: str = "median",
    post_guard_ms: float = 0.02,
    post_window_ms: float = 0.30,
    smooth_frac: float = 0.005,
) -> tuple[float, float]:
    """
    Returns (P1_MPa, P2_MPa) for one sensor.

    P1: robust baseline over the first 'baseline_frac' of samples (median/mean/min).
    P2: pressure at the *first post-shock peak* following 't_arr_ms', found by
        locating the first sign change of dp/dt from positive to non-positive
        on a lightly-smoothed trace, within an early window
        [t_arr_ms + post_guard_ms, t_arr_ms + post_window_ms].
        If no clear peak is found, fallback to the max within that early window.
    """
    if len(p_MPa) == 0 or not np.isfinite(t_arr_ms):
        return float("nan"), float("nan")

    # --- P1 baseline
    n = len(p_MPa)
    n0 = max(1, int(baseline_frac * n))
    base = p_MPa[:n0]
    if baseline_stat == "median":
        P1 = float(np.nanmedian(base))
    elif baseline_stat == "mean":
        P1 = float(np.nanmean(base))
    else:
        P1 = float(np.nanmin(base))

    # --- early post-shock window
    t_ms = np.asarray(t_ms, float)
    p = np.asarray(p_MPa, float)

    # Small guard to skip the interpolation neighborhood, then a short window
    t_start = t_arr_ms + post_guard_ms
    t_end   = t_arr_ms + post_window_ms
    if not (np.isfinite(t_start) and np.isfinite(t_end) and t_end > t_start):
        return float(P1), float("nan")

    i0 = int(np.searchsorted(t_ms, t_start, side="left"))
    i1 = int(np.searchsorted(t_ms, t_end, side="right"))
    i0 = max(1, min(i0, n-2))
    i1 = max(i0+1, min(i1, n))

    p_seg = p[i0:i1]
    t_seg = t_ms[i0:i1]
    if p_seg.size < 3:
        return float(P1), float("nan")

    # Light smoothing for derivative sign detection
    win = max(3, int(smooth_frac * p_seg.size))
    if win % 2 == 0: win += 1
    if win > 1:
        kernel = np.ones(win) / win
        p_s = np.convolve(p_seg, kernel, mode="same")
    else:
        p_s = p_seg.copy()

    dp = np.gradient(p_s, t_seg*1e-3)  # MPa per second (t in ms->s)

    # Find first local max: dp goes +ve to <= 0
    jmax = None
    for j in range(1, len(dp)):
        if dp[j-1] > 0 and dp[j] <= 0:
            jmax = j
            break

    if jmax is not None:
        P2 = float(p_seg[jmax])
        # Optional robustness: clip by early-window 95th percentile near the peak
        # to avoid tiny numerical dips:
        # P2 = float(max(P2, np.percentile(p_seg[:jmax+1], 95)))
    else:
        # Fallback: take the maximum within the early window (not the global max of the record)
        P2 = float(np.nanmax(p_seg))

    return float(P1), float(P2)


def calc_Us(P1_pa: float, T1_K: float, P2_pa: float) -> float:
    """
    Compute incident shock speed (m/s) by matching post-shock equilibrium pressure.
    Uses air as driven gas (frozen a1 for shock speed guess).
    """
    mech = 'airNASA9noions.cti'
    q = 'O2:1 N2:3.76'
    gas1 = ct.Solution(mech)
    gas1.TPX = T1_K, P1_pa, q
    a_frozen = soundspeed_fr(gas1)

    def residual(M):
        U = M * a_frozen
        gas2 = PostShock_eq(U, P1_pa, T1_K, q, mech)  # equilibrium behind shock
        return gas2.P - P2_pa

    # Solve for M that gives the desired P2
    M = newton(residual, x0=6.0, tol=1e-6, maxiter=100)
    return float(M * a_frozen)


# ---------------- main processing ----------------
def main():
    records = []

    for s in SENSORS:
        path = find_file(s)
        if not path:
            print(f"WARNING: missing file for S{s}; skipping.")
            continue

        # Gate by y value from the file's last column
        if ENABLE_Y_FILTER:
            y_val = load_y_value(path)
            if y_val is None or not math.isclose(y_val, REQUIRED_Y_M, rel_tol=0.0, abs_tol=Y_TOL):
                print(f"[INFO] Skipping S{s} ({path.name}): y={y_val!r} m != {REQUIRED_Y_M} m.")
                continue

        # Read x (constant per file) if present
        x_val = load_x_value(path)

        t_ms, p_MPa = load_series(path)

        # Arrival detection
        rule = ARRIVAL_OVERRIDES.get(s, None)
        use_override = bool(rule)  # any override entry counts as "using an override"

        if rule and rule.get("mode") == "multiplier":
            t_arr = arrival_by_multiplier(
                t_ms, p_MPa,
                factor=float(rule.get("factor", 35.0)),
                smooth=bool(rule.get("smooth", True)),
                sustain_ms=rule.get("sustain_ms", 0.02),
                baseline_frac=float(rule.get("baseline_frac", 0.10)),
                baseline_stat=str(rule.get("baseline_stat", "median")),
            )
        else:
            t_arr = estimate_arrival_time_ms(t_ms, p_MPa)

        if not np.isfinite(t_arr):
            print(f"[WARN] Arrival NaN for file; n={len(t_ms)}, "
                f"finite_t={np.isfinite(t_ms).sum()}, finite_p={np.isfinite(p_MPa).sum()}, file={s}")

        P1_MPa_s, P2_MPa_s = estimate_p1_p2_for_sensor(
            t_ms, p_MPa, t_arr,
            baseline_frac=float(DEFAULT_ARRIVAL_RULE["baseline_frac"]),
            baseline_stat=str(DEFAULT_ARRIVAL_RULE["baseline_stat"]),
            post_guard_ms=0.02,       # skip a tiny region after arrival
            post_window_ms=0.30,      # search only the early post-shock window
            smooth_frac=0.01          # light smoothing for peak detection
        )
            
        # Shock speed from pressure jump
        Us_mps = np.nan
        if np.isfinite(P1_MPa_s) and np.isfinite(P2_MPa_s) and P2_MPa_s > P1_MPa_s and P1_MPa_s > 0.0:
            try:
                Us_mps = calc_Us(P1_MPa_s*1e6, T1_ASSUMED_K, P2_MPa_s*1e6)
            except Exception as e:
                print(f"[WARN] calc_Us failed for S{s}: {e}")

        # Use the file's actual x if available; otherwise keep the uniform map
        x_here = float(x_val) if (x_val is not None and np.isfinite(x_val)) else X_BY_SENSOR.get(s, np.nan)
     
        # If this location is one of the special TOF sensors, record its arrival time
        # We match by x (within tolerance), not by sensor number, as requested.
        # Lazily initialise the dict the first time we need it.
        if 'tof_arrivals_by_x' not in locals():
            tof_arrivals_by_x = {}

        for s_id, x_target in TOF_SENSORS_X.items():
            if x_val is not None and math.isclose(x_val, x_target, rel_tol=0.0, abs_tol=TOF_X_TOL):
                print(f"[INFO] Recorded TOF arrival at S{s} (x={x_target:.3f} m): t_arr={t_arr:.3f} ms")
                tof_arrivals_by_x[x_target] = float(t_arr)
                break  # a file can only match one TOF location 
        
        if not use_override:
            print(f"[INFO] S{s} arrival at {t_arr:.3f} ms using override rule {rule}")
            Us_mps = float("nan")

        records.append({
            "sensor": s,
            "x_m": x_here,
            "arrival_ms": float(t_arr),
            "P1_MPa": float(P1_MPa_s),
            "P2_MPa": float(P2_MPa_s),
            "Us_calc_mps": float(Us_mps),
        })

    if not records:
        raise SystemExit("No sensor files found; nothing to do.")

    df = pd.DataFrame(records).sort_values("sensor").reset_index(drop=True)

    # Derived quantities
    df["M_calc"] = df["Us_calc_mps"] / a1
    df["ta1_over_L_sensor"] = (df["arrival_ms"] * 1e-3) * (a1 / L_DRIVER)

    df_tof = pd.DataFrame(columns=[
    "sensor_i", "x1_m", "t1_ms",
    "sensor_j", "x2_m", "t2_ms",
    "x_mid_m", "dx_m", "dt_ms", "Us_tof_mps"
    ])

    # ---------- TOF speeds between sensors: THEORETICAL ----------
    # Compute speeds between consecutive TOF sensors where we have arrivals
    # and save to CSV.
    # Columns: sensor_i, x1_m, t1_ms, sensor_j, x2_m, t2_ms, x_mid_m, dx_m, dt_ms, Us_tof
    try:
        # Only proceed if we actually recorded arrivals for the TOF locations
        if 'tof_arrivals_by_x' in locals() and len(tof_arrivals_by_x) >= 2:
            # Keep the intended sensor order: 26->27->28->29->30->31
            ordered = [(sid, TOF_SENSORS_X[sid]) for sid in sorted(TOF_SENSORS_X)]
            rows = []
            for (sid_i, x1), (sid_j, x2) in zip(ordered[:-1], ordered[1:]):
                t1 = tof_arrivals_by_x.get(x1, np.nan)
                t2 = tof_arrivals_by_x.get(x2, np.nan)
                if np.isfinite(t1) and np.isfinite(t2) and (t2 > t1):
                    dx = x2 - x1
                    dt_ms = t2 - t1
                    Us_tof = dx / (dt_ms * 1e-3)  # m/s
                    rows.append({
                        "sensor_i": sid_i, "x1_m": x1, "t1_ms": t1,
                        "sensor_j": sid_j, "x2_m": x2, "t2_ms": t2,
                        "x_mid_m": 0.5*(x1 + x2),
                        "dx_m": dx, "dt_ms": dt_ms,
                        "Us_tof_mps": Us_tof,
                    })
            if rows:
                df_tof = pd.DataFrame(rows)
                df_tof.to_csv(OUTPUT_DIR / "tof_speeds.csv", index=False)
        else:
            print("[INFO] No TOF arrivals recorded; skipping TOF speed calculation.")
    except Exception as e:
        print(f"[WARN] TOF calculation failed: {e}")

    # ---------- Experimental TOF (CSV) ----------
    df_exp_tof = pd.DataFrame(columns=["sensor_i", "sensor_j", "x_mid_m", "Us_exp_mps"])
    try:
        if EXPERIMENTAL_TOF_CSV:
            df_exp_tof = parse_experimental_tof(EXPERIMENTAL_TOF_CSV)
            if not df_exp_tof.empty:
                df_exp_tof.to_csv(OUTPUT_DIR / "tof_speeds_experimental.csv", index=False)
            else:
                print("[INFO] No experimental TOF pairs extracted.")
    except Exception as e:
        print(f"[WARN] Experimental TOF parsing failed: {e}")
    

    # Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_DIR / "pressure_jump_per_sensor.csv", index=False)

    # Plot: Mach vs t*a1/L (pressure-jump only)
    try:
        mask = np.isfinite(df["Us_calc_mps"]) & np.isfinite(df["x_m"])
        if mask.any():
            fig, ax = plt.subplots()
            ax.scatter(df.loc[mask, "x_m"],
                       df.loc[mask, "Us_calc_mps"],
                       s=10, label="Pressure-jump (per sensor)")
            ax.set_xlabel("x (m)")
            ax.set_ylabel("Us1 (m/s)")
            ax.set_title("Shock Speed from Pressure Jump")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            plt.savefig(OUTPUT_DIR / "Mach_vs_ta1_over_L.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
        else:
            print("[INFO] No valid points to plot for Mach vs t*a1/L.")
    except Exception as e:
        print(f"[WARN] Could not generate Mach_vs_ta1_over_L plot: {e}")

    try:
        fig, ax = plt.subplots()
        # Pressure-jump points (per sensor)
        mask_pj = np.isfinite(df["Us_calc_mps"]) & np.isfinite(df["x_m"])
        if mask_pj.any():
            ax.plot(df.loc[mask_pj, "x_m"],
                    df.loc[mask_pj, "Us_calc_mps"],
                    linestyle='-', linewidth=1, label="Pressure-jump (per sensor)")

        # TOF speeds (midpoints)
        if not df_tof.empty:
            ax.scatter(df_tof["x_mid_m"], df_tof["Us_tof_mps"],
                    s=28, marker="^", color="black", label="Time-of-flight (between sensors)")
            
                # Experimental TOF speeds (midpoints)
        if not df_exp_tof.empty:
            ax.scatter(df_exp_tof["x_mid_m"], df_exp_tof["Us_exp_mps"],
                    s=28, marker="s", color="red", label="Experiment TOF (between sensors)")

        ax.set_xlabel("x (m)")
        ax.set_ylabel("Shock speed (m/s)")
        ax.set_title("Shock Speed: Pressure-Jump vs Time-of-Flight")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        plt.savefig(OUTPUT_DIR / "ShockSpeed_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
    except Exception as e:
        print(f"[WARN] Could not generate ShockSpeed_comparison plot: {e}")

    print(f"\nSaved outputs in: {OUTPUT_DIR.resolve()}")
    return df


# --- threshold arrival by multiplier (kept identical to your previous version) ---
def arrival_by_multiplier(t_ms: np.ndarray,
                          p_MPa: np.ndarray,
                          factor: float,
                          *,
                          smooth: bool = True,
                          sustain_ms: float | None = 0.02,
                          baseline_frac: float = 0.10,
                          baseline_stat: str = "median") -> float:
    """
    Arrival = first time (optionally smoothed) pressure reaches 'factor' × baseline.
    Adds an optional 'sustain' requirement for robustness.
    """
    p = p_MPa
    if smooth:
        win = max(5, int(0.005 * len(p_MPa)))
        p = moving_average(p_MPa, win)

    n0 = max(1, int(baseline_frac * len(p)))
    base_slice = p[:n0]
    if baseline_stat == "median":
        P0 = float(np.nanmedian(base_slice))
    elif baseline_stat == "mean":
        P0 = float(np.nanmean(base_slice))
    else:
        P0 = float(np.nanmin(base_slice))
    thr = factor * P0

    idxs = np.nonzero(p >= thr)[0]
    if len(idxs) == 0:
        return float("nan")
    j = int(idxs[0])

    # Optional sustain check: ensure the signal remains above ~0.9*thr
    if sustain_ms is not None and sustain_ms > 0 and j < len(t_ms) - 1:
        target_t = t_ms[j] + sustain_ms
        j2 = j
        while j2 < len(t_ms) and t_ms[j2] < target_t:
            if p[j2] < 0.9 * thr:
                # try next crossing instead
                mask = np.nonzero(p[j2 + 1:] >= thr)[0]
                if len(mask) == 0:
                    break
                j = j2 + 1 + int(mask[0])
                target_t = t_ms[j] + sustain_ms
            j2 += 1

    # Linear interpolation between (j-1, j)
    if j > 0:
        p1, p2 = float(p[j - 1]), float(p[j])
        t1, t2 = float(t_ms[j - 1]), float(t_ms[j])
        if p2 > p1:
            frac = (thr - p1) / (p2 - p1)
            return t1 + frac * (t2 - t1)
    return float(t_ms[j])


if __name__ == "__main__":
    main()
