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

# ---------------- USER SETTINGS ----------------
SHOT_LABEL = "HYPULSE-shot-75"

# Geometry / normalisation
X0 = 10.117        # [m] x-position at SENSOR_START
DX = 0.1           # [m] spacing between successive sensors
L_DRIVER = 10.177  # [m] normalisation length L for t*a1/L
L_SHOCKTUBE = 12.068  # [m] static driver length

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
ARRIVAL_OVERRIDES = {s: DEFAULT_ARRIVAL_RULE.copy() for s in SENSORS}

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
    Slope/threshold heuristic to estimate the arrival time (ms).
    """
    n = len(t_ms)
    if n < 5: return float("nan")
    win = max(5, int(0.005*n))
    p_s = moving_average(p_MPa, win)
    t_s = t_ms*1e-3
    dpdt = np.gradient(p_s, t_s)
    k = max(5, int(0.1*n))
    mu = float(np.mean(dpdt[:k]))
    sd = float(np.std(dpdt[:k], ddof=1)) if k > 2 else float(np.std(dpdt[:k]))
    thr = mu + 5.0*sd if (np.isfinite(sd) and sd > 0) else np.percentile(dpdt[:k], 99.0)
    idx = np.nonzero(dpdt > thr)[0]
    i_arr = int(idx[0]) if len(idx) else int(np.argmax(dpdt))
    i_arr = max(1, min(i_arr, n-2))
    p_lo = float(np.mean(p_s[:k]))
    p_hi = float(np.percentile(p_s[max(i_arr, k):], 95.0)) if i_arr < n-5 else float(np.max(p_s))
    mid = 0.5*(p_lo + p_hi)
    i0 = max(1, i_arr - max(5, int(0.02*n)))
    i1 = min(n-2, i_arr + max(5, int(0.02*n)))
    for j in range(i0, i1+1):
        if p_s[j-1] <= mid < p_s[j]:
            p1, p2 = float(p_s[j-1]), float(p_s[j])
            t1, t2 = float(t_ms[j-1]), float(t_ms[j])
            if p2 == p1: return float(t_ms[j])
            frac = (mid - p1)/(p2 - p1)
            return float(t1 + frac*(t2 - t1))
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

        t_ms, p_MPa = load_series(path)

        # Arrival detection
        rule = ARRIVAL_OVERRIDES.get(s, None)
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

        # P1/P2 per sensor (using *early post-shock* logic)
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

        records.append({
            "sensor": s,
            "x_m": X_BY_SENSOR.get(s, np.nan),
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