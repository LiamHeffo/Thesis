
#!/usr/bin/env python3
"""
l1d_determine_shock_arrival.py
------------------------------
Post-processing for L1d outputs to compute:
  (1) Shock speed vs x from pressure-jump P2/P1 at history locations.
  (2) Time-of-flight (TOF) shock speeds between consecutive history locations.
  (3) Optional comparison to experimental TOF speeds on the same plot.

Inputs this script expects:
  • History files:  history-loc-####.data  (time series at fixed x)
      Header example:
        # 1:t  2:vel  3:L_bar  4:rho  5:p  6:T  7:u  8:a  9:shear_stress..._flux ...
      We read numeric columns each row (ignore '...'), so column indices:
        t = 0, vel = 1, L_bar = 2, rho = 3, p = 4, T = 5, u = 6, a = 7
      Units: time [s], p [Pa], T [K], vel [m/s].
  • A mapping from history index -> x-position [m]. Provide via one of:
      (a) CONFIG["HISTORY_MAP"]: dict like {0: 12.34, 1: 13.56, ...}
      (b) A CSV file CONFIG["HISTORY_MAP_CSV"] with columns: "id,x"
      (c) A uniform lattice from X0 with spacing DX, if neither (a) nor (b) is supplied.

Optional experimental TOF CSV is supported (see CONFIG).

Outputs:
  • postproc/arrival_by_history.csv             (per history location)
  • postproc/tof_speeds_theoretical.csv         (between consecutive history locations)
  • postproc/tof_speeds_experimental.csv        (if EXPERIMENTAL_TOF_CSV provided)
  • postproc/Us_comparison.png                  (Pressure-Jump vs TOF vs Experiment)
"""

# ================= USER CONFIG =================
CONFIG = {
    # Where to scan:
    "DATA_DIR": "HYPULSE_SID_with_profile",                 # directory containing history-loc-*.data
    "OUTPUT_DIR": "postproc",

    # History location -> x-position [m]:
    "HISTORY_MAP_CSV": "history_locations.csv",
    "HISTORY_MAP_DIR": "helper_files",  # dir containing HISTORY_MAP_CSV

    # Experimental TOF CSV (optional). Provide a CSV with columns:
    #  sensor_i, sensor_j, x_mid_m, Us_exp_mps
    "EXPERIMENTAL_TOF_CSV": "helper_files/tof_speeds_experimental.csv",

    # Driven-gas properties (for Us from P2/P1):
    "gamma": 1.4,             # fallback ideal-gas gamma if SDToolbox/Cantera not available
    "a1": 334.0,              # [m/s] reference sound speed for initial driven gas (used for display)

    # Arrival detection parameters (applied to all history locations):
    "ARRIVAL_MODE": "multiplier",   # "multiplier" or "slope"
    "ARRIVAL_FACTOR": 10.0,         # used if mode == "multiplier"; threshold × baseline
    "ARRIVAL_SUSTAIN_MS": 0.02,     # ms of sustain above ~0.9*thr (robustness)
    "BASELINE_FRAC": 0.10,          # first fraction of samples for baseline P1
    "BASELINE_STAT": "median",      # "median" | "mean" | "min"

    # P2 window after arrival (for "first post-shock peak"):
    "POST_GUARD_MS": 0.02,
    "POST_WINDOW_MS": 0.30,
    "SMOOTH_FRAC": 0.01,            # light smoothing fraction for early-peak detection

    # Plot style
    "TITLE": "Shock Speed: Pressure-Jump vs TOF",

    "US_METHOD": "equilibrium",  # "ideal" or "equilibrium" (requires SDToolbox + Cantera)
}

# ================ IMPLEMENTATION ================
import os, re, math, csv
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Optional heavy deps (Cantera + SDToolbox) for equilibrium shock speed
try:
    import cantera as ct
    from sdtoolbox.thermo import soundspeed_fr
    from sdtoolbox.postshock import PostShock_eq
    HAVE_SDTOOLBOX = True
except Exception:
    HAVE_SDTOOLBOX = False

def us_from_pjump(P1_Pa: float, P2_Pa: float, *, method: str = "ideal",
                  gamma: float = 1.4, T1_K: float = 300.0, a1_hint: float | None = None,
                  comp: str = "O2:1 N2:3.76", mech: str = "airNASA9noions.cti",
                  R_air: float = 287.0) -> float:
    """
    Compute shock speed Us from pressure jump P2/P1.
    method = "equilibrium" uses SDToolbox+Cantera PostShock_eq to match P2 by solving for U.
    method = "ideal" uses ideal-gas normal-shock inversion for M1 from P2/P1.
    a1_hint: upstream sound speed; if None, approximated by sqrt(gamma*R_air*T1_K).
    """
    if not (P2_Pa > P1_Pa > 0.0) or not (np.isfinite(P1_Pa) and np.isfinite(P2_Pa)):
        return float("nan")

    if a1_hint is None or not np.isfinite(a1_hint):
        a1_hint = float(np.sqrt(max(gamma*R_air*T1_K, 1e-12)))

    method = (method or "ideal").lower()

    if method.startswith("equil") and HAVE_SDTOOLBOX:
        try:
            # Initial guess from ideal-gas inversion
            r = P2_Pa / P1_Pa
            M1_sq = ((gamma + 1.0) * r + (gamma - 1.0)) / (2.0 * gamma)
            U0 = float(np.sqrt(max(M1_sq, 1.01)) * a1_hint)
            U1 = max(U0*1.1, U0 + 10.0)

            gas1 = ct.Solution(mech); gas1.TPX = T1_K, P1_Pa, comp

            def f(U):
                try:
                    g2 = PostShock_eq(U, P1_Pa, T1_K, comp, mech)
                    return float(g2.P - P2_Pa)
                except Exception:
                    return np.nan

            # Secant method with safeguards
            f0 = f(U0); f1 = f(U1)
            if not np.isfinite(f0): f0 = 0.0
            if not np.isfinite(f1): f1 = f0 * 0.5 if f0 != 0 else 1.0
            U = U1
            for _ in range(50):
                denom = (f1 - f0)
                if denom == 0:
                    U = U1 + 1.0
                else:
                    U = U1 - f1 * (U1 - U0) / denom
                # keep U positive and within a reasonable band
                U = float(max(50.0, min(U, 12000.0)))
                f2 = f(U)
                if np.isfinite(f2) and abs(f2) <= 1e-3*P2_Pa:
                    return U
                U0, f0, U1, f1 = U1, f1, U, f2 if np.isfinite(f2) else f1
            # Fall through to ideal if not converged
        except Exception:
            pass

    # Ideal-gas fallback
    r = P2_Pa / P1_Pa
    M1_sq = ((gamma + 1.0) * r + (gamma - 1.0)) / (2.0 * gamma)
    if not np.isfinite(M1_sq) or M1_sq <= 1.0:
        return float("nan")
    return float(np.sqrt(M1_sq) * a1_hint)



NUM_RE = re.compile(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?')

def extract_nums(line: str) -> List[float]:
    return [float(x) for x in NUM_RE.findall(line)]

def find_history_files(data_dir: Path) -> List[Path]:
    return sorted(data_dir.glob("history-loc-*.data"))

def parse_history_series(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return t_s, p_Pa, vel_mps for one history-loc file.
    Uses numeric-token extraction; ignores '...' elisions.
    Assumes column order per header comment: (t, vel, L_bar, rho, p, T, u, a, ...)
    """
    t, p, vel = [], [], []
    with path.open("r") as fh:
        for line in fh:
            if not line or line.startswith("#"): 
                continue
            nums = extract_nums(line)
            if len(nums) < 6:
                continue
            t.append(nums[0])
            vel.append(nums[1])
            p.append(nums[4])
    return np.array(t, float), np.array(p, float), np.array(vel, float)


def parse_history_series_extra(path: Path):
    """
    Return (t_s, p_Pa, vel_mps, T_K, a_mps) for a history-loc file.
    """
    t, p, vel, T, a = [], [], [], [], []
    with path.open("r") as fh:
        for line in fh:
            if not line or line.lstrip().startswith("#"):
                continue
            nums = extract_nums(line)
            if len(nums) < 8:
                continue
            t.append(nums[0]); vel.append(nums[1]); p.append(nums[4]); T.append(nums[5]); a.append(nums[7])
    return (np.array(t, float), np.array(p, float), np.array(vel, float),
            np.array(T, float), np.array(a, float))



# -------- arrival detection & P1/P2 --------
def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window == 1:
        return x.copy()
    pad = window // 2
    xpad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window)/window
    y = np.convolve(xpad, kernel, mode="same")
    return y[pad:-pad]

def arrival_by_multiplier(t_ms: np.ndarray,
                          p_MPa: np.ndarray,
                          factor: float,
                          *,
                          smooth: bool = True,
                          sustain_ms: float | None = 0.02,
                          baseline_frac: float = 0.10,
                          baseline_stat: str = "median") -> float:
    """Arrival = first time pressure reaches 'factor' × baseline (with optional sustain)."""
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

def estimate_arrival_time_ms(t_ms: np.ndarray, p_MPa: np.ndarray) -> float:
    """Slope-based arrival estimate (robust), used if CONFIG['ARRIVAL_MODE'] != 'multiplier'."""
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
    t_s = t_ms * 1e3
    try:
        dpdt = np.gradient(p_s, t_s)
    except Exception:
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

    # ---- 5) First exceedance or fallback
    idx = np.where(dpdt > thr)[0]
    if idx.size:
        i_arr = int(idx[0])
    else:
        finite_dp = np.where(np.isfinite(dpdt), dpdt, -np.inf)
        i_arr = int(np.argmax(finite_dp))
    i_arr = max(1, min(i_arr, n-2))

    # ---- 6) Mid-level crossing
    p_lo = float(np.nanmedian(p_s[:k]))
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

    return float(t_ms[i_arr])

def estimate_p1_p2(t_ms: np.ndarray, p_MPa: np.ndarray, t_arr_ms: float,
                   *, baseline_frac: float, baseline_stat: str,
                   post_guard_ms: float, post_window_ms: float, smooth_frac: float) -> Tuple[float, float]:
    """
    (P1, P2) with:
      • P1: baseline in first 'baseline_frac' of samples (median/mean/min)
      • P2: first post-shock peak in [t_arr+guard, t_arr+window] found via sign change of dp/dt
    """
    if len(p_MPa) == 0 or not np.isfinite(t_arr_ms):
        return float("nan"), float("nan")

    n = len(p_MPa)
    n0 = max(1, int(baseline_frac * n))
    base = p_MPa[:n0]
    if baseline_stat == "median":
        P1 = float(np.nanmedian(base))
    elif baseline_stat == "mean":
        P1 = float(np.nanmean(base))
    else:
        P1 = float(np.nanmin(base))

    t_start = t_arr_ms + post_guard_ms
    t_end   = t_arr_ms + post_window_ms
    t_ms = np.asarray(t_ms, float); p = np.asarray(p_MPa, float)
    if not (np.isfinite(t_start) and np.isfinite(t_end) and t_end > t_start):
        return float(P1), float("nan")

    i0 = int(np.searchsorted(t_ms, t_start, side="left"))
    i1 = int(np.searchsorted(t_ms, t_end, side="right"))
    i0 = max(1, min(i0, n-2)); i1 = max(i0+1, min(i1, n))
    p_seg = p[i0:i1]; t_seg = t_ms[i0:i1]
    if p_seg.size < 3:
        return float(P1), float("nan")

    win = max(3, int(smooth_frac * p_seg.size))
    if win % 2 == 0: win += 1
    if win > 1:
        kernel = np.ones(win) / win
        p_s = np.convolve(p_seg, kernel, mode="same")
    else:
        p_s = p_seg.copy()

    dp = np.gradient(p_s, t_seg*1e-3)
    jmax = None
    for j in range(1, len(dp)):
        if dp[j-1] > 0 and dp[j] <= 0:
            jmax = j; break
    if jmax is not None:
        P2 = float(p_seg[jmax])
    else:
        P2 = float(np.nanmax(p_seg))
    return float(P1), float(P2)


# --------- Shock speed from P2/P1 ----------
def Us_from_pressure_jump(P1_Pa: float, P2_Pa: float, *, gamma: float = 1.4,
                          T1_K: float = 300.0, comp: str = "O2:1 N2:3.76") -> float:
    """
    Return incident shock speed [m/s] given pre- and post-shock pressures.
    Prefers equilibrium matching via SDToolbox+Cantera; falls back to ideal gas normal shock.
    """
    if not np.isfinite(P1_Pa) or not np.isfinite(P2_Pa) or P2_Pa <= P1_Pa or P1_Pa <= 0.0:
        return float("nan")

    if HAVE_SDTOOLBOX:
        try:
            mech = 'airNASA9noions.cti'
            gas1 = ct.Solution(mech); gas1.TPX = T1_K, P1_Pa, comp
            a_frozen = soundspeed_fr(gas1)
            from scipy.optimize import newton
            def residual(M):
                U = M * a_frozen
                gas2 = PostShock_eq(U, P1_Pa, T1_K, comp, mech)
                return gas2.P - P2_Pa
            M = newton(residual, x0=6.0, tol=1e-6, maxiter=100)
            return float(M * a_frozen)
        except Exception:
            pass

    # Fallback: ideal-gas normal-shock inversion
    r = P2_Pa / P1_Pa
    M1_sq = ((gamma + 1.0) * r + (gamma - 1.0)) / (2.0 * gamma)
    if M1_sq <= 1.0:
        return float("nan")
    # Need a1 to return Us = M1 * a1. We don't know a1 exactly; we can approximate
    # with perfect gas at T1_K (a = sqrt(gamma R T)), but a1 is only used for plot context.
    # We'll return a1 * sqrt(M1_sq), but *a1* isn't known here. Return NaN and let caller handle?
    # Instead, approximate a1 via air at T1_K:
    R = 287.0  # J/kg/K
    a1 = math.sqrt(gamma * R * T1_K)
    return float(a1 * math.sqrt(M1_sq))



# --------- P2/P1 across driven slug (per time block) ----------
def _map_header_indices(header_line: str) -> dict:
    cols = [c.strip().strip(",") for c in header_line[1:].split() if c != "#"]
    return {name: i for i, name in enumerate(cols)}

def compute_shock_speeds_from_slug(slug_path: Path, gamma: float = 1.4, method: str = "ideal", comp: str = "O2:1 N2:3.76", mech: str = "airNASA9noions.cti", R_air: float = 287.0) -> pd.DataFrame:
    """
    Read a driven-slug cells file with multiple '# tindx N' blocks and, for each
    time block, locate the main shock via the largest adjacent pressure ratio.
    Compute Us from P2/P1 and upstream sound speed 'a' from the lower-pressure cell.
    Returns DataFrame ['tindx','x_m','Us_mps'].
    """
    header_idx = None
    rows = []
    with slug_path.open("r") as fh:
        current_t = None
        x_list, p_list, a_list, T_list = [], [], [], []
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#") and ("xmid" in line and "p" in line and "a" in line):
                header_idx = _map_header_indices(line); continue
            if line.startswith("# tindx"):
                # process previous block
                if current_t is not None and x_list:
                    x = np.asarray(x_list,float); p = np.asarray(p_list,float); a = np.asarray(a_list,float)
                    order = np.argsort(x); x, p, a = x[order], p[order], a[order]
                    r = np.maximum(p[1:],p[:-1]) / np.maximum(1e-12, np.minimum(p[1:],p[:-1]))
                    if r.size:
                        i_max = int(np.argmax(r))
                        if r[i_max] > 1.2:
                            if p[i_max] < p[i_max+1]:
                                i_pre, i_post = i_max, i_max+1
                            else:
                                i_pre, i_post = i_max+1, i_max
                            P1, P2 = float(p[i_pre]), float(p[i_post])
                            a1 = float(a[i_pre])
                            rP = P2 / max(P1, 1e-12)
                            M1_sq = ((gamma + 1.0)*rP + (gamma - 1.0)) / (2.0*gamma)
                            Us = float(np.sqrt(max(M1_sq,0.0)) * a1)
                            x_mid = 0.5*(float(x[i_pre]) + float(x[i_post]))
                            rows.append({"tindx": int(current_t), "x_m": x_mid, "Us_mps": Us})
                m = re.search(r'tindx\s+(\d+)', line)
                current_t = int(m.group(1)) if m else None
                x_list, p_list, a_list, T_list = [], [], [], []
                continue
            if line.startswith("# end"):
                if current_t is not None and x_list:
                    x = np.asarray(x_list,float); p = np.asarray(p_list,float); a = np.asarray(a_list,float)
                    order = np.argsort(x); x, p, a = x[order], p[order], a[order]
                    r = np.maximum(p[1:],p[:-1]) / np.maximum(1e-12, np.minimum(p[1:],p[:-1]))
                    if r.size:
                        i_max = int(np.argmax(r))
                        if r[i_max] > 1.2:
                            if p[i_max] < p[i_max+1]:
                                i_pre, i_post = i_max, i_max+1
                            else:
                                i_pre, i_post = i_max+1, i_max
                            P1, P2 = float(p[i_pre]), float(p[i_post])
                            a1 = float(a[i_pre])
                            rP = P2 / max(P1, 1e-12)
                            M1_sq = ((gamma + 1.0)*rP + (gamma - 1.0)) / (2.0*gamma)
                            Us = float(np.sqrt(max(M1_sq,0.0)) * a1)
                            x_mid = 0.5*(float(x[i_pre]) + float(x[i_post]))
                            rows.append({"tindx": int(current_t), "x_m": x_mid, "Us_mps": Us})
                current_t = None
                continue
            if line.startswith("#"):
                continue

            nums = extract_nums(line)
            if len(nums) < 9:
                continue
            xmid = nums[0]; pval = nums[5]; Tval = nums[6] if len(nums) > 6 else np.nan; aval = nums[8] if len(nums) > 8 else np.nan
            if header_idx:
                def at(name, default):
                    i = header_idx.get(name, None)
                    return nums[i] if (i is not None and i < len(nums)) else default
                xmid = at("xmid", xmid)
                pval = at("p", pval)
                Tval = at("T", Tval)
                aval = at("a", aval)
            x_list.append(xmid); p_list.append(pval); a_list.append(aval); T_list.append(Tval)

    return pd.DataFrame(rows).sort_values("x_m").reset_index(drop=True)


def _count_tindx_blocks(path: Path) -> int:
    try:
        with path.open("r") as fh:
            return sum(1 for line in fh if line.startswith("# tindx"))
    except Exception:
        return 0

def choose_driven_slug_file(data_dir: Path, configured: str) -> Path | None:
    """
    Choose a slug file to compute grid-based P2/P1 speeds.
    Preference:
      1) The configured path (absolute or relative to DATA_DIR), if it exists and has >1 tindx blocks.
      2) Among all slug-*-cells.data under DATA_DIR, pick the one with the *most* tindx blocks.
      3) Fall back to the configured path even if it has only 1 block (we'll get just one (x,Us) point).
    """
    c = Path(configured)
    if c.is_file():
        if _count_tindx_blocks(c) > 1:
            return c
        cand = c  # keep as fallback
    else:
        c2 = data_dir / configured
        if c2.is_file():
            if _count_tindx_blocks(c2) > 1:
                return c2
            cand = c2
        else:
            cand = None

    # scan all slug files in DATA_DIR
    best = None; best_n = -1
    for path in sorted(data_dir.glob("slug-*-cells.data")):
        n = _count_tindx_blocks(path)
        if n > best_n:
            best, best_n = path, n

    if best is not None and best_n > 1:
        return best
    return cand

# --------- History x-position mapping ----------
def load_history_map(config: dict, ids_found: List[int]) -> Dict[int, float]:
    # Option A: direct dict
    hm = dict(config.get("HISTORY_MAP", {}))
    if hm:
        return hm
    # Option B: CSV
    csv_path = Path(config.get("HISTORY_MAP_CSV", ""))
    if csv_path.is_file():
        rows = {}
        with csv_path.open("r", newline="") as fh:
            rd = csv.reader(fh)
            for row in rd:
                if not row or row[0].strip().lower() in ("id", "#", "index"): 
                    continue
                try:
                    i = int(float(row[0])); x = float(row[1])
                except Exception:
                    continue
                rows[i] = x
        if rows:
            return rows
    # Option C: lattice
    x0 = float(config.get("X0", 0.0)); dx = float(config.get("DX", 1.0))
    return {i: x0 + i * dx for i in ids_found}


# --------- Main ---------
def main():
    cfg = CONFIG
    data_dir = Path(cfg["DATA_DIR"]).resolve()
    out_dir = Path(cfg["OUTPUT_DIR"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather history files
    hist_files = find_history_files(data_dir)
    if not hist_files:
        raise SystemExit(f"No history-loc-*.data files found in {data_dir}")

    # Extract ids
    ids = []
    for p in hist_files:
        m = re.search(r'history-loc-(\d+)\.data$', p.name)
        ids.append(int(m.group(1)) if m else -1)
    ids = [i for i in ids if i >= 0]
    ids_sorted = sorted(ids)

    # Map id -> x
    xmap = load_history_map(cfg, ids_sorted)

    # Per-history processing
    rows = []
    for p in hist_files:
        m = re.search(r'history-loc-(\d+)\.data$', p.name)
        hid = int(m.group(1)) if m else None
        if hid is None:
            continue
        t_s, p_Pa, vel, T_K, a_mps = parse_history_series_extra(p)
        if t_s.size == 0:
            continue
        t_ms = t_s * 1e3
        p_MPa = p_Pa * 1e-6

        if cfg["ARRIVAL_MODE"].lower().startswith("mult"):
            t_arr = arrival_by_multiplier(
                t_ms, p_MPa, factor=float(cfg["ARRIVAL_FACTOR"]),
                smooth=True, sustain_ms=cfg["ARRIVAL_SUSTAIN_MS"],
                baseline_frac=float(cfg["BASELINE_FRAC"]),
                baseline_stat=str(cfg["BASELINE_STAT"]),
            )
        else:
            t_arr = estimate_arrival_time_ms(t_ms, p_MPa)

        P1_MPa, P2_MPa = estimate_p1_p2(
            t_ms, p_MPa, t_arr,
            baseline_frac=float(cfg["BASELINE_FRAC"]),
            baseline_stat=str(cfg["BASELINE_STAT"]),
            post_guard_ms=float(cfg["POST_GUARD_MS"]),
            post_window_ms=float(cfg["POST_WINDOW_MS"]),
            smooth_frac=float(cfg["SMOOTH_FRAC"]),
        )

        method = str(cfg.get("US_METHOD","ideal"))
        T1_hat = float(np.nanmedian(T_K[:max(1,int(cfg["BASELINE_FRAC"]*len(T_K)))])) if len(T_K)>0 else 300.0
        a1_hat = float(np.nanmedian(a_mps[:max(1,int(cfg["BASELINE_FRAC"]*len(a_mps)))])) if len(a_mps)>0 else np.sqrt(cfg["gamma"]*cfg.get("R_AIR",287.0)*T1_hat)
        Us = us_from_pjump(P1_MPa*1e6, P2_MPa*1e6, method=method, gamma=float(cfg["gamma"]), T1_K=T1_hat, a1_hint=a1_hat, comp=str(cfg.get("EQ_COMP","O2:1 N2:3.76")), mech=str(cfg.get("EQ_MECH","airNASA9noions.cti")), R_air=float(cfg.get("R_AIR",287.0)))

        rows.append({
            "hist_id": hid,
            "x_m": xmap.get(hid, np.nan),
            "arrival_ms": float(t_arr),
            "P1_MPa": float(P1_MPa),
            "P2_MPa": float(P2_MPa),
            "Us_pjump_mps": float(Us),
        })

    df = pd.DataFrame(rows).sort_values("hist_id").reset_index(drop=True)
    df.to_csv(out_dir / "arrival_by_history.csv", index=False)

    # TOF speeds (theoretical) between consecutive history locations with finite arrivals
    df_valid = df[np.isfinite(df["arrival_ms"]) & np.isfinite(df["x_m"])].copy()
    df_valid = df_valid.sort_values("x_m")

    tof_rows = []
    for (i1, r1), (i2, r2) in zip(df_valid.iloc[:-1].iterrows(), df_valid.iloc[1:].iterrows()):
        dx = float(r2["x_m"] - r1["x_m"])
        dt_ms = float(r2["arrival_ms"] - r1["arrival_ms"])
        if dt_ms > 0 and np.isfinite(dx):
            Us_tof = dx / (dt_ms * 1e-3)
            tof_rows.append({
                "hist_i": int(r1["hist_id"]), "x1_m": float(r1["x_m"]), "t1_ms": float(r1["arrival_ms"]),
                "hist_j": int(r2["hist_id"]), "x2_m": float(r2["x_m"]), "t2_ms": float(r2["arrival_ms"]),
                "x_mid_m": 0.5*(float(r1["x_m"]) + float(r2["x_m"])),
                "dx_m": dx, "dt_ms": dt_ms, "Us_tof_mps": Us_tof,
            })
    df_tof = pd.DataFrame(tof_rows)
    if not df_tof.empty:
        df_tof.to_csv(out_dir / "tof_speeds_theoretical.csv", index=False)

    # Experimental TOF (optional external CSV)
    df_exp = pd.DataFrame(columns=["sensor_i", "sensor_j", "x_mid_m", "Us_exp_mps"])
    exp_csv = Path(cfg.get("EXPERIMENTAL_TOF_CSV", ""))
    if exp_csv.is_file():
        try:
            df_exp = pd.read_csv(exp_csv)
            needed = {"sensor_i","sensor_j","x_mid_m","Us_exp_mps"}
            if not needed.issubset(set(c.strip() for c in df_exp.columns)):
                # try to coerce flexible headers
                cols = {c.lower().strip(): c for c in df_exp.columns}
                df_exp = df_exp.rename(columns={cols.get("sensor_i","sensor_i"):"sensor_i",
                                                cols.get("sensor_j","sensor_j"):"sensor_j",
                                                cols.get("x_mid_m","x_mid_m"):"x_mid_m",
                                                cols.get("us_exp_mps","us_exp_mps"):"Us_exp_mps"})
            df_exp = df_exp[["sensor_i","sensor_j","x_mid_m","Us_exp_mps"]].copy()
            df_exp.to_csv(out_dir / "tof_speeds_experimental.csv", index=False)
        except Exception as e:
            print(f"[WARN] Could not read experimental TOF CSV '{exp_csv}': {e}")

    
# Plot comparison
    fig, ax = plt.subplots(figsize=(9,5))

    # Compute grid-based P2/P1 Us(x) from the driven slug across tindx
    slug_name = CONFIG.get("DRIVEN_SLUG_FILE", "slug-0002-cells.data")
    slug_path = choose_driven_slug_file(data_dir, slug_name)

    df_grid = pd.DataFrame(columns=["x_m","Us_mps"])
    if slug_path is not None:
        try:
            df_grid = compute_shock_speeds_from_slug(slug_path, gamma=float(cfg.get("gamma",1.4)), method=str(cfg.get("US_METHOD","ideal")), comp=str(cfg.get("EQ_COMP","O2:1 N2:3.76")), mech=str(cfg.get("EQ_MECH","airNASA9noions.cti")), R_air=float(cfg.get("R_AIR",287.0)))
        except Exception as e:
            print(f"[WARN] Could not compute grid-based P2/P1 speeds from '{slug_path}': {e}")

    # Pressure-jump speed from grid — interpolate between shock positions (no extrapolation)
    if not df_grid.empty:
        df_grid = df_grid.dropna(subset=["x_m","Us_mps"]).sort_values("x_m")
        xg = df_grid["x_m"].to_numpy(float)
        yg = df_grid["Us_mps"].to_numpy(float)
        x_line = np.linspace(xg.min(), xg.max(), 600)
        y_line = np.interp(x_line, xg, yg)
        ax.plot(x_line, y_line, '-', lw=1.8, label="Pressure-jump (grid-based)")

    # TOF speeds at midpoints (theoretical)
    if not df_tof.empty:
        ax.scatter(df_tof["x_mid_m"], df_tof["Us_tof_mps"], s=28, marker="^", label="Time-of-flight (theoretical)")

    # Experimental TOF speeds at midpoints
    if not df_exp.empty:
        ax.scatter(df_exp["x_mid_m"], df_exp["Us_exp_mps"], s=28, marker="s", label="Time-of-flight (experimental)")

    ax.set_xlabel("x (m)")
    ax.set_ylabel("Shock speed, Us (m/s)")
    ax.set_title(CONFIG.get("TITLE","Shock Speed: Pressure-Jump vs TOF"))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "Us_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


    print(f"[OK] Wrote:\n  {out_dir/'arrival_by_history.csv'}\n  {out_dir/'tof_speeds_theoretical.csv'} (if non-empty)\n  {out_dir/'Us_comparison.png'}")
    if exp_csv.is_file():
        print(f"  {out_dir/'tof_speeds_experimental.csv'}")

if __name__ == "__main__":
    main()