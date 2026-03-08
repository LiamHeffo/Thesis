# determine_shock_arrival_updated.py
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
import time
from shock_mach_calc import compute_shock_mach, compute_shock_mach_theory

# ---------------- USER SETTINGS ----------------
SHOT_LABEL = "Donner_Thesis_Ethylene"

# Sensors (inclusive)
SENSOR_START = 28
SENSOR_END   = 65
SENSORS = list(range(SENSOR_START, SENSOR_END + 1))

# Geometry: starting x and spacing
X0 = 0.6     # [m] x-position at SENSOR_START
DX = 0.1     # [m] spacing between successive sensors
L_DRIVER = 0.5   # [m] normalisation length L for t*a1/L
a1 = 334.0       # [m/s] driven-gas sound speed (fill)

# Driver gas properties
filename = "cj_state.txt"

with open(filename, "r") as f:
    reader = csv.DictReader(f)
    row = next(reader)  # read the first (and only) data row

# Convert strings to floats
P_cj = float(row["P_CJ [Pa]"])
T_cj = float(row["T_CJ [K]"])
a42  = float(row["a_eq [m/s]"])
cj_speed = float(row["cj_speed [m/s]"])
u2   = float(row["u2 [m/s]"])
gamma42_eq = float(row["gamma42 [m/s]"])
print(f"gamma42_eq = {gamma42_eq:.6f} m/s")
M42 = u2/ a42  # Mach number behind the shock
print(f"M42 = {M42:.3g} (u2={u2:.3f} m/s, a42={a42:.3f} m/s)")

q100 = 'O2:3 C2H4:1'  # driver mixture (used only to build the isentrope)
driver_mech = 'Blanquart2018.cti'

# Now you can use them:
L_DRIVER = 0.5   # [m]
a1 = 334.0       # [m/s]
T1_ASSUMED_K = 300.0  # [K] assumed driven-gas temperature for calc_Us
print(f"\nRead from file: P_CJ={P_cj*1e-6:.2f} MPa, T_CJ={T_cj:.2f} K")
print(f"a42 = {a42:.2f} m/s, cj_speed = {cj_speed:.2f} m/s, u2 = {u2:.2f} m/s")
u_ref = 293     # [m/s]

# Use "t_star" (recommended to match the theory formula as coded),
# or "t_a1_over_L" if you prefer that normalization.
TIME_KEY = "t_a1_over_L"  # or "t_star"

# Where to read/write:
BASE_DIRS = [Path("."), Path("hist")]     # where your Sxx files live
OUTPUT_DIR = Path("postproc")             # write results here
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DRIVER_PROFILE_CSV = Path("driver_profile.csv")  # NEW: source for P42 (Pa)           # write results here
# ------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Arrival detection parameters (applied to all sensors)
DEFAULT_ARRIVAL_RULE = {
    "mode": "multiplier",
    "factor": 10.0,        # threshold (× baseline)
    "smooth": False,
    "sustain_ms": 0.02,
    "baseline_frac": 0.10,
    "baseline_stat": "min",
}
ARRIVAL_OVERRIDES = {s: DEFAULT_ARRIVAL_RULE.copy() for s in SENSORS}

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

# ---------------- P1/P2 and shock speed ----------------
def estimate_p1_p2_for_sensor(
    t_ms: np.ndarray,
    p_MPa: np.ndarray,
    ) -> tuple[float, float]:
    """
    Returns (P1_MPa, P2_MPa) for one sensor:
      - P1: baseline over the first 'baseline_frac' of samples (median/mean/min)
      - P2: largest pressure value in the entire file (global max)
    """
    if len(p_MPa) == 0:
        return float("nan"), float("nan")
    P1 = float(np.nanmin(p_MPa))  # default to min if no baseline calc
    P2 = float(np.nanmax(p_MPa))  # global max across the whole record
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

def mach_powerlaw(t_nd: np.ndarray, M0: float, alpha: float, beta: float) -> np.ndarray:
    """
    M(t) = M0 / (1 + beta * t / alpha)^alpha
    with t already in the non-dimensional form you're plotting.
    """
    t_nd = np.asarray(t_nd, float)
    # print(f"mach_powerlaw: M0={M0}, alpha={alpha}, beta={beta}")
    return M0 * (1.0 + (beta * t_nd / alpha)) ** (-alpha)

def get_P42_from_driver_profile(csv_path: Path = Path("driver_profile.csv")) -> float:
    """
    Read driver_profile.csv and return max pressure in MPa.
    Expects a 'p' column (Pa). If headers exist, picks the first column
    whose name starts with 'p'; otherwise uses column index 1.
    """
    if not csv_path.is_file():
        raise FileNotFoundError(f"{csv_path} not found")
    df = pd.read_csv(csv_path, comment="#")
    # Try to find a pressure column by name
    p_col = None
    for c in df.columns:
        if str(c).strip().lower().startswith("p"):
            p_col = c
            break
    if p_col is None:
        # no header or couldn't match; fall back to second column
        if df.shape[1] < 2:
            raise ValueError("driver_profile.csv does not have at least two columns")
        p_col = df.columns[1]
    p_pa = pd.to_numeric(df[p_col], errors="coerce").to_numpy()
    if not np.isfinite(p_pa).any():
        raise ValueError("No valid pressure data found in driver_profile.csv")
    return float(np.nanmax(p_pa)) * 1e-6  # Pa -> MPa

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


# ---------------- main processing ----------------
def main():
    records = []
    all_maxP, firstP = [], []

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

        # P1/P2 per sensor
        P1_MPa_s, P2_MPa_s = estimate_p1_p2_for_sensor(t_ms, p_MPa)

        # Shock speed from pressure jump
        Us_mps = np.nan
        if np.isfinite(P1_MPa_s) and np.isfinite(P2_MPa_s) and P2_MPa_s > P1_MPa_s and P1_MPa_s > 0.0:
            try:
                Us_mps = calc_Us(P1_MPa_s*1e6, 300.0, P2_MPa_s*1e6)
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

        all_maxP.append(np.nanmax(p_MPa) if len(p_MPa) else np.nan)
        if len(p_MPa):
            firstP.append(float(p_MPa[0]))

    if not records:
        raise SystemExit("No sensor files found; nothing to do.")

    df = pd.DataFrame(records).sort_values("sensor").reset_index(drop=True)

    df["M_calc"] = df["Us_calc_mps"] / a1
    df["ta1_over_L_sensor"] = (df["arrival_ms"] * 1e-3) * (a1 / L_DRIVER)

    # Save outputs
    df.to_csv(OUTPUT_DIR / "pressure_jump_per_sensor.csv", index=False)

    P1_MPa = float(np.nanmin(firstP)) if firstP else float("nan")
    try:
        P42_MPa = get_P42_from_driver_profile(DRIVER_PROFILE_CSV)
        # print(f"\nP42 from {DRIVER_PROFILE_CSV}: {P42_MPa:.6g} MPa")
    except Exception as e:
        P42_MPa = float(np.nanmax(all_maxP)) if all_maxP else float("nan")
        print(f"\n[WARN] Could not read {DRIVER_PROFILE_CSV} for P42 ({e}); "
            f"falling back to max over sensors: {P42_MPa:.6g} MPa")

    print(f"P1 (baseline): {P1_MPa:.6g} MPa, P42 (max): {P42_MPa:.6g} MPa")

    if np.isfinite(P1_MPa) and P1_MPa > 0 and np.isfinite(P42_MPa):
        P_ratio = P42_MPa / P1_MPa
        a_ratio = a42 / a1
        beta_pw = 0.840 * (P_ratio ** (-0.341)) * (a_ratio ** 1.75)
        alpha_pw = (((math.log10(P_ratio) - 15.16)/42.47) ** 2) * math.log10(P_ratio) + (a_ratio - 1.74)/62.9

        with open(OUTPUT_DIR/"powerlaw_params.json", "w") as f:
            json.dump({
                "P1_MPa": P1_MPa, "P42_MPa": P42_MPa,
                "P42_over_P1": P_ratio, "a42_over_a1": a_ratio,
                "alpha_from_formula": alpha_pw, "beta_from_formula": beta_pw
            }, f, indent=2)
        print("\nAlpha/Beta (from formula):")
        print(f"  alpha = {alpha_pw:.6g}")
        print(f"  beta  = {beta_pw:.6g}")
    else:
        print("\nCould not compute alpha/beta from formula (missing/invalid P1 or P42).")

    print("calculate M0 from P2 data...")
    start = time.perf_counter()

    # M0 = compute_shock_mach(P1_MPa * 1e6, 300.0, P_cj, T_cj, u2, q100, driver_mech)
    M0 = compute_shock_mach_theory(P42_MPa / P1_MPa, 1.4, gamma42_eq, a1, a42, M42)
    # M0 = 8.47
    # alpha_pw = 0.312
    # beta_pw = 1.12

    end = time.perf_counter()
    print(f"Computed M0 = {M0:.3g} (in {end - start:.3f} seconds)")

    # Plot: Mach vs t*a1/L (pressure-jump only)
    try:
        mask = np.isfinite(df["M_calc"]) & np.isfinite(df["ta1_over_L_sensor"])
        if mask.any():
            fig, ax = plt.subplots()
            ax.scatter(df.loc[mask, "ta1_over_L_sensor"],
                       df.loc[mask, "M_calc"],
                       s=25, label="Pressure-jump (per sensor)")
            try:
                if np.isfinite(alpha_pw) and np.isfinite(beta_pw) and alpha_pw > 0 and beta_pw > 0:
                    x_axis_powerlaw = np.linspace(0.0, float(df.loc[mask, "ta1_over_L_sensor"].max()) * 1.1, 1000)
                    Ms_theory = mach_powerlaw(x_axis_powerlaw, M0, alpha_pw, beta_pw)
                    ax.plot(x_axis_powerlaw, Ms_theory, "-", label=f"Theory: α={alpha_pw:.3g}, β={beta_pw:.3g}")
            except NameError:
                print(f'WARNING: alpha_pw/beta_pw not computed; skipping theory curve overlay.')
                pass  # alpha_pw/beta_pw not computed (that's okay)

            ax.set_xlabel(r"$t\,a_1/L$ (dimensionless)")
            ax.set_ylabel("Mach number")
            ax.grid(True, alpha=0.3)
            ax.legend()
            ax.set_ylim(2.0, 9.0)
            ax.set_xlim(0.0, 1.5)

            fig.tight_layout()
            plt.savefig(OUTPUT_DIR / "Mach_vs_ta1_over_L.png", dpi=200, bbox_inches="tight")
            plt.close(fig)
        else:
            print("[INFO] No valid points to plot for Mach vs t*a1/L.")
    except Exception as e:
        print(f"[WARN] Could not generate Mach_vs_ta1_over_L plot: {e}")

    print(f"\nSaved outputs in: {OUTPUT_DIR.resolve()}")
    return df

if __name__ == "__main__":
    main()
