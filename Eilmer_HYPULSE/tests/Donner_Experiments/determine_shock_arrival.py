# determine_shock_arrival.py
import os, json, math
from pathlib import Path
from typing import Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cantera as ct
from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import PostShock_eq
from scipy.optimize import newton
from shock_mach_calc import compute_shock_mach, compute_shock_mach_theory
from demo_CJstate_isentrope import compute_cj_state
import time
import csv

# ---------------- USER SETTINGS ----------------
SHOT_LABEL = "Donner_Thesis_Ethylene"  
# Sensors S26..S66 (inclusive)
SENSOR_START = 28
SENSOR_END   = 40
SENSORS = list(range(SENSOR_START, SENSOR_END + 1))

# Geometry (from your cst.lua): S26 at x=0.5 m, then +0.1 m each sensor
X0 = 1.1     # x-position of S28 [m]
DX = 0.3     # spacing between successive sensors [m]

# Optional: absolute positions by sensor (handy for debugging/plots)
X_BY_SENSOR = {s: X0 + (s - SENSOR_START) * DX for s in SENSORS}

# Distances (m) between consecutive sensors: (S26->S27), ..., (S65->S66)
DX_BY_PAIR = { (s, s+1): X_BY_SENSOR[s+1] - X_BY_SENSOR[s]
               for s in range(SENSOR_START, SENSOR_END) }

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
print(f"\nRead from file: P_CJ={P_cj*1e-6:.2f} MPa, T_CJ={T_cj:.2f} K")
print(f"a42 = {a42:.2f} m/s, cj_speed = {cj_speed:.2f} m/s, u2 = {u2:.2f} m/s")
u_ref = 293     # [m/s]
P1_override_MPa: Optional[float] = None  # set to number to force P1, else inferred

# Per-sensor arrival overrides
# For S31, use a pressure-multiplier threshold (e.g., 35× the pre-shock baseline).
# One rule to use for every sensor
DEFAULT_ARRIVAL_RULE = {
    "mode": "multiplier",
    "factor": 10.0,        # <-- your chosen threshold (× baseline)
    "smooth": False,
    "sustain_ms": 0.02,
    "baseline_frac": 0.10,
    "baseline_stat": "median",
}

# Apply to ALL sensors (S26..S66)
ARRIVAL_OVERRIDES = {s: DEFAULT_ARRIVAL_RULE.copy() for s in SENSORS}

# Use "t_star" (recommended to match the theory formula as coded),
# or "t_a1_over_L" if you prefer that normalization.
TIME_KEY = "t_a1_over_L"  # or "t_star"

# Where to read/write:
BASE_DIRS = [Path("."), Path("hist")]     # where your Sxx files live
OUTPUT_DIR = Path("postproc")  
DRIVER_PROFILE_CSV = Path("driver_profile.csv")  # NEW: source for P42 (Pa)           # write results here
# ------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window == 1: return x.copy()
    pad = window // 2
    xpad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window)/window
    y = np.convolve(xpad, kernel, mode="same")
    return y[pad:-pad]

def estimate_arrival_time_ms(t_ms: np.ndarray, p_MPa: np.ndarray) -> float:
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

def compute_baseline(p_MPa: np.ndarray, frac: float = 0.10, stat: str = "median") -> float:
    n = len(p_MPa)
    k = max(5, int(frac * n))
    segment = p_MPa[:k]
    return float(np.median(segment)) if stat == "median" else float(np.mean(segment))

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

    P0 = compute_baseline(p_MPa, frac=baseline_frac, stat=baseline_stat)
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

def calc_Us(P1, T1, P2_actual):
    mech = 'airNASA9noions.cti'
    q = 'O2:1 N2:3.76'
    gas1 = ct.Solution(mech)
    gas1.TPX = T1,P1,q
    af1 = soundspeed_fr(gas1)

    def calc_P2_guess(M):
        speed = M*af1
        gas2 = PostShock_eq(speed,P1,T1,q,mech)
        P2 = gas2.P
        return P2 - P2_actual
    
    M = newton(calc_P2_guess, x0=6.0, tol=1e-6, maxiter=100)
    return M*af1

# --- helpers to extract P1 and P2 from one sensor trace ----------------------
def estimate_p1_p2_for_sensor(
    t_ms: np.ndarray,
    p_MPa: np.ndarray,
    t_arr_ms: float,
    *,
    baseline_frac: float = 0.10,
    baseline_stat: str = "median",
    post_buffer_ms: float = 0.05,
    post_quantile: float = 95.0
) -> tuple[float, float]:
    """
    Returns (P1_MPa, P2_MPa) for one sensor:
      - P1: baseline over the first 'baseline_frac' of samples (median/mean)
      - P2: robust post-shock level: 'post_quantile' percentile after (arrival + buffer)
    Fallbacks to max() if there aren't enough post-arrival points.
    """
    if len(p_MPa) == 0:
        return float("nan"), float("nan")

    P1 = compute_baseline(p_MPa, frac=baseline_frac, stat=baseline_stat)

    if not np.isfinite(t_arr_ms):
        # no arrival → cannot form P2; return NaN
        return float(P1), float("nan")

    j0 = int(np.searchsorted(t_ms, t_arr_ms + post_buffer_ms))
    if j0 < len(p_MPa) - 3:
        P2 = float(np.percentile(p_MPa[j0:], post_quantile))
    else:
        P2 = float(np.nanmax(p_MPa))  # last resort
    return float(P1), float(P2)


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



# ---------- compute arrivals ----------
records, all_maxP, firstP = [], [], []
for s in SENSORS:
    path = find_file(s)
    if not path:
        print(f"WARNING: missing file for S{s}; skipping.")
        continue
    t_ms, p_MPa = load_series(path)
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

    # NEW: per-sensor P1/P2 estimates
    P1_MPa_s, P2_MPa_s = estimate_p1_p2_for_sensor(
        t_ms, p_MPa, t_arr,
        baseline_frac=float(DEFAULT_ARRIVAL_RULE["baseline_frac"]),
        baseline_stat=str(DEFAULT_ARRIVAL_RULE["baseline_stat"]),
        post_buffer_ms=0.05,   # small buffer after arrival
        post_quantile=95.0     # robust post-shock level
    )

    records.append({
        "sensor": s,
        "arrival_ms": t_arr,
        "file": str(path),
        "P1_MPa": P1_MPa_s,
        "P2_MPa": P2_MPa_s
    })
    all_maxP.append(np.nanmax(p_MPa))
    if len(p_MPa): firstP.append(float(p_MPa[0]))

if not records:
    raise SystemExit("No sensor files found; nothing to do.")

df_arr = pd.DataFrame(records).sort_values("sensor").reset_index(drop=True)
df_arr.to_csv(OUTPUT_DIR/"shock_arrival_times.csv", index=False)
print("Arrival times (ms):")
print(df_arr[["sensor","arrival_ms"]])

T1_assumed_K = 300.0  # change if you have a better estimate per run

def _safe_calc_Us(row):
    P1 = row["P1_MPa"]; P2 = row["P2_MPa"]
    if not (np.isfinite(P1) and P1 > 0 and np.isfinite(P2) and P2 > P1):
        return float("nan")
    try:
        return float(calc_Us(P1*1e6, T1_assumed_K, P2*1e6))  # returns m/s
    except Exception:
        return float("nan")

df_arr["Us_calc_mps"] = df_arr.apply(_safe_calc_Us, axis=1)

#--- map pairwise ToF speeds to per-sensor values ---------------------------
# For sensor s, take average of upstream pair (s-1->s) and downstream pair (s->s+1) if present.
Us_tof_by_sensor = {}
for _, r in df_pairs.iterrows():
    s0, s1 = map(int, r["pair"].split("->"))
    Us = float(r["Us_mps"])
    Us_tof_by_sensor.setdefault(s0, []).append(Us)  # downstream speed tied to upstream sensor
    Us_tof_by_sensor.setdefault(s1, []).append(Us)  # and to downstream sensor as well

df_arr["Us_tof_mps"] = df_arr["sensor"].apply(
    lambda s: float(np.mean(Us_tof_by_sensor[s])) if s in Us_tof_by_sensor else float("nan")
)

# Compare
df_arr["dUs_mps"] = df_arr["Us_tof_mps"] - df_arr["Us_calc_mps"]
df_arr["rel_err_%"] = 100.0 * df_arr["dUs_mps"] / df_arr["Us_tof_mps"]

# Save a tidy comparison table
cols = ["sensor","arrival_ms","P1_MPa","P2_MPa","Us_calc_mps","Us_tof_mps","dUs_mps","rel_err_%"]
df_arr[cols].to_csv(OUTPUT_DIR/"sensor_speed_comparison.csv", index=False)
print("\nPer-sensor speed comparison (calc_Us vs ToF):")
print(df_arr[cols])


# ---------- build pairwise table ----------
rows = []
for (s0, s1), dx in DX_BY_PAIR.items():
    r0 = df_arr[df_arr["sensor"] == s0]
    r1 = df_arr[df_arr["sensor"] == s1]
    if r0.empty or r1.empty: 
        continue
    t0 = float(r0["arrival_ms"].values[0])
    t1 = float(r1["arrival_ms"].values[0])
    dt_ms = (t1 - t0)
    dt_us = dt_ms*1e3
    Us = dx / (dt_ms*1e-3)     # m/s
    Ms = Us / a1
    t_mid_ms = t0 + 0.5*dt_ms
    t_star = (t_mid_ms*1e-3) * (u_ref / L_DRIVER)              # dimensionless
    t_a1_over_L = (t_mid_ms * 1e-3 * a1) / L_DRIVER                # dimensionless
    rows.append({
        "pair": f"S{s0}->S{s1}", "dx_m": dx, "dt_us": dt_us,
        "Us_mps": Us, "Ms": Ms, "t_mid_ms": t_mid_ms,
        "t_star": t_star, "t_a1_over_L": t_a1_over_L
    })

df_pairs = pd.DataFrame(rows)
df_pairs.to_csv(OUTPUT_DIR/"shock_travel_summary.csv", index=False)
print("\nPairwise summary:")
print(df_pairs)

# ---------- alpha,beta from your multivariate form ----------
P1_MPa = (float(np.median(firstP)) if (P1_override_MPa is None and firstP)
          else float(P1_override_MPa) if P1_override_MPa is not None else float("nan"))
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
    beta_pw = 0.814 * (P_ratio ** (-0.337)) * (a_ratio ** 1.75)
    alpha_pw = (((math.log10(P_ratio) - 15.2)/42.16) ** 2) * math.log10(P_ratio) + (a_ratio - 2.15)/63.17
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

# -------------------- Ms vs time with power-law overlays ----------------------
if not df_pairs.empty:
    # Select the x variable and prepare data ordered in time
    t_nd = df_pairs[TIME_KEY].to_numpy(float)
    t_star = df_pairs["t_star"].to_numpy(float)
    Ms_data = df_pairs["Ms"].to_numpy(float)
    order = np.argsort(t_nd)
    t_nd = t_nd[order]
    t_star = t_star[order]
    Ms_data = Ms_data[order]
    # print(f'Ms_data: {Ms_data}')

    print("calculate M0 from P2 data...")
    start = time.perf_counter()
    # Reference Mach number M0 = earliest data point (acts as the "initial" Mach)
    # M0 = calc_Us(P1_MPa * 1e6, 300, P42_MPa * 1e6) if np.isfinite(P1_MPa) and np.isfinite(P42_MPa) else float("nan")

    M0 = compute_shock_mach(P1_MPa * 1e6, 300.0, P_cj, T_cj, u2, q100, driver_mech)

    # M0 = compute_shock_mach_theory(P42_MPa / P1_MPa, 1.4, gamma42_eq, a1, a42, M42)

    end = time.perf_counter()
    print(f"Computed M0 = {M0:.3g} (in {end - start:.3f} seconds)")

    # Dense time vector for smooth curves
    t_dense = np.linspace(max(1e-9, float(t_nd.min()) * 0.9),
                          float(t_nd.max()) * 1.1, 400)
    
    t_nd_dense = np.linspace(max(1e-9, float(t_nd.min()) * 0.9),
                          float(t_nd.max()) * 1.1, 400)
    
    x_axis_powerlaw = np.linspace(0.0, float(t_nd.max()) * 1.1, 1000)


    fig, ax = plt.subplots()
    ax.plot(t_nd, Ms_data, "o", label="Travel-time data")
    ax.set_xlabel(f"{TIME_KEY} (dimensionless)")
    ax.set_ylabel("Average Mach number (Ms)")
    ax.set_ylim(2.0, 8.0)
    ax.set_xlim(0.0, 1.5)
    ax.grid(True, alpha=0.3)

    # Overlay: theory curve using alpha_pw, beta_pw if available
    try:
        if np.isfinite(alpha_pw) and np.isfinite(beta_pw) and alpha_pw > 0 and beta_pw > 0:
            Ms_theory = mach_powerlaw(x_axis_powerlaw, M0, alpha_pw, beta_pw)
            ax.plot(x_axis_powerlaw, Ms_theory, "-", label=f"Theory: α={alpha_pw:.3g}, β={beta_pw:.3g}")
    except NameError:
        print(f'WARNING: alpha_pw/beta_pw not computed; skipping theory curve overlay.')
        pass  # alpha_pw/beta_pw not computed (that's okay)

    # Overlay: best fit curve, if you computed alpha_fit/beta_fit earlier
    try:
        if np.isfinite(alpha_fit) and np.isfinite(beta_fit) and alpha_fit > 0 and beta_fit > 0:
            Ms_fit_curve = mach_powerlaw(t_dense, M0, alpha_fit, beta_fit)
            ax.plot(t_dense, Ms_fit_curve, "--", label=f"Fit: α={alpha_fit:.3g}, β={beta_fit:.3g}")
    except NameError:
        pass  # fit not performed or not enough pairs; silently skip

    ax.legend()
    fig.tight_layout()
    plt.savefig(OUTPUT_DIR / "Ms_vs_time_overlay.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- scatter: calc_Us vs ToF ------------------------------------------------
    try:
        mask = np.isfinite(df_arr["Us_calc_mps"]) & np.isfinite(df_arr["Us_tof_mps"])
        x = df_arr.loc[mask, "Us_tof_mps"].to_numpy(float)
        y = df_arr.loc[mask, "Us_calc_mps"].to_numpy(float)
        if x.size:
            fig, ax = plt.subplots()
            ax.scatter(x, y, s=25, label="Sensors")
            lo = min(x.min(), y.min()); hi = max(x.max(), y.max())
            ax.plot([lo, hi], [lo, hi], lw=1.5, label="y = x")
            ax.set_xlabel("Shock speed from ToF (m/s)")
            ax.set_ylabel("Shock speed from pressure jump calc_Us (m/s)")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            plt.savefig(OUTPUT_DIR/"Us_calc_vs_ToF.png", dpi=180, bbox_inches="tight")
            plt.close(fig)
    except Exception as e:
        print(f"[WARN] Could not produce scatter plot: {e}")

print(f"\nSaved outputs in: {OUTPUT_DIR.resolve()}")
