# HYPULSE M8 Condition

from dataclasses import dataclass
import re
import numpy as np
from typing import Callable, Tuple, Dict, Any, Sequence

@dataclass
class DriverProfile:
    x: np.ndarray
    p: np.ndarray
    T: np.ndarray
    u: np.ndarray
    contact_x: float

    def p_of_x(self) -> Callable[[float], float]:
        return _interp1d_clamped(self.x, self.p)

    def T_of_x(self) -> Callable[[float], float]:
        return _interp1d_clamped(self.x, self.T)

    def u_of_x(self) -> Callable[[float], float]:
        return _interp1d_clamped(self.x, self.u)

def _parse_numbers(line: str):
    # accept commas/semicolons/whitespace as separators; scientific notation OK
    m = re.findall(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?', line)
    if len(m) >= 4:
        # return up to 5 numbers (x,p,T,u,contact)
        nums = [float(v) for v in m[:5]]
        # pad to length 5
        while len(nums) < 5:
            nums.append(np.nan)
        return nums
    return None

def load_driver_profile(csv_path: str) -> DriverProfile:
    xs, ps, Ts, us = [], [], [], []
    contact_x = None
    numeric_row_count = 0
    with open(csv_path, 'r') as fh:
        for raw in fh:
            parsed = _parse_numbers(raw)
            if not parsed:
                continue
            x, p, T, u, c = parsed
            numeric_row_count += 1
            if numeric_row_count == 2 and np.isfinite(c):
                contact_x = float(c)
            xs.append(x); ps.append(p); Ts.append(T); us.append(u)
    if len(xs) < 2:
        raise ValueError(f"Profile file '{csv_path}' must contain at least two numeric data rows.")
    if contact_x is None:
        raise ValueError(f"Could not read contact surface (2nd numeric row, 5th column) from '{csv_path}'")
    # sort by x
    idx = np.argsort(xs)
    xs = np.array(xs, dtype=float)[idx]
    ps = np.array(ps, dtype=float)[idx]
    Ts = np.array(Ts, dtype=float)[idx]
    us = np.array(us, dtype=float)[idx]
    print(f"[driver profile] Loaded {len(xs)} rows from {csv_path}. "
          f"x-range=[{xs[0]:.6g},{xs[-1]:.6g}] m; contact_x={contact_x:.6g} m")
    return DriverProfile(xs, ps, Ts, us, float(contact_x))

def _interp1d_clamped(xs: np.ndarray, ys: np.ndarray) -> Callable[[float], float]:
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size or xs.size < 2:
        raise ValueError("interp1d_clamped: xs and ys must be 1D, same length, with at least 2 points.")
    def f(x: float) -> float:
        x = float(x)
        if x <= xs[0]:
            return float(ys[0])
        if x >= xs[-1]:
            return float(ys[-1])
        # find right index with binary search
        i = int(np.searchsorted(xs, x, side='right'))
        x0, x1 = xs[i-1], xs[i]
        y0, y1 = ys[i-1], ys[i]
        t = (x - x0) / (x1 - x0)
        return float(y0 + t*(y1 - y0))
    return f

def make_driver_ic_functions(profile: DriverProfile) -> Dict[str, Callable[[float], float]]:
    """
    Returns dict of callables:
        {'p': p_of_x, 'T': T_of_x, 'u': u_of_x, 'contact_x': contact_x_value}
    """
    return {
        'p': profile.p_of_x(),
        'T': profile.T_of_x(),
        'u': profile.u_of_x(),
        'contact_x': lambda: profile.contact_x,
    }

def sample_profile_over_segment(profile: DriverProfile, xL: float, xR: float, ncells: int) -> Dict[str, np.ndarray]:
    """
    Sample the profile onto `ncells` cell-centre points spanning [xL, xR].
    Returns a dict with keys 'x','p','T','u' (1D numpy arrays).
    """
    if ncells < 1:
        raise ValueError("ncells must be >= 1")
    xc = np.linspace(xL, xR, ncells, endpoint=False) + 0.5*(xR-xL)/ncells
    p = np.vectorize(profile.p_of_x())(xc)
    T = np.vectorize(profile.T_of_x())(xc)
    u = np.vectorize(profile.u_of_x())(xc)
    return {'x': xc, 'p': p, 'T': T, 'u': u}

# --- Example usage (leave commented; caller will wire this into L1d specifics) ---
# prof = load_driver_profile("postproc/driver_profile.csv")
# ic_funcs = make_driver_ic_functions(prof)
# # e.g., get p,T,u at arbitrary x:
# p_here = ic_funcs['p'](x_query)
# T_here = ic_funcs['T'](x_query)
# u_here = ic_funcs['u'](x_query)
# cx = ic_funcs['contact_x']()
#
# # Or sample along your driver segment:
# driver_segment = sample_profile_over_segment(prof, xL=0.0, xR=cdrL+ddrL, ncells=200)
# # Then use driver_segment['p'][i], etc., to set per-cell initial states.

# =============================
# Driver IC: function + piecewise slugs
# =============================
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

#interpolates p,T,u and switches massf at contact_x
def make_driver_gas_function(
    profile: DriverProfile,
    *,
    left_massf: Optional[Dict[str, float]] = None,
    right_massf: Optional[Dict[str, float]] = None,
) -> Callable[[float], Dict]:
    """
    Emulates the cst.lua driver_gas(x,y) helper:
      - p(x), T(x), u(x) from CSV (clamped linear interpolants)
      - validates p,T > 0
      - composition split at contact_x
      - returns a dict you can use when sampling per-cell, writing state files, etc.
    """
    ic = make_driver_ic_functions(profile)
    p_of_x, T_of_x, u_of_x = ic['p'], ic['T'], ic['u']
    contact_x = ic['contact_x']()

    if left_massf  is None: left_massf  = {'driver': 1.0}
    if right_massf is None: right_massf = {'driver': 1.0}

    def driver_gas(x: float) -> Dict:
        p = float(p_of_x(x)); T = float(T_of_x(x)); u = float(u_of_x(x))
        if p <= 0.0 or T <= 0.0:
            raise ValueError(f"Bad p/T at x={x:.6g}: p={p:.6g}, T={T:.6g}")
        region = 'left' if x < contact_x else 'right'
        massf = left_massf if region == 'left' else right_massf
        return {'x': x, 'p': p, 'T': T, 'velx': u, 'massf': dict(massf), 'region': region, 'contact_x': contact_x}
    return driver_gas


# 2) Piecewise-uniform GasSlugs + GasInterfaces built from the CSV profile.
#    These let L1d start with a *spatially varying* driver by approximating it with many uniform slugs.
#    You still attach your own left/right end-conditions and assemble the path.
def make_piecewise_driver_components(
    profile: DriverProfile,
    *,
    xL: float,                # left end of driver region
    xR: float,                # right end (e.g., diaphragm location)
    gmodel_left: int,         # gmodel_id for the upstream-of-contact composition (e.g., He ideal)
    gmodel_right: int,        # gmodel_id for the downstream-of-contact composition (e.g., eq mixture)
    nseg_left: int = 8,       # number of pieces on the left of contact_x
    nseg_right: int = 8,      # number of pieces on the right of contact_x
    cells_total: int = 200,   # total cells across driver region (distributed ∝ segment length)
    vel_default: float = 0.0, # fallback if 'u' column not present; normally not used
    label_prefix: str = "driver",
    cluster_strength: float = 0.0,
    viscous_effects: int = 0,
    adiabatic: bool = False,
) -> List[object]:
    """
    Returns an *ordered* list like: [slug0, GasInterface(x1), slug1, GasInterface(x2), ..., slugN]
    covering [xL, xR] with an interface at every internal breakpoint, *including at contact_x*.
    You can splice this list into assemble_gas_path(...) between your end-conditions.

    Notes:
    - GasSlug(p, T, vel, gmodel_id, massf, ncells, ...) follows the manual’s API.
    - GasInterface(x0=breakpoint) splits slugs at specified x; assemble_gas_path(...) ties ends. 
    """
    ic = make_driver_ic_functions(profile)
    p_of_x, T_of_x, u_of_x = ic['p'], ic['T'], ic['u']
    cx = float(ic['contact_x']())

    if not (xL < xR):
        raise ValueError("xL must be < xR")
    if not (xL <= cx <= xR):
        raise ValueError(f"contact_x={cx} must lie within [{xL}, {xR}]")

    # Build breakpoints: equal spacing on each side, but ensure we include 'cx' exactly.
    def linspace_inclusive(a, b, n):
        if n <= 0: return [a, b]
        return list(np.linspace(a, b, n+1))

    left_edges  = linspace_inclusive(xL, cx, nseg_left)
    right_edges = linspace_inclusive(cx, xR, nseg_right)

    # Merge edges, dropping duplicate cx at join.
    edges = left_edges[:-1] + right_edges

    # Utility: segment centres, lengths
    segs = [(edges[i], edges[i+1]) for i in range(len(edges)-1)]
    seg_centres = [0.5*(a+b) for (a,b) in segs]
    seg_lengths = np.array([b-a for (a,b) in segs], dtype=float)
    Ltot = float(np.sum(seg_lengths))
    if Ltot <= 0.0:
        raise ValueError("Degenerate segment lengths; check xL, xR, contact_x, and nseg_* values.")

    # Allocate ncells per segment proportional to length, at least 1 each, sum to cells_total.
    base = np.maximum(1, np.floor(cells_total * (seg_lengths / Ltot)).astype(int))
    # Fix rounding drift to match cells_total.
    while base.sum() < cells_total:
        base[np.argmax(seg_lengths / (base+1))] += 1
    while base.sum() > cells_total:
        i = np.argmax(base) if np.any(base > 1) else 0
        if base[i] > 1: base[i] -= 1
        else: break

    components: List[object] = []
    # Build slugs + interfaces at internal edges (including at cx).
    for i, (a, b) in enumerate(segs):
        xc = seg_centres[i]
        p = float(p_of_x(xc)); T = float(T_of_x(xc))
        u = float(u_of_x(xc)) if u_of_x else float(vel_default)
        if p <= 0.0 or T <= 0.0:
            raise ValueError(f"Bad p/T in segment {i} centre x={xc:.6g}: p={p:.6g}, T={T:.6g}")

        is_left = (xc < cx)
        gm_id   = gmodel_left if is_left else gmodel_right

        slug = GasSlug(
            gmodel_id=gm_id, p=p, T=T, vel=u, 
            ncells=int(base[i]),
            cluster_strength=float(cluster_strength),
            viscous_effects=int(viscous_effects),
            adiabatic=bool(adiabatic),
            label=f"{label_prefix}-{'L' if is_left else 'R'}-{i}"
        )
        components.append(slug)

        # Add an interface at the *right* edge of this segment unless it is the last segment.
        # This places an interface exactly at contact_x and at every internal breakpoint.
        if i < len(segs) - 1:
            x_if = segs[i][1]
            components.append(GasInterface(x0=float(x_if)))

    return components


######### Start of File ####################

config.title = 'HYPULSE_Det_Driver_Test'
det_driver_gm = add_gas_model('lut-65-ar.lua')
driven_gm = add_gas_model('cea-lut-air-version-test.lua')
static_driver_gm = add_gas_model('ideal-helium-gas-model.lua')

# ==== Fill Conditions ====
p1 = 20e3
T1 = 298

# ==== Geometry ====
cdrL = 2.44; ddrL = 10.177; stL = 12.068  # driver length, shock tube length

add_break_point(0.0, 0.01) # start of tube
add_break_point(cdrL+ddrL+stL, 0.01) # end of tube

# --- 0) Load the CSV profile as before
prof = load_driver_profile("postproc/driver_profile.csv")

# --- 2) Create piecewise driver components (slugs + internal interfaces)
xL_driver = 0.0
xR_driver = cdrL + ddrL       # put your actual diaphragm x here if different
driver_components = make_piecewise_driver_components(
    prof,
    xL=xL_driver, xR=xR_driver,
    gmodel_left=static_driver_gm, gmodel_right=det_driver_gm,
    nseg_left=250, nseg_right=250,     
    cells_total=500,                 # total driver cells
    label_prefix="driver",
)

# --- 3) Assemble your gas path.
# You’ll add your ends and downstream slugs as usual. For example:
left_wall   = VelocityEnd(x0=0, vel=0.0)
det_driven_interface = GasInterface(x0=cdrL + ddrL) 
driven_gas = GasSlug(p=p1, vel=0.0, T=T1, gmodel_id=driven_gm, ncells=500)
right_wall = VelocityEnd(x0=cdrL+ddrL+stL, vel=0.0) # Details from Tables 2 and 3 in Lu and Marren HYPULSE chapter

# Combine components left-to-right. Insert the driver_components where appropriate.
assemble_gas_path(left_wall, *driver_components, det_driven_interface, driven_gas, right_wall)

# Set some time-stepping parameters
config.dt_init = 1.0e-7
config.max_time = 5e-3
config.max_step = 100000

add_dt_plot(0, 1e-4, 5e-5)

# Specify history locations
S23 = 10.5
S24 = S23 + 2.121
S25 = S24 + 2.216
S27 = S25 + 2.286
S28 = S27 + 1.299

add_history_loc(S23) # S23
add_history_loc(S24) # S24
add_history_loc(S25) # S25
add_history_loc(S27) # S27
add_history_loc(S28) # S28



# ==== Driver profile helpers (translated from cst.lua) ====
# These functions load a driver (x,p,T,u[,contact]) profile from a CSV and provide
# clamped linear interpolants p(x), T(x), u(x). They also expose contact_x read
# from the *second numeric row's fifth column* (to mirror the cst.lua behaviour).
#
# Expected CSV columns (commas/semicolons/whitespace all ok):
#   x [m], p [Pa], T [K], u [m/s], contact_x [m]
#

