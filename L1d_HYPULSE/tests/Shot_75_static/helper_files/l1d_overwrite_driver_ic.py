
#!/usr/bin/env python3
"""
l1d_overwrite_driver_ic.py  — config-at-top (fixed-format rows + velocity clamp)
-------------------------------------------------------------------------------
Overwrite tindx=0 p,T,vel for the two driver slugs using a CSV profile, and
reprint the entire numeric row in a consistent format ("%.6e" by default).

New: if |velocity| < CONFIG["vel_zero_tol"] (default 1e-6), set velocity to 0.0.
"""
# ===============================
#            CONFIG
# ===============================
CONFIG = {
    "job_dir": "./HYPULSE_SID_with_profile",      # path to job dir with slug-*-cells.data
    "csv_path": "./postproc/driver_profile.csv",  # driver profile CSV
    "helium_slug": "slug-0000-cells.data",        # upstream/cold driver
    "products_slug": "slug-0001-cells.data",      # detonation products
    "contact_x_override": None,                   # or a float (m)
    "tindx_to_edit": 0,                           # initial state
    "dry_run": False,
    "verbose": False,

    # --- Fixed formatting for numeric rows ---
    "row_format": "%.6e",     # format for each number
    "separator": " ",         # separator between numbers
    # If True, also normalize spacing in *non*-edited lines within tindx block (rarely needed).
    "normalize_all_columns": False,

    # --- Velocity clamping ---
    # If abs(vel) < vel_zero_tol, set vel to 0.0 before writing.
    "vel_zero_tol": 1e-6,
}

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional

import numpy as np

# ---------- CSV profile helpers ----------
_NUM_RE = re.compile(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?')

def _parse_numbers(line: str):
    m = _NUM_RE.findall(line)
    if len(m) >= 4:
        nums = [float(v) for v in m[:5]]  # x, p, T, u, (optional) contact_x
        while len(nums) < 5:
            nums.append(np.nan)
        return nums
    return None

class DriverProfile:
    def __init__(self, x: np.ndarray, p: np.ndarray, T: np.ndarray, u: np.ndarray, contact_x: float):
        self.x = x; self.p = p; self.T = T; self.u = u; self.contact_x = float(contact_x)
    def p_of_x(self) -> Callable[[float], float]: return _interp1d_clamped(self.x, self.p)
    def T_of_x(self) -> Callable[[float], float]: return _interp1d_clamped(self.x, self.T)
    def u_of_x(self) -> Callable[[float], float]: return _interp1d_clamped(self.x, self.u)

def load_driver_profile(csv_path: Path, override_contact_x: Optional[float] = None) -> DriverProfile:
    xs, ps, Ts, us = [], [], [], []
    contact_x = None
    numeric_row_count = 0
    with csv_path.open('r') as fh:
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
    if override_contact_x is not None:
        contact_x = float(override_contact_x)
    if contact_x is None:
        raise ValueError(f"Could not read contact surface (2nd numeric row, 5th column) from '{csv_path}'. "
                         f"Set CONFIG['contact_x_override'] to a value in meters to override.")
    idx = np.argsort(xs)
    xs = np.array(xs, dtype=float)[idx]
    ps = np.array(ps, dtype=float)[idx]
    Ts = np.array(Ts, dtype=float)[idx]
    us = np.array(us, dtype=float)[idx]
    print(f"[profile] Loaded {len(xs)} rows from {csv_path}. x=[{xs[0]:.6g},{xs[-1]:.6g}] m; contact_x={contact_x:.6g} m")
    return DriverProfile(xs, ps, Ts, us, float(contact_x))

def _interp1d_clamped(xs: np.ndarray, ys: np.ndarray) -> Callable[[float], float]:
    xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
    if xs.ndim != 1 or ys.ndim != 1 or xs.size != ys.size or xs.size < 2:
        raise ValueError("interp1d_clamped: xs and ys must be 1D, same length, with at least 2 points.")
    def f(x: float) -> float:
        x = float(x)
        if x <= xs[0]: return float(ys[0])
        if x >= xs[-1]: return float(ys[-1])
        i = int(np.searchsorted(xs, x, side='right'))
        x0, x1 = xs[i-1], xs[i]
        y0, y1 = ys[i-1], ys[i]
        t = (x - x0) / (x1 - x0)
        return float(y0 + t*(y1 - y0))
    return f

# ---------- Helpers for rewriting lines ----------
def _extract_numbers(line: str) -> List[float]:
    return [float(x) for x in _NUM_RE.findall(line)]

def _format_row(nums: List[float], row_fmt: str, sep: str) -> str:
    return sep.join(row_fmt % v for v in nums) + "\n"

def _compute_indices_for_line(nums_len: int):
    """
    Return (vel_idx, p_idx, T_idx) for a numeric line with nums_len tokens.
    Classic mapping: vel=2, p=5, T=6. If too short, fall back to tail: p=N-5, T=N-4.
    """
    vel_idx = 2 if nums_len > 2 else None
    if nums_len >= 7:
        p_idx = 5 if nums_len > 5 else None
        T_idx = 6 if nums_len > 6 else None
    else:
        p_idx = nums_len - 5 if nums_len >= 5 else None
        T_idx = nums_len - 4 if nums_len >= 6 else None
    return vel_idx, p_idx, T_idx

# ---------- Slug file patching ----------
def _patch_slug_file(path: Path, prof: DriverProfile, which_side: str, *, tindx_to_edit: int,
                     dry_run: bool=False, verbose: bool=False, row_fmt: str="%.6e", sep: str=" ",
                     normalize_all_columns: bool=False, vel_zero_tol: float=1e-6):
    p_of_x, T_of_x, u_of_x = prof.p_of_x(), prof.T_of_x(), prof.u_of_x()

    original_text = path.read_text()
    lines = original_text.splitlines(True)  # keep line endings
    out_lines = []
    in_block = False
    current_t = None
    n_changed = 0

    for raw in lines:
        stripped = raw.strip()
        if stripped.startswith("# tindx"):
            m = re.search(r'tindx\s+(\d+)', stripped)
            current_t = int(m.group(1)) if m else None
            in_block = (current_t == tindx_to_edit)
            out_lines.append(raw); continue
        if stripped.startswith("# end"):
            in_block = False; current_t = None
            out_lines.append(raw); continue
        if stripped.startswith("#") or not stripped:
            out_lines.append(raw); continue

        nums = _extract_numbers(raw)
        if not nums:
            out_lines.append(raw); continue

        if in_block and current_t == tindx_to_edit:
            xmid = nums[0]
            new_p = float(p_of_x(xmid))
            new_T = float(T_of_x(xmid))
            new_u = float(u_of_x(xmid))
            if abs(new_u) < vel_zero_tol:
                new_u = 0.0

            vel_idx, p_idx, T_idx = _compute_indices_for_line(len(nums))
            if vel_idx is not None and vel_idx < len(nums): nums[vel_idx] = new_u
            if p_idx  is not None and p_idx  < len(nums): nums[p_idx]  = new_p
            if T_idx  is not None and T_idx  < len(nums): nums[T_idx]  = new_T

            newline = _format_row(nums, row_fmt, sep)
            if verbose:
                print(f"[{which_side}] x={xmid:.6g} -> p={new_p:.6g}, T={new_T:.6g}, vel={new_u:.6g}")
            out_lines.append(newline)
            n_changed += 1
            continue

        # Outside target tindx: optionally normalize formatting anyway
        if normalize_all_columns:
            out_lines.append(_format_row(nums, row_fmt, sep))
        else:
            out_lines.append(raw)

    if n_changed == 0:
        print(f"[warn] No numeric rows changed in {path.name} (tindx {tindx_to_edit} not found?)")
        return

    if dry_run:
        print(f"[dry-run] Would change {n_changed} rows in {path.name}")
        return

    backup = path.with_suffix(path.suffix + ".backup")
    if not backup.exists():
        backup.write_text(original_text)
    path.write_text("".join(out_lines))
    print(f"[ok] Patched {path.name}: {n_changed} rows updated (backup: {backup.name})")

def main():
    cfg = CONFIG
    job = Path(cfg["job_dir"]).resolve()
    csv_path = Path(cfg["csv_path"]).resolve()
    helium_path = (job / cfg["helium_slug"]).resolve()
    products_path = (job / cfg["products_slug"]).resolve()

    if not job.is_dir():
        raise FileNotFoundError(f"Job directory not found: {job}")
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if not helium_path.exists():
        raise FileNotFoundError(f"Helium slug file not found: {helium_path}")
    if not products_path.exists():
        raise FileNotFoundError(f"Products slug file not found: {products_path}")

    prof = load_driver_profile(csv_path, cfg.get("contact_x_override", None))

    _patch_slug_file(helium_path, prof, "left",
                     tindx_to_edit=int(cfg["tindx_to_edit"]),
                     dry_run=bool(cfg["dry_run"]),
                     verbose=bool(cfg["verbose"]),
                     row_fmt=str(cfg["row_format"]),
                     sep=str(cfg["separator"]),
                     normalize_all_columns=bool(cfg["normalize_all_columns"]),
                     vel_zero_tol=float(cfg["vel_zero_tol"]))

    _patch_slug_file(products_path, prof, "right",
                     tindx_to_edit=int(cfg["tindx_to_edit"]),
                     dry_run=bool(cfg["dry_run"]),
                     verbose=bool(cfg["verbose"]),
                     row_fmt=str(cfg["row_format"]),
                     sep=str(cfg["separator"]),
                     normalize_all_columns=bool(cfg["normalize_all_columns"]),
                     vel_zero_tol=float(cfg["vel_zero_tol"]))

if __name__ == "__main__":
    main()