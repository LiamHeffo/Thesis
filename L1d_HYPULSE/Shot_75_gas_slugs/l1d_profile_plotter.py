
#!/usr/bin/env python3
"""
l1d_profile_plotter.py  (patched)
----------------------
Reconstruct and plot Pressure, Temperature, and Velocity profiles versus x for L1d4 outputs.

Key fix in this version:
- Robust column mapping for rows that include an ellipsis ("...") in the printed columns.
  We now map fields as:
      xmid = nums[0]
      vel  = nums[2]
      T    = nums[-6]
      p    = nums[-5]
  If that tail-relative mapping yields non-positive T or p on a row, we fall back to the
  classic mapping
      p = nums[5], T = nums[6]
  This mirrors the data layout observed in your multi-cell file.

It understands BOTH common output styles:
  1) Many files, each containing ONE cell across all time indices:
       slug-0000-cells.data ... slug-0499-cells.data
  2) Files that contain MANY cells per time block:
       slug-0500-cells.data, slug-0501-cells.data, ... (blocks per "# tindx")

The script scans a directory for "slug-*-cells.data", parses all of them,
merges cells at each tindx, sorts by xmid, and generates a single figure per tindx
with three vertically stacked subplots: Pressure, Temperature, Velocity vs x.

Usage examples
--------------
# Auto-detect time indices and plot 5 evenly spaced between min and max found:
python l1d_profile_plotter.py --data-dir path/to/job

# Force exactly these tindx values:
python l1d_profile_plotter.py --data-dir path/to/job --tindx 0 12 25 38 50

# Choose number of evenly spaced samples between 0 and 50 inclusive (clamped to data):
python l1d_profile_plotter.py --data-dir . --even 5 --tmin 0 --tmax 50

# Also write CSVs alongside PNGs:
python l1d_profile_plotter.py --data-dir . --csv

Notes
-----
- Columns are parsed numerically so any "..." elisions are ignored safely.
- Units are as in the files (typically SI: m, Pa, K, m/s).
"""
import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


def extract_numbers(line: str) -> List[float]:
    """Extract all floating-point numbers from a line (supports scientific notation)."""
    return [float(x) for x in re.findall(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?', line)]


def parse_cells_files(data_dir: Path) -> Dict[int, Dict[str, List[float]]]:
    """
    Parse all files named 'slug-*-cells.data' in data_dir and aggregate by tindx.

    Returns
    -------
    profiles : dict
        { tindx : {"x": [...], "p": [...], "T": [...], "vel": [...] } }
    """
    files = sorted(data_dir.glob("slug-*-cells.data"))
    if not files:
        raise FileNotFoundError(f"No files matched 'slug-*-cells.data' under {data_dir}")

    profiles: Dict[int, Dict[str, List[float]]] = {}
    for path in files:
        with path.open("r") as f:
            current_t = None
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                if line.startswith("# tindx"):
                    # Start of a new time block
                    m = re.search(r'tindx\s+(\d+)', line)
                    current_t = int(m.group(1)) if m else None
                    if current_t is None:
                        continue
                    if current_t not in profiles:
                        profiles[current_t] = {"x": [], "p": [], "T": [], "vel": []}
                    continue
                if line.startswith("# end"):
                    current_t = None
                    continue
                if line.startswith("#"):
                    continue

                nums = extract_numbers(line)
                # Need enough columns to map fields
                if len(nums) < 8 or current_t is None:
                    continue

                # Robust mapping:
                xmid = nums[0]
                vel  = nums[2]  # true flow speed column in L1d dumps
                # Tail-relative mapping for T and p (handles '...' elisions)
                T    = nums[-6]
                p    = nums[-5]
                # Fallback to classic mapping if tail mapping looks invalid
                if not (p > 0.0 and T > 0.0):
                    if len(nums) > 6:
                        p = nums[5]
                        T = nums[6]

                profiles[current_t]["x"].append(xmid)
                profiles[current_t]["p"].append(p)
                profiles[current_t]["T"].append(T)
                profiles[current_t]["vel"].append(vel)

    # Convert to numpy arrays and sort by x for each time
    for t, d in profiles.items():
        if not d["x"]:
            continue
        x = np.asarray(d["x"], dtype=float)
        p = np.asarray(d["p"], dtype=float)
        T = np.asarray(d["T"], dtype=float)
        v = np.asarray(d["vel"], dtype=float)

        # Drop NaNs
        mask = np.isfinite(x) & np.isfinite(p) & np.isfinite(T) & np.isfinite(v)
        x, p, T, v = x[mask], p[mask], T[mask], v[mask]

        idx = np.argsort(x)
        profiles[t]["x"] = x[idx].tolist()
        profiles[t]["p"] = p[idx].tolist()
        profiles[t]["T"] = T[idx].tolist()
        profiles[t]["vel"] = v[idx].tolist()

    return profiles


def pick_tindx(profiles: Dict[int, Dict[str, List[float]]],
               tindx: List[int] = None,
               even: int = None,
               tmin: int = None,
               tmax: int = None) -> List[int]:
    """Choose which time indices to plot."""
    available = sorted(profiles.keys())
    if not available:
        raise RuntimeError("No tindx blocks found in parsed data.")

    if tindx:
        chosen = [t for t in tindx if t in profiles]
        if not chosen:
            raise ValueError(f"None of the requested tindx {tindx} were found. "
                             f"Available range: {available[0]}..{available[-1]}")
        return sorted(set(chosen))

    if even:
        lo = available[0] if tmin is None else max(available[0], tmin)
        hi = available[-1] if tmax is None else min(available[-1], tmax)
        if lo > hi:
            lo, hi = hi, lo
        positions = np.linspace(lo, hi, even)
        chosen = sorted(set(int(round(p)) for p in positions if int(round(p)) in profiles))
        if not chosen:
            raise RuntimeError("Even spacing selection produced no valid tindx. "
                               f"Try adjusting --tmin/--tmax.")
        return chosen

    # Default: 5 evenly spaced across full available range
    positions = np.linspace(available[0], available[-1], 5)
    return sorted(set(int(round(p)) for p in positions))


def save_csv(out_dir: Path, t: int, x: np.ndarray, p: np.ndarray, T: np.ndarray, v: np.ndarray) -> Path:
    """Write a CSV for one tindx."""
    out_path = out_dir / f"profile_t{t:03d}.csv"
    with out_path.open("w") as fh:
        fh.write("xmid,p,T,vel\n")
        for xi, pi, Ti, vi in zip(x, p, T, v):
            fh.write(f"{xi:.10g},{pi:.10g},{Ti:.10g},{vi:.10g}\n")
    return out_path


def plot_profiles(out_dir: Path, t: int, x: np.ndarray, p: np.ndarray, T: np.ndarray, v: np.ndarray) -> Path:
    """Create a single figure with 3 stacked subplots for this tindx."""
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(10, 9))
    ax1, ax2, ax3 = axes

    ax1.plot(x, p)
    ax1.set_ylabel("Pressure (Pa)")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.set_title(f"Profiles vs x (tindx {t})")

    ax2.plot(x, T)
    ax2.set_ylabel("Temperature (K)")
    ax2.grid(True, which="both", alpha=0.3)

    ax3.plot(x, v)
    ax3.set_xlabel("xmid (m)")
    ax3.set_ylabel("Velocity (m/s)")
    ax3.grid(True, which="both", alpha=0.3)

    fig.tight_layout()
    out_path = out_dir / f"profile_t{t:03d}.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Reconstruct and plot L1d4 profiles vs x at selected tindx.")
    ap.add_argument("--data-dir", type=str, default=".", help="Directory containing slug-*-cells.data files.")
    ap.add_argument("--out-dir", type=str, default=".", help="Where to write PNG/CSV outputs (default: data-dir).")
    ap.add_argument("--tindx", type=int, nargs="+", help="Explicit tindx values to plot.")
    ap.add_argument("--even", type=int, help="Number of evenly spaced tindx between --tmin and --tmax (inclusive).")
    ap.add_argument("--tmin", type=int, help="Minimum tindx for --even selection (default: min available).")
    ap.add_argument("--tmax", type=int, help="Maximum tindx for --even selection (default: max available).")
    ap.add_argument("--csv", action="store_true", help="Also write a CSV for each tindx.")
    args = ap.parse_args()

    data_dir = Path(args.data_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[info] Scanning: {data_dir}")
    profiles = parse_cells_files(data_dir)
    print(f"[info] Found tindx range: {min(profiles.keys())}..{max(profiles.keys())} "
          f"({len(profiles)} time indices)")

    chosen = pick_tindx(profiles, tindx=args.tindx, even=args.even, tmin=args.tmin, tmax=args.tmax)
    print(f"[info] Selected tindx: {chosen}")

    for t in chosen:
        d = profiles[t]
        x = np.asarray(d["x"], dtype=float)
        p = np.asarray(d["p"], dtype=float)
        T = np.asarray(d["T"], dtype=float)
        v = np.asarray(d["vel"], dtype=float)

        if len(x) == 0:
            print(f"[warn] tindx {t} has zero cells after parsing; skipping.")
            continue

        png = plot_profiles(out_dir, t, x, p, T, v)
        print(f"[ok] Wrote figure: {png}")
        if args.csv:
            csv = save_csv(out_dir, t, x, p, T, v)
            print(f"[ok] Wrote CSV:    {csv}")


if __name__ == "__main__":
    main()