
#!/usr/bin/env python3
"""
l1d_profile_plotter.py  — header-aware, classic-first mapping
-------------------------------------------------------------
Fix: In per-cell files (e.g., slug-0000-cells.data), tail-relative indexing could
pick the internal energy 'u' instead of 'p'. This version:

1) Parses the column header (e.g., "# xmid volume vel L_bar rho p T u ...") if present
   and maps fields by **name** (p, T, vel, xmid).
2) Falls back to the classic fixed positions (p=nums[5], T=nums[6], vel=nums[2]).
3) Only if p/T are non-positive does it try the tail-relative mapping (T=nums[-6], p=nums[-5]).

It handles both output styles:
  • One-cell-per-file across time (slug-0000-cells.data ... slug-0499-cells.data)
  • Many-cells-per-time in a single file (slug-0500-cells.data, ... with # tindx blocks)
"""
import argparse
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


def extract_numbers(line: str) -> List[float]:
    return [float(x) for x in re.findall(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?', line)]


def parse_cells_files(data_dir: Path) -> Dict[int, Dict[str, List[float]]]:
    files = sorted(data_dir.glob("slug-*-cells.data"))
    if not files:
        raise FileNotFoundError(f"No files matched 'slug-*-cells.data' under {data_dir}")

    profiles: Dict[int, Dict[str, List[float]]] = {}
    for path in files:
        header_idx = None  # e.g., {'xmid':0,'vel':2,'p':5,'T':6,...}
        with path.open("r") as f:
            current_t = None
            for raw in f:
                line = raw.strip()
                if not line:
                    continue

                # Capture a header line with known field names
                if line.startswith("#") and ("xmid" in line and "p" in line and "T" in line):
                    cols = [c.strip().strip(",") for c in line[1:].split() if c != "#"]
                    header_idx = {name: i for i, name in enumerate(cols)}
                    continue

                if line.startswith("# tindx"):
                    m = re.search(r'tindx\s+(\d+)', line)
                    current_t = int(m.group(1)) if m else None
                    if current_t is not None and current_t not in profiles:
                        profiles[current_t] = {"x": [], "p": [], "T": [], "vel": []}
                    continue

                if line.startswith("# end"):
                    current_t = None
                    continue

                if line.startswith("#"):
                    continue

                nums = extract_numbers(line)
                if current_t is None or len(nums) < 7:
                    continue

                # --- Mapping ---
                # Start with classic (works for per-cell files as per header order).
                xmid = nums[0]
                vel  = nums[2] if len(nums) > 2 else np.nan
                p    = nums[5] if len(nums) > 5 else np.nan
                T    = nums[6] if len(nums) > 6 else np.nan

                # If a header exists, prefer mapping by named columns
                if header_idx:
                    def at(name: str) -> float:
                        idx = header_idx.get(name, None)
                        return nums[idx] if (idx is not None and idx < len(nums)) else np.nan
                    x_h = at("xmid")
                    v_h = at("vel")
                    p_h = at("p")
                    T_h = at("T")
                    if not np.isnan(x_h): xmid = x_h
                    if not np.isnan(v_h): vel  = v_h
                    if not np.isnan(p_h): p    = p_h
                    if not np.isnan(T_h): T    = T_h

                # If p/T are still invalid, try tail-relative mapping (works with some multi-cell dumps)
                if not (p > 0.0 and T > 0.0) and len(nums) >= 6:
                    T_alt = nums[-6]
                    p_alt = nums[-5]
                    if p_alt > 0.0 and T_alt > 0.0:
                        p, T = p_alt, T_alt

                profiles[current_t]["x"].append(xmid)
                profiles[current_t]["p"].append(p)
                profiles[current_t]["T"].append(T)
                profiles[current_t]["vel"].append(vel)

    # sort entries by x for each time
    for t, d in profiles.items():
        x = np.asarray(d["x"], dtype=float)
        idx = np.argsort(x)
        for k in ("x", "p", "T", "vel"):
            d[k] = np.asarray(d[k], dtype=float)[idx].tolist()
    return profiles


def pick_tindx(profiles: Dict[int, Dict[str, List[float]]],
               tindx: List[int] = None,
               even: int = None,
               tmin: int = None,
               tmax: int = None) -> List[int]:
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

    positions = np.linspace(available[0], available[-1], 5)
    return sorted(set(int(round(p)) for p in positions))


def save_csv(out_dir: Path, t: int, x: np.ndarray, p: np.ndarray, T: np.ndarray, v: np.ndarray) -> Path:
    out_path = out_dir / f"profile_t{t:03d}.csv"
    with out_path.open("w") as fh:
        fh.write("xmid,p,T,vel\n")
        for xi, pi, Ti, vi in zip(x, p, T, v):
            fh.write(f"{xi:.10g},{pi:.10g},{Ti:.10g},{vi:.10g}\n")
    return out_path


def plot_profiles(out_dir: Path, t: int, x: np.ndarray, p: np.ndarray, T: np.ndarray, v: np.ndarray) -> Path:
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