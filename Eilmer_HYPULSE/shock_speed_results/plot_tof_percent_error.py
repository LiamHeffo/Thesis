#!/usr/bin/env python3
"""
Plot percent error between experimental and theoretical TOF shock speeds
across all "shot*" folders in the current (or provided) directory.

What it does
------------
- Recursively finds subfolders whose names start with "shot".
- In each shot folder, reads:
    - "tof_speeds.csv"              (theoretical)  -> uses columns B, E, J
      * Column B: x_left_m
      * Column E: x_right_m
      * Column J: U_s_theory_mps
      * x_mid_theory_m = 0.5 * (B + E)
    - "tof_speeds_experimental.csv" (experimental) -> uses columns C, D
      * Column C: x_mid_m
      * Column D: U_s_exp_mps

- Merges experimental x_mid with theoretical x_mid (nearest within tolerance).
- Computes percent error per point:
      percent_error = 100 * (U_s_exp_mps - U_s_theory_mps) / U_s_theory_mps

- Computes a normalized x-location for plotting (per-shot):
      x_norm = (x_mid_m - (L_det + L_static)) / L_det

  NOTE: Each shot can have different L_det and L_static.
        Set them in the SHOT_LENGTHS dict below.

- Plots all shots' percent errors on one figure (normalized x on X-axis).

How to use
----------
1) Edit the SHOT_LENGTHS dictionary below and enter the detonation-driver
   length (L_det) and static-driver length (L_static) for each shot folder.
   Example:
       SHOT_LENGTHS = {
           "shot70": {"L_det": 3.50, "L_static": 1.25},
           "shot75": {"L_det": 3.50, "L_static": 1.25},
           ...
       }

   If a shot folder is missing an entry here, the script will raise a
   clear error telling you to add it.

2) (Optional) You can also place a JSON file named "shot_config.json" inside a
   given shot folder to override lengths for that shot only. It should look like:
       {
         "L_det": 3.5,
         "L_static": 1.25
       }

   The override file takes precedence over SHOT_LENGTHS.

3) Run:
       python plot_tof_percent_error.py --root . --tol 1e-6 --save tof_percent_error.png

   Arguments:
     --root     Root directory to scan for shot folders (default: ".")
     --tol      Merge tolerance in *meters* for matching x_mid (default: 1e-6)
     --save     Output PNG path (default: "tof_percent_error_all_shots.png")
     --csv-out  Optional path to write a CSV of the merged/processed data

4) The plot will display and a PNG will be saved.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# USER INPUTS (EDIT THESE)
# Enter per-shot lengths here (meters). Keys must match the folder names.
# If a shot is not listed here, either add it or place a "shot_config.json"
# file in that shot folder with {"L_det": ..., "L_static": ...}.
# ---------------------------------------------------------------------------
SHOT_LENGTHS: Dict[str, Dict[str, float]] = {
    "shot68": {"L_det": 9.804, "L_static": 2.44, "L_shock": 9.05},
    "shot69": {"L_det": 9.804, "L_static": 2.44, "L_shock": 9.05},
    "shot70": {"L_det": 9.804, "L_static": 2.44, "L_shock": 9.05},
    "shot75": {"L_det": 10.177, "L_static": 2.44, "L_shock": 12.068},
    "shot82": {"L_det": 9.804, "L_static": 2.44 , "L_shock": 12.068},
    "shot90": {"L_det": 9.804, "L_static": 2.44, "L_shock": 12.068},
    "shot93": {"L_det": 7.68, "L_static": 2.44, "L_shock": 16.63},
    # "shotM8": {"L_det": 9.804, "L_static": 2.44},
    # "shotM9": {"L_det": 9.804, "L_static": 2.44},
    # "shotM10": {"L_det": 9.804, "L_static": 2.44},
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _read_csv_robust(path: Path, expect_min_cols: int, header_priority: bool = True) -> pd.DataFrame:
    """
    Try to read CSV that may or may not have a header.
    - First, try header=0; if not enough columns, fallback to header=None.
    """
    if header_priority:
        try:
            df = pd.read_csv(path)
            if df.shape[1] >= expect_min_cols:
                return df
        except Exception:
            pass
        # Fallback
        df = pd.read_csv(path, header=None)
        return df
    else:
        try:
            df = pd.read_csv(path, header=None)
            if df.shape[1] >= expect_min_cols:
                return df
        except Exception:
            pass
        df = pd.read_csv(path)  # fallback
        return df


def load_theory(tof_csv_path: Path) -> pd.DataFrame:
    """
    Load theoretical TOF data from 'tof_speeds.csv' using columns B, E, J:
      - col B (index 1): x_left_m
      - col E (index 4): x_right_m
      - col J (index 9): U_s_theory_mps
    Return a DataFrame with columns: x_mid_m, U_theory_mps
    """
    df = _read_csv_robust(tof_csv_path, expect_min_cols=10, header_priority=True)

    try:
        x_left = pd.to_numeric(df.iloc[:, 1], errors="coerce")
        x_right = pd.to_numeric(df.iloc[:, 4], errors="coerce")
        u_theory = pd.to_numeric(df.iloc[:, 9], errors="coerce")
    except Exception as e:
        raise RuntimeError(f"Failed to parse columns B/E/J from {tof_csv_path} -> {e}")

    x_mid = 0.5 * (x_left + x_right)
    out = pd.DataFrame({"x_mid_m": x_mid, "U_theory_mps": u_theory})
    out = out.dropna(subset=["x_mid_m", "U_theory_mps"]).reset_index(drop=True)
    return out


def load_experiment(exp_csv_path: Path) -> pd.DataFrame:
    """
    Load experimental TOF data from 'tof_speeds_experimental.csv' using columns C, D:
      - col C (index 2): x_mid_m
      - col D (index 3): U_exp_mps
    Return a DataFrame with columns: x_mid_m, U_exp_mps
    """
    df = _read_csv_robust(exp_csv_path, expect_min_cols=4, header_priority=True)

    try:
        x_mid = pd.to_numeric(df.iloc[:, 2], errors="coerce")
        u_exp = pd.to_numeric(df.iloc[:, 3], errors="coerce")
    except Exception as e:
        raise RuntimeError(f"Failed to parse columns C/D from {exp_csv_path} -> {e}")

    out = pd.DataFrame({"x_mid_m": x_mid, "U_exp_mps": u_exp})
    out = out.dropna(subset=["x_mid_m", "U_exp_mps"]).reset_index(drop=True)
    return out


def get_shot_lengths(shot_dir: Path) -> Tuple[float, float]:
    """
    Determine L_det and L_static for a shot folder.
    Priority:
      1) shot_dir/'shot_config.json' if present
      2) SHOT_LENGTHS[shot_dir.name]
    """
    override = shot_dir / "shot_config.json"
    if override.is_file():
        try:
            data = json.loads(override.read_text())
            L_det = float(data["L_det"])
            L_static = float(data["L_static"])
            L_shock_tube = float(data.get("L_shock", 0.0))  # optional
            return L_det, L_static, L_shock_tube
        except Exception as e:
            raise RuntimeError(f"Invalid shot_config.json in {shot_dir} -> {e}")

    key = shot_dir.name
    if key not in SHOT_LENGTHS:
        raise KeyError(
            f"Missing lengths for shot '{key}'. "
            f"Add an entry to SHOT_LENGTHS in this script or provide {override.name} in the folder."
        )
    L_det = float(SHOT_LENGTHS[key]["L_det"])
    L_static = float(SHOT_LENGTHS[key]["L_static"])
    L_shock_tube = float(SHOT_LENGTHS[key].get("L_shock", 0.0))  # optional
    return L_det, L_static, L_shock_tube


def merge_and_compute(
    df_exp: pd.DataFrame,
    df_theory: pd.DataFrame,
    tol: float,
) -> pd.DataFrame:
    """
    Merge experimental and theoretical data by nearest x_mid_m within tolerance.
    Returns columns: x_mid_m, U_exp_mps, U_theory_mps, percent_error
    """
    # Sort for merge_asof
    a = df_exp.sort_values("x_mid_m").reset_index(drop=True)
    b = df_theory.sort_values("x_mid_m").reset_index(drop=True)

    merged = pd.merge_asof(
        a, b, on="x_mid_m", direction="nearest", tolerance=tol
    )
    # Drop rows where theory wasn't matched (NaN)
    merged = merged.dropna(subset=["U_theory_mps"]).reset_index(drop=True)

    # Compute signed percent error (exp - theory) / theory * 100
    merged["percent_error"] = 100.0 * (merged["U_exp_mps"] - merged["U_theory_mps"]) / merged["U_theory_mps"]
    return merged


def find_shot_dirs(root: Path) -> list[Path]:
    """Return list of subdirectories under root whose names start with 'shot'."""
    out = []
    for p in sorted(root.iterdir()):
        if p.is_dir() and p.name.lower().startswith("shot"):
            out.append(p)
    return out


def main():
    ap = argparse.ArgumentParser(description="Plot percent error of TOF shock speeds across shots.")
    ap.add_argument("--root", type=str, default=".", help="Root directory containing shot* folders (default: .)")
    ap.add_argument("--tol", type=float, default=1e-6, help="Merge tolerance for x_mid (meters). Default: 1e-6")
    ap.add_argument("--save", type=str, default="tof_percent_error_all_shots.png", help="Output PNG file")
    ap.add_argument("--csv-out", type=str, default=None, help="Optional CSV to save merged/normalized data")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    shot_dirs = find_shot_dirs(root)
    if not shot_dirs:
        raise SystemExit(f"No 'shot*' folders found under {root}.")

    combined_rows = []
    plt.figure(figsize=(9, 5))

    for shot_dir in shot_dirs:
        theory_path = shot_dir / "tof_speeds.csv"
        exp_path = shot_dir / "tof_speeds_experimental.csv"
        if not theory_path.is_file() or not exp_path.is_file():
            print(f"[WARN] Skipping {shot_dir.name} (missing CSVs).")
            continue

        try:
            L_det, L_static, L_shock_tube = get_shot_lengths(shot_dir)
        except Exception as e:
            raise SystemExit(str(e))

        df_theory = load_theory(theory_path)
        df_exp = load_experiment(exp_path)
        merged = merge_and_compute(df_exp, df_theory, tol=args.tol)
        print(f"[INFO] {shot_dir.name}: Merged to {len(merged)} matched points.")

        # Normalized x: (x_mid - (L_det + L_static)) / L_shock_tube
        merged["x_norm"] = (merged["x_mid_m"] - (L_det + L_static)) / L_det
        merged["shot"] = shot_dir.name
        merged["L_det_m"] = L_det
        merged["L_static_m"] = L_static

        # Keep a copy for CSV
        combined_rows.append(merged.copy())

        # Sort for a cleaner plot line
        merged = merged.sort_values("x_norm")
        # Plot
        plt.plot(merged["x_norm"].values, merged["percent_error"].values, marker="o", linestyle="-", label=shot_dir.name)

        print(f"[INFO] {shot_dir.name}: plotted {len(merged)} points.")

    if not combined_rows:
        raise SystemExit("No data plotted. Check your folder structure and CSV availability.")

    # Labels, grid, legend
    plt.axhline(0.0, linewidth=1.0, color="black", linestyle="--")
    plt.xlabel(r"Normalised distance  $\xi = \frac{x - (L_{\mathrm{SD}} + L_{\mathrm{DD}})}{L_{\mathrm{DT}}}$")
    plt.ylabel(r"Percent error: $\;100\,(U_{\mathrm{exp}}-U_{\mathrm{theory}})/U_{\mathrm{theory}}$")
    # plt.title("TOF Shock Speed Percent Error Across Shots")
    plt.grid(True, which="both", linestyle=":")
    plt.legend(title="Shot")

    # Save & show
    out_png = Path(args.save).resolve()
    plt.tight_layout()
    plt.savefig(out_png, dpi=800)
    print(f"[INFO] Saved figure to {out_png}")
    plt.show()

    # Optional CSV
    if args.csv_out:
        df_all = pd.concat(combined_rows, ignore_index=True)
        out_csv = Path(args.csv_out).resolve()
        df_all.to_csv(out_csv, index=False)
        print(f"[INFO] Wrote merged data to {out_csv}")


if __name__ == "__main__":
    main()
