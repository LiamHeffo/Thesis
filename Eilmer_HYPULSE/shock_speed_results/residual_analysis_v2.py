#!/usr/bin/env python3
"""
TOF percent-error regressions and residuals, with selectable X-axis:
- Global OLS across all points (with residuals plot)
- Separate OLS for each shot + comparison figure
- Choose X as either:
    * absolute distance from diaphragm: x_abs_m = x_mid_m - (L_det + L_static)
    * normalized distance:              x_norm   = x_abs_m / L_det

Usage
-----
python residual_analysis.py \
  --x-axis absolute \
  --save-suffix _abs

# or for normalized (legacy view)
python residual_analysis.py \
  --x-axis normalized \
  --save-suffix _norm
"""

from __future__ import annotations
from pathlib import Path
import json
import argparse
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================
# CONFIG — EDIT HERE (defaults can be overridden by CLI)
# ==========================
ROOT_DIR = Path(".")       # folder containing 'shot*' directories
MERGE_TOL_M = 4e-1         # tolerance (m) for matching x_mid between CSVs

# Per-shot lengths (m). Overridden by shot_dir/shot_config.json if present.
SHOT_LENGTHS: Dict[str, Dict[str, float]] = {
    "shot68": {"L_det": 9.804,  "L_static": 2.44, "L_shock": 9.05},
    "shot69": {"L_det": 9.804,  "L_static": 2.44, "L_shock": 9.05},
    "shot70": {"L_det": 9.804,  "L_static": 2.44, "L_shock": 9.05},
    "shot75": {"L_det": 10.177, "L_static": 2.44, "L_shock": 12.068},
    "shot82": {"L_det": 9.804,  "L_static": 2.44, "L_shock": 12.068},
    "shot90": {"L_det": 9.804,  "L_static": 2.44, "L_shock": 12.068},
    "shot93": {"L_det": 7.68,   "L_static": 2.44, "L_shock": 16.63},
}

# Shots to exclude from ALL analysis & plots (case-insensitive).
# EXCLUDE_SHOTS: set[str] = {"shot93"}  # example; leave {} to include all
EXCLUDE_SHOTS: set[str] = {}  # example; leave {} to include all


# ==========================
# CSV loaders (robust)
# ==========================
def _read_csv_robust(path: Path, expect_min_cols: int, header_priority: bool = True) -> pd.DataFrame:
    """Try header=0 first; if too few columns, fall back to header=None."""
    if header_priority:
        try:
            df = pd.read_csv(path)
            if df.shape[1] >= expect_min_cols:
                return df
        except Exception:
            pass
        return pd.read_csv(path, header=None)
    else:
        try:
            df = pd.read_csv(path, header=None)
            if df.shape[1] >= expect_min_cols:
                return df
        except Exception:
            pass
        return pd.read_csv(path)  # fallback


def load_theory(tof_csv_path: Path) -> pd.DataFrame:
    """
    Read 'tof_speeds.csv' using columns B (1), E (4), J (9):
      x_mid_m = 0.5*(B + E), U_theory_mps = J
    """
    df = _read_csv_robust(tof_csv_path, expect_min_cols=10, header_priority=True)
    x_left  = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    x_right = pd.to_numeric(df.iloc[:, 4], errors="coerce")
    u_theory = pd.to_numeric(df.iloc[:, 9], errors="coerce")
    out = pd.DataFrame({"x_mid_m": 0.5 * (x_left + x_right), "U_theory_mps": u_theory})
    return out.dropna(subset=["x_mid_m", "U_theory_mps"]).reset_index(drop=True)


def load_experiment(exp_csv_path: Path) -> pd.DataFrame:
    """
    Read 'tof_speeds_experimental.csv' using columns C (2), D (3):
      x_mid_m = C, U_exp_mps = D
    """
    df = _read_csv_robust(exp_csv_path, expect_min_cols=4, header_priority=True)
    x_mid = pd.to_numeric(df.iloc[:, 2], errors="coerce")
    u_exp = pd.to_numeric(df.iloc[:, 3], errors="coerce")
    out = pd.DataFrame({"x_mid_m": x_mid, "U_exp_mps": u_exp})
    return out.dropna(subset=["x_mid_m", "U_exp_mps"]).reset_index(drop=True)


# ==========================
# Helpers
# ==========================
def get_shot_lengths(shot_dir: Path) -> Tuple[float, float, float]:
    """
    Priority:
      (1) shot_dir/'shot_config.json' with {"L_det":..., "L_static":..., "L_shock": ...?}
      (2) SHOT_LENGTHS dict above
    """
    override = shot_dir / "shot_config.json"
    if override.is_file():
        data = json.loads(override.read_text())
        return float(data["L_det"]), float(data["L_static"]), float(data.get("L_shock", 0.0))

    key = shot_dir.name
    if key not in SHOT_LENGTHS:
        raise KeyError(
            f"Missing lengths for '{key}'. Add to SHOT_LENGTHS or provide {override.name}."
        )
    d = SHOT_LENGTHS[key]
    return float(d["L_det"]), float(d["L_static"]), float(d.get("L_shock", 0.0))


def find_shot_dirs(root: Path) -> list[Path]:
    return [p for p in sorted(root.iterdir()) if p.is_dir() and p.name.lower().startswith("shot")]


def merge_nearest(df_exp: pd.DataFrame, df_theory: pd.DataFrame, tol: float) -> pd.DataFrame:
    a = df_exp.sort_values("x_mid_m").reset_index(drop=True)
    b = df_theory.sort_values("x_mid_m").reset_index(drop=True)
    merged = pd.merge_asof(a, b, on="x_mid_m", direction="nearest", tolerance=tol)
    merged = merged.dropna(subset=["U_theory_mps"]).reset_index(drop=True)
    merged["percent_error"] = 100.0 * (merged["U_exp_mps"] - merged["U_theory_mps"]) / merged["U_theory_mps"]
    return merged


def linear_fit_with_se(x: np.ndarray, y: np.ndarray):
    """
    Ordinary Least Squares for y = m*x + b.
    Returns: m, b, se_m, se_b, yhat, residuals, r2, rmse
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([x, np.ones_like(x)])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)  # [m, b]
    yhat = X @ beta
    resid = y - yhat
    n = len(y); p = 2
    sse = float(np.sum(resid**2))
    s2 = sse / max(n - p, 1)
    XtX_inv = np.linalg.inv(X.T @ X)
    cov_beta = s2 * XtX_inv
    se = np.sqrt(np.diag(cov_beta))
    m, b = beta[0], beta[1]
    se_m, se_b = se[0], se[1]
    ss_tot = float(np.sum((y - y.mean())**2))
    r2 = 1.0 - sse / ss_tot if ss_tot > 0 else np.nan
    rmse = np.sqrt(s2)
    return m, b, se_m, se_b, yhat, resid, r2, rmse


def panel_title(ax, tag: str, title: str, *, fontsize=12, pad=6):
    """Put a '(tag)' inline with a left-aligned title, at the standard title height."""
    ax.set_title(rf"({tag}) {title}", loc="center", fontsize=fontsize, pad=pad, fontweight=None)


# ==========================
# Main
# ==========================
def main() -> None:
    # ---- CLI ----
    ap = argparse.ArgumentParser(description="Residual analysis for TOF percent error with selectable X-axis.")
    ap.add_argument("--root", type=str, default=str(ROOT_DIR), help="Root dir containing shot* folders.")
    ap.add_argument("--tol", type=float, default=MERGE_TOL_M, help="Merge tolerance in meters.")
    ap.add_argument("--x-axis", type=str, choices=["absolute", "normalized"], default="absolute",
                    help="X-axis for regression: 'absolute' = x - (L_static + L_det) [m]; "
                         "'normalized' = (x-(L_static+L_det))/L_det.")
    ap.add_argument("--save-suffix", type=str, default="",
                    help="Suffix to append to output filenames (e.g., _abs, _norm).")
    ap.add_argument("--save-fig", action="store_true", default=True, help="Save figures (default True).")
    ap.add_argument("--no-save-fig", dest="save_fig", action="store_false", help="Disable saving figures.")
    ap.add_argument("--write-csv", action="store_true", default=True, help="Write CSVs (default True).")
    ap.add_argument("--no-write-csv", dest="write_csv", action="store_false", help="Disable writing CSVs.")
    args = ap.parse_args()

    root_dir = Path(args.root)
    shot_dirs = find_shot_dirs(root_dir)

    # Apply exclusions
    exclude_all = {s.lower() for s in EXCLUDE_SHOTS}
    shot_dirs = [sd for sd in shot_dirs if sd.name.lower() not in exclude_all]

    if not shot_dirs:
        raise SystemExit(f"No 'shot*' folders found under {root_dir.resolve()}")

    pieces = []
    by_shot = {}

    for sd in shot_dirs:
        theory_csv = sd / "tof_speeds.csv"
        exp_csv    = sd / "tof_speeds_experimental.csv"
        if not theory_csv.is_file() or not exp_csv.is_file():
            print(f"[WARN] Skipping {sd.name} (missing CSVs).")
            continue

        L_det, L_static, _ = get_shot_lengths(sd)
        df_t = load_theory(theory_csv)
        df_e = load_experiment(exp_csv)
        m = merge_nearest(df_e, df_t, tol=args.tol)

        # Compute both coordinates
        m["x_abs_m"] = m["x_mid_m"] - (L_det + L_static)
        m["x_norm"]  = m["x_abs_m"] / L_det

        m["shot"] = sd.name
        m["L_det_m"] = L_det
        m["L_static_m"] = L_static
        pieces.append(m)
        by_shot[sd.name] = m.copy()

    if not pieces:
        raise SystemExit("No merged points to fit/plot.")

    # Select X column
    x_col = "x_abs_m" if args.x_axis == "absolute" else "x_norm"

    # ------------- Global fit -------------
    df_all = pd.concat(pieces, ignore_index=True)
    df_all = df_all[np.isfinite(df_all[x_col]) & np.isfinite(df_all["percent_error"])].copy()

    x_all = df_all[x_col].to_numpy()
    y_all = df_all["percent_error"].to_numpy()

    m_all, b_all, se_m_all, se_b_all, yhat_all, resid_all, r2_all, rmse_all = linear_fit_with_se(x_all, y_all)
    df_all["y_hat"] = yhat_all
    df_all["residual"] = resid_all

    # Axis labeling helpers
    if args.x_axis == "absolute":
        xlabel_scatter = r"Absolute distance from diaphragm  $x - (L_{\mathrm{SD}} + L_{\mathrm{DD}})\;\mathrm{[m]}$"
        slope_units    = "percentage points per meter"
        title_suffix   = "vs Absolute Position"
    else:
        xlabel_scatter = r"Normalised distance  $\xi = \dfrac{x - (L_{\mathrm{SD}} + L_{\mathrm{DD}})}{L_{\mathrm{DT}}}$"
        slope_units    = "percentage points per unit $\\xi$"
        title_suffix   = "vs Normalized Position"

    # ---------- Figure A: global fit + residuals ----------
    figA, (ax0, ax1) = plt.subplots(nrows=2, ncols=1, figsize=(10, 8), sharex=True)

    for shot, g in df_all.groupby("shot", sort=False):
        ax0.plot(g[x_col], g["percent_error"], marker="o", linestyle="", label=shot, alpha=0.9)
    xx = np.linspace(np.nanmin(x_all), np.nanmax(x_all), 500)
    ax0.plot(xx, m_all * xx + b_all, lw=2.0, color="black",
             label=f"Global OLS: y = {m_all:.3f}x + {b_all:.3f}\n$R^2$ = {r2_all:.3f}")
    ax0.axhline(0, color="0.2", lw=1.0, ls="--")
    ax0.set_ylabel(r"Percent error:  $100\,(U_{\mathrm{exp}}-U_{\mathrm{theory}})/U_{\mathrm{theory}}$")
    ax0.grid(True, which="both", linestyle=":")
    panel_title(ax0, "a", f"TOF Percent Error {title_suffix} (Global OLS fit), excluding {', '.join(sorted(EXCLUDE_SHOTS)) or 'none'}", fontsize=13)
    ax0.legend(title="Shot", ncol=2)

    # residuals
    for shot, g in df_all.groupby("shot", sort=False):
        ax1.plot(g[x_col], g["residual"], marker="o", linestyle="", label=shot, alpha=0.9)
    ax1.axhline(0.0, color="0.2", lw=1.0, ls="--")
    ax1.set_xlabel(xlabel_scatter)
    ax1.set_ylabel("Residual (percentage points)")
    ax1.grid(True, which="both", linestyle=":")
    panel_title(ax1, "b", "Residuals after Global OLS fit", fontsize=13)

    figA.tight_layout()

    # ------------- Per-shot fits -------------
    rows = []
    overlay_lines = []
    for shot, mshot in by_shot.items():
        g = mshot.dropna(subset=[x_col, "percent_error"]).copy()
        if len(g) < 2:
            print(f"[WARN] {shot}: not enough points for a regression.")
            continue
        m_s, b_s, se_m_s, se_b_s, yhat_s, resid_s, r2_s, rmse_s = linear_fit_with_se(
            g[x_col].to_numpy(), g["percent_error"].to_numpy()
        )
        g["y_hat_shot"] = yhat_s
        g["residual_shot"] = resid_s
        by_shot[shot] = g

        rows.append({
            "shot": shot,
            "n_points": len(g),
            "slope_m": m_s,
            "slope_se": se_m_s,
            "intercept_b": b_s,
            "intercept_se": se_b_s,
            "r2": r2_s,
            "rmse": rmse_s,
            "slope_delta_vs_global": m_s - m_all,
            "intercept_delta_vs_global": b_s - b_all,
        })

        # Prep line for overlay panel
        xg = np.linspace(g[x_col].min(), g[x_col].max(), 100)
        yg = m_s * xg + b_s
        overlay_lines.append((shot, xg, yg))

    if not rows:
        raise SystemExit("No per-shot regressions computed.")

    df_fit = pd.DataFrame(rows).sort_values("shot").reset_index(drop=True)

    # ---------- Figure B: compare per-shot regressions ----------
    figB, axs = plt.subplots(nrows=2, ncols=2, figsize=(12, 9))
    ax_tl, ax_tr, ax_bl, ax_br = axs.flat

    # (top-left) overlay lines + data
    for shot, g in by_shot.items():
        ax_tl.plot(g[x_col], g["percent_error"], linestyle="", marker="o", alpha=0.6, label=f"{shot} data")
    for (shot, xg, yg) in overlay_lines:
        ax_tl.plot(xg, yg, lw=2, label=f"{shot} fit")
    xx_all = np.linspace(df_all[x_col].min(), df_all[x_col].max(), 300)
    ax_tl.plot(xx_all, m_all * xx_all + b_all, lw=2.5, color="black", ls="--",
               label=f"Global fit ({m_all:.3f}x + {b_all:.3f})")
    ax_tl.grid(True, linestyle=":")
    ax_tl.set_ylabel(r"Percent error:  $100\,(U_{\mathrm{exp}}-U_{\mathrm{theory}})/U_{\mathrm{theory}}$")
    panel_title(ax_tl, "a", "Per-shot regressions overlay")
    ax_tl.legend(fontsize=8, ncol=2)

    # (top-right) slopes with 95% CI
    shots = df_fit["shot"].tolist()
    idx = np.arange(len(shots))
    slopes = df_fit["slope_m"].to_numpy()
    se_slopes = df_fit["slope_se"].to_numpy()
    ci = 1.96 * se_slopes
    ax_tr.errorbar(idx, slopes, yerr=ci, fmt="o", capsize=4)
    ax_tr.axhline(m_all, color="black", ls="--", lw=1.5, label="Global slope")
    ax_tr.set_xticks(idx, shots, rotation=45, ha="right")
    ax_tr.set_ylabel(f"Slope ({slope_units})")
    panel_title(ax_tr, "b", "Per-shot slope comparison (95% CI)")
    ax_tr.grid(True, linestyle=":")
    ax_tr.legend()

    # (bottom-left) intercepts with 95% CI
    intercepts = df_fit["intercept_b"].to_numpy()
    se_intercepts = df_fit["intercept_se"].to_numpy()
    ci_b = 1.96 * se_intercepts
    ax_bl.errorbar(idx, intercepts, yerr=ci_b, fmt="o", capsize=4)
    ax_bl.axhline(b_all, color="black", ls="--", lw=1.5, label="Global intercept")
    ax_bl.set_xticks(idx, shots, rotation=45, ha="right")
    ax_bl.set_ylabel("Intercept (percentage points)")
    panel_title(ax_bl, "c", "Per-shot intercept comparison (95% CI)")
    ax_bl.grid(True, linestyle=":")
    ax_bl.legend()

    # (bottom-right) deltas vs global slope (bars) + R^2 annotation
    ax_br.bar(idx, df_fit["slope_delta_vs_global"].to_numpy(), width=0.6)
    ax_br.axhline(0.0, color="black", lw=1.0)
    for i, r2 in enumerate(df_fit["r2"].to_numpy()):
        ax_br.text(i, 0, f"$R^2$={r2:.2f}", ha="center", va="bottom", fontsize=9)
    ax_br.set_xticks(idx, shots, rotation=45, ha="right")
    ax_br.set_ylabel("Slope − Global slope")
    panel_title(ax_br, "d", r"Difference from global slope (with $R^2$)")
    ax_br.grid(True, axis="y", linestyle=":")

    figB.tight_layout()

    # ---------- Save figs ----------
    if args.save_fig:
        suf = args.save_suffix
        figA_path = Path(f"tof_percent_error_regression_residuals{suf}.png")
        figB_path = Path(f"tof_percent_error_per_shot_regressions{suf}.png")
        figA.savefig(figA_path, bbox_inches='tight', dpi=800)
        figB.savefig(figB_path, bbox_inches='tight', dpi=800)
        print(f"[INFO] Saved figures -> {figA_path.resolve()} , {figB_path.resolve()}")

    # ---------- Write CSVs ----------
    if args.write_csv:
        suf = args.save_suffix
        csv_global = Path(f"tof_percent_error_with_fit{suf}.csv")
        csv_shot   = Path(f"per_shot_regression_summary{suf}.csv")

        df_all_out = df_all[["shot", "x_mid_m", "x_abs_m", "x_norm",
                             "U_exp_mps", "U_theory_mps",
                             "percent_error", "y_hat", "residual"]].copy()
        df_all_out["fit_slope_m"] = m_all
        df_all_out["fit_intercept_b"] = b_all
        df_all_out["fit_r2"] = r2_all
        df_all_out["x_axis_used"] = args.x_axis
        df_all_out.to_csv(csv_global, index=False)
        print(f"[INFO] Wrote global data+fit -> {csv_global.resolve()}")

        df_fit_out = df_fit.copy()
        df_fit_out["x_axis_used"] = args.x_axis
        df_fit_out.to_csv(csv_shot, index=False)
        print(f"[INFO] Wrote per-shot regression summary -> {csv_shot.resolve()}")

    # ---------- Console summary ----------
    unit_note = "[m]" if args.x_axis == "absolute" else "[dimensionless]"
    print(f"\n[GLOBAL] OLS on X={args.x_axis} {unit_note}: "
          f"percent_error ≈ {m_all:.6f} * x + {b_all:.6f}  (R^2 = {r2_all:.4f}, RMSE = {rmse_all:.4f})")


if __name__ == "__main__":
    main()
