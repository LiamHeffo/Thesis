#!/usr/bin/env python3
"""
a_percent_error_plot.py  (bar charts + panel labels)
----------------------------------------------------
Produces a 2×2 figure of percent error in sound speed for Eilmer, Pitot3, and L1d,
relative to the theoretical sound speed configured in
`state_variable_comparison_manual_eilmer_v3.py`.

All subplots share the same y-axis limits, computed from the global min/max of
the available percent-error values with a small padding.
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, Optional, Tuple, List

import numpy as np
import matplotlib.pyplot as plt

import state_variable_comparison_manual_eilmer_v3 as cfg


# ------------------------ helpers from original script ------------------------
def driver_length_for(shot: str) -> float:
    L_default = getattr(cfg, "DRIVER_LENGTH_M", 2.5)
    L_over = getattr(cfg, "DRIVER_LENGTHS", {})
    return float(L_over.get(shot, L_default))

def read_l1d_first_a_and_xmid(shot: str) -> Tuple[Optional[float], Optional[np.ndarray]]:
    fpath = Path(cfg.L1D_FILE_TMPL.format(shot=shot))
    if not fpath.exists():
        print(f"[L1D] Missing: {fpath}")
        return None, None
    with fpath.open("r") as f:
        header = f.readline().strip("# \n").split()
        _ = f.readline()
    try:
        data = np.loadtxt(str(fpath), comments="#")
    except Exception as e:
        print(f"[L1D] Could not load {fpath}: {e}")
        return None, None
    have = header
    xmid = data[:, have.index("xmid")] if "xmid" in have else None
    if "a" not in have:
        print(f"[L1D] 'a' not in columns: {have}")
        return None, xmid
    a_first = float(data[0, have.index("a")])
    return a_first, xmid

def percent_error(a_est: Optional[float], a_th: Optional[float]) -> Optional[float]:
    if a_est is None or a_th is None or a_th == 0.0:
        return None
    return 100.0 * (a_est - a_th) / a_th


# ------------------------------ new helpers -----------------------------------
_PANEL_TAGS = list("abcdefghijklmnopqrstuvwxyz")

def _panel_label(idx: int) -> str:
    """Return 'a', 'b', ... for 0-based idx; falls back to 1-based numbers if needed."""
    return _PANEL_TAGS[idx] if idx < len(_PANEL_TAGS) else str(idx + 1)

def _add_bar_labels(ax: plt.Axes, rects):
    """Attach a text label above each bar displaying its height (percent)."""
    for r in rects:
        h = r.get_height()
        if not np.isfinite(h):
            continue
        ax.text(r.get_x() + r.get_width()/2.0, h,
                f"{h:+.1f}%", ha="center", va="bottom", fontsize=9)


# ------------------------------- main script ----------------------------------
def main():
    shots = list(cfg.SHOTS)
    OUTDIR = Path("./figs")
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Precompute all errors to establish global y-limits
    all_errs: List[float] = []
    per_shot_errs: Dict[str, Tuple[Optional[float], Optional[float], Optional[float]]] = {}
    for shot in shots:
        a_th = cfg.THEORETICAL_SOUND_SPEED.get(shot, None)
        a_e  = cfg.EILMER_MANUAL.get(shot, {}).get("a", None)
        a_p  = cfg.PITOT3_STATES.get(shot, {}).get("a", None)
        a_l1d, _ = read_l1d_first_a_and_xmid(shot)

        e_err = percent_error(a_e, a_th)
        p_err = percent_error(a_p, a_th)
        l_err = percent_error(a_l1d, a_th)

        per_shot_errs[shot] = (e_err, p_err, l_err)
        for v in (e_err, p_err, l_err):
            if v is not None and np.isfinite(v):
                all_errs.append(float(v))

    # Compute global y-limits with padding
    if all_errs:
        ymin, ymax = min(all_errs), max(all_errs)
        if ymin == ymax:
            pad = 1.0 if abs(ymin) < 1e-9 else 0.05 * abs(ymin)
            ymin -= pad; ymax += pad
        else:
            span = ymax - ymin
            pad = 0.08 * span
            ymin -= pad; ymax += pad
    else:
        ymin, ymax = -5.0, 5.0  # fallback

    # 2×2 layout (assumes 4 shots in cfg.SHOTS)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharey=True)
    axes = axes.ravel()

    for i, shot in enumerate(shots):
        ax = axes[i]
        ax.grid(True, axis="y", alpha=0.25)
        ax.tick_params(axis="both", labelsize=10)

        # Fixed order and colours: L1d (C0), Eilmer (C1), Pitot3 (C2)
        e_err, p_err, l_err = per_shot_errs[shot]
        cats_full  = ["L1d", "Eilmer", "Pitot3"]
        vals_full  = [l_err,  e_err,     p_err]
        colors     = ["C0",   "C1",      "C2"]

        # x positions are fixed so left/middle/right are preserved
        x = np.arange(3)

        # Draw bars only for finite values, but keep slots aligned
        rects = []
        for xi, val, col in zip(x, vals_full, colors):
            if val is None or not np.isfinite(val):
                continue
            rects.append(ax.bar(xi, val, width=0.6, color=col, alpha=0.85)[0])

        # If nothing to plot, mark panel as empty
        if not rects:
            ax.text(0.5, 0.5, "No percent-error data", ha="center", va="center", transform=ax.transAxes)
            ax.axis("off")
        else:
            _add_bar_labels(ax, rects)

        # Axis cosmetics
        ax.set_xticks(x, cats_full)
        ax.set_ylabel("Percent error in sound speed (%)", fontsize=11)
        ax.set_ylim(ymin, ymax)

        # Panel-labelled title
        tag = _panel_label(i)
        ax.set_title(f"({tag}) {shot}", fontsize=12, pad=8)

        # Optional: show driver length as context (light, unobtrusive)
        L = driver_length_for(shot)
        ax.text(0.98, 0.02, f"L = {L:.2f} m", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=9, alpha=0.8)

    # fig.suptitle("Percent error in sound speed: Eilmer / Pitot3 / L1d", fontsize=14, y=0.98)
    fig.tight_layout()
    out_png = OUTDIR / "a_percent_error_bars.png"
    out_pdf = OUTDIR / "a_percent_error_bars.pdf"
    fig.savefig(out_png, dpi=800, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=800, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] Wrote {out_png} and {out_pdf}")

if __name__ == "__main__":
    main()
