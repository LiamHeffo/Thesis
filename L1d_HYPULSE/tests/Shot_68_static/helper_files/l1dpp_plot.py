#!/usr/bin/env python3
"""
l1dpp_plot.py
-------------
Plotting utilities for L1d shock-speed post-processing.

Blue line is drawn from per-history P2/P1 shock speeds.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path


def plot_us_comparison(out_dir: Path, df_hist: pd.DataFrame, df_tof: pd.DataFrame,
                       df_exp: pd.DataFrame, title: str) -> Path:
    fig, ax = plt.subplots(figsize=(9, 5))

    # Blue line from per-history P2/P1 (connect the points along x)
    if df_hist is not None and not df_hist.empty:
        d = df_hist[['x_m', 'Us_pjump_mps']].dropna().sort_values('x_m')
        if len(d) >= 2:
            ax.plot(
                d['x_m'].to_numpy(float),
                d['Us_pjump_mps'].to_numpy(float),
                '-', lw=1.8, label='Pressure-jump (per-history)'
            )
            ax.scatter(
                d['x_m'].to_numpy(float),
                d['Us_pjump_mps'].to_numpy(float),
                s=28
            )
        elif len(d) == 1:
            ax.scatter(d['x_m'], d['Us_pjump_mps'], s=28,
                       label='Pressure-jump (per-history)')

    # # Theoretical TOF points
    # if df_tof is not None and not df_tof.empty:
    #     ax.scatter(
    #         df_tof["x_mid_m"], df_tof["Us_tof_mps"],
    #         s=28, marker="^", label="Time-of-flight (theoretical)"
    #     )

    # Experimental TOF points
    if df_exp is not None and not df_exp.empty:
        ax.scatter(
            df_exp["x_mid_m"], df_exp["Us_exp_mps"],
            s=28, marker="s", label="Time-of-flight (experimental)"
        )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("Shock speed, Us (m/s)")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = out_dir / "Us_comparison.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
