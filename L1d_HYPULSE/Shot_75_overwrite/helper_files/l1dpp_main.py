#!/usr/bin/env python3
"""
l1dpp_main.py
-------------
Main driver for L1d shock-arrival and shock-speed post-processing.
Splits logic across modules:
  - l1dpp_io
  - l1dpp_shock
  - l1dpp_plot

Run:
  python3 l1dpp_main.py
"""
from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pandas as pd

from l1dpp_io import (
    find_history_files,
    parse_history_series_extra,
    load_history_map,
)
from l1dpp_shock import (
    arrival_by_multiplier,
    estimate_arrival_time_ms,
    estimate_p1_p2,
    us_from_pjump,
)
from l1dpp_plot import plot_us_comparison


# ================= USER CONFIG =================
CONFIG = {
    "DATA_DIR": "HYPULSE_SID_static",
    "OUTPUT_DIR": "postproc",

    # History location map (choose one approach)
    "HISTORY_MAP": {},  # optional direct dict id->x
    "HISTORY_MAP_CSV": "history_locations.csv",
    "HISTORY_MAP_DIR": "helper_files",
    "X0": 0.0, "DX": 1.0,  # fallback if no dict/CSV

    # Auto x-position mapping for history files (when CSV lacks entries beyond first sensors)
    "TOF_COUNT": 5,        # first N files are TOF sensors (ids 0..N-1)
    "DX_HIST_M": 0.5,      # spacing between subsequent history locations [m]
    "X_BASE_M": 0.0,       # absolute x of (cdrL + ddrL) [m]; set this for your rig

    # Experimental TOF CSV (optional)
    "EXPERIMENTAL_TOF_CSV": "helper_files/tof_speeds_experimental.csv",

    # Gas/physics
    "gamma": 1.4,
    "US_METHOD": "ideal",       # "ideal" or "equilibrium" (needs SDToolbox+Cantera)
    "EQ_MECH": "airNASA9noions.cti",
    "EQ_COMP": "O2:1 N2:3.76",
    "R_AIR": 287.0,

    # Arrival detection options
    "ARRIVAL_MODE": "multiplier",   # "multiplier" or "slope"
    "ARRIVAL_FACTOR": 25.0,
    "ARRIVAL_SUSTAIN_MS": 0.02,
    "BASELINE_FRAC": 0.10,
    "BASELINE_STAT": "median",

    "POST_GUARD_MS": 0.02,
    "POST_WINDOW_MS": 0.30,
    "SMOOTH_FRAC": 0.01,

    "TITLE": "Shock Speed: Pressure-Jump vs TOF",

    "X_BASE_M": 2.44 + 10.177,  # set to (cdrL + ddrL) for auto history x mapping
}


def main():
    cfg = CONFIG
    data_dir = Path(cfg["DATA_DIR"]).resolve()
    out_dir = Path(cfg["OUTPUT_DIR"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Histories
    hist_files = find_history_files(data_dir)
    if not hist_files:
        raise SystemExit(f"No history-loc-*.data files found in {data_dir}")

    # Extract integer ids from filenames
    ids: list[int] = []
    for p in hist_files:
        m = re.search(r"history-loc-(\d+)\.data$", p.name)
        if m:
            ids.append(int(m.group(1)))
    ids = sorted(set(ids))

    # Load x-positions for those ids
    xmap = load_history_map(cfg, ids, base_dir=data_dir)

    # Auto-derive missing x positions for history ids beyond the TOF sensors.
    # Rule: history-loc-0005.data is 0.5 m downstream of (cdrL + ddrL),
    # and each subsequent id steps by DX_HIST_M.
    tof_n = int(cfg.get("TOF_COUNT", 5))
    dx_hist = float(cfg.get("DX_HIST_M", 0.5))
    x_base = float(cfg.get("X_BASE_M", 0.0))  # set to (cdrL + ddrL)
    for hid in ids:
        if hid not in xmap and hid >= tof_n:
            xmap[hid] = x_base + dx_hist * (hid - (tof_n - 1))

    # 2) Per-history arrivals, P1, P2, Us
    rows: list[dict] = []
    for p in hist_files:
        m = re.search(r"history-loc-(\d+)\.data$", p.name)
        hid = int(m.group(1)) if m else None
        if hid is None:
            continue

        t_s, p_Pa, vel, T_K, a_mps = parse_history_series_extra(p)
        if t_s.size == 0:
            continue

        # FIXED: seconds -> milliseconds
        t_ms = t_s * 1e3
        p_MPa = p_Pa * 1e-6

        if cfg["ARRIVAL_MODE"].lower().startswith("mult"):
            t_arr = arrival_by_multiplier(
                t_ms,
                p_MPa,
                factor=float(cfg["ARRIVAL_FACTOR"]),
                smooth=True,
                sustain_ms=cfg["ARRIVAL_SUSTAIN_MS"],
                baseline_frac=float(cfg["BASELINE_FRAC"]),
                baseline_stat=str(cfg["BASELINE_STAT"]),
            )
        else:
            t_arr = estimate_arrival_time_ms(t_ms, p_MPa)

        P1_MPa, P2_MPa = estimate_p1_p2(
            t_ms,
            p_MPa,
            t_arr,
            baseline_frac=float(cfg["BASELINE_FRAC"]),
            baseline_stat=str(cfg["BASELINE_STAT"]),
            post_guard_ms=float(cfg["POST_GUARD_MS"]),
            post_window_ms=float(cfg["POST_WINDOW_MS"]),
            smooth_frac=float(cfg["SMOOTH_FRAC"]),
        )

        print(f"[info] hist {hid:04d} x={xmap.get(hid, np.nan):.3f} m: t_arr={t_arr:.3f} ms, P1={P1_MPa:.3f} MPa, P2={P2_MPa:.3f} MPa")

        # Upstream T1 and a1 from baseline window (robust to zero/NaN data)
        n0 = max(1, int(cfg["BASELINE_FRAC"] * len(T_K)))
        T1_hat = float(np.nanmedian(T_K[:n0])) if len(T_K) else 300.0

        if len(a_mps):
            a1_try = float(np.nanmedian(a_mps[:n0]))
        else:
            a1_try = float("nan")
        if not np.isfinite(a1_try) or a1_try <= 1e-3:
            if not np.isfinite(T1_hat) or T1_hat <= 1.0:
                T1_hat = 300.0
            a1_hat = float(np.sqrt(cfg["gamma"] * cfg["R_AIR"] * T1_hat))
        else:
            a1_hat = a1_try

        Us = us_from_pjump(
            P1_MPa * 1e6,
            P2_MPa * 1e6,
            method=str(cfg["US_METHOD"]),
            gamma=float(cfg["gamma"]),
            T1_K=T1_hat,
            a1_hint=a1_hat,
            comp=str(cfg["EQ_COMP"]),
            mech=str(cfg["EQ_MECH"]),
            R_air=float(cfg["R_AIR"]),
        )

        rows.append(
            {
                "hist_id": hid,
                "x_m": xmap.get(hid, np.nan),
                "arrival_ms": float(t_arr),
                "P1_MPa": float(P1_MPa),
                "P2_MPa": float(P2_MPa),
                "Us_pjump_mps": float(Us),
            }
        )

    df_hist = pd.DataFrame(rows).sort_values("hist_id").reset_index(drop=True)
    df_hist.to_csv(out_dir / "arrival_by_history.csv", index=False)

    # 3) Theoretical TOF speeds (between consecutive histories)
    df_valid = df_hist[
        np.isfinite(df_hist["arrival_ms"]) & np.isfinite(df_hist["x_m"])
    ].sort_values("x_m")
    tof_rows: list[dict] = []
    for (i1, r1), (i2, r2) in zip(
        df_valid.iloc[:-1].iterrows(), df_valid.iloc[1:].iterrows()
    ):
        dx = float(r2["x_m"] - r1["x_m"])
        dt_ms = float(r2["arrival_ms"] - r1["arrival_ms"])
        if dt_ms > 0 and np.isfinite(dx):
            tof_rows.append(
                {
                    "hist_i": int(r1["hist_id"]),
                    "x1_m": float(r1["x_m"]),
                    "t1_ms": float(r1["arrival_ms"]),
                    "hist_j": int(r2["hist_id"]),
                    "x2_m": float(r2["x_m"]),
                    "t2_ms": float(r2["arrival_ms"]),
                    "x_mid_m": 0.5 * (float(r1["x_m"]) + float(r2["x_m"])),
                    "dx_m": dx,
                    "dt_ms": dt_ms,
                    "Us_tof_mps": dx / (dt_ms * 1e-3),
                }
            )
    df_tof = pd.DataFrame(tof_rows)
    if not df_tof.empty:
        df_tof.to_csv(out_dir / "tof_speeds_theoretical.csv", index=False)

    # 4) Experimental TOF CSV (optional)
    df_exp = pd.DataFrame(columns=["sensor_i", "sensor_j", "x_mid_m", "Us_exp_mps"])
    exp_csv = Path(cfg.get("EXPERIMENTAL_TOF_CSV", ""))
    if not exp_csv.is_absolute():
        alt = data_dir / exp_csv
        if alt.is_file():
            exp_csv = alt
    if exp_csv.is_file():
        try:
            df_exp = pd.read_csv(exp_csv)
            # normalize headers
            cols = {c.lower().strip(): c for c in df_exp.columns}
            df_exp = df_exp.rename(
                columns={
                    cols.get("sensor_i", "sensor_i"): "sensor_i",
                    cols.get("sensor_j", "sensor_j"): "sensor_j",
                    cols.get("x_mid_m", "x_mid_m"): "x_mid_m",
                    cols.get("us_exp_mps", "us_exp_mps"): "Us_exp_mps",
                }
            )
            df_exp = df_exp[["sensor_i", "sensor_j", "x_mid_m", "Us_exp_mps"]].copy()
            df_exp.to_csv(out_dir / "tof_speeds_experimental.csv", index=False)
        except Exception as e:
            print(f"[WARN] Could not read experimental TOF CSV '{exp_csv}': {e}")

    # 5) Plot (history-only blue line)
    png = plot_us_comparison(
        out_dir,
        df_hist,
        df_tof,
        df_exp,
        cfg.get("TITLE", "Shock Speed: Pressure-Jump vs TOF"),
    )

    print(f"[OK] Wrote:\n  {out_dir / 'arrival_by_history.csv'}")
    if not df_tof.empty:
        print(f"  {out_dir / 'tof_speeds_theoretical.csv'}")
    print(f"  {png}")
    if exp_csv.is_file():
        print(f"  {out_dir / 'tof_speeds_experimental.csv'}")


if __name__ == "__main__":
    main()
