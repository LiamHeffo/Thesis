#!/usr/bin/env python3
import pandas as pd
import re
from pathlib import Path

file_temp_press = "shot82_1913.3076577366676_znd.txt"
file_velocity  = "shot82_1913.3076577366676_znd2.txt"
output_file    = "driver_profile.csv"

def read_znd_data(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()
    data_start = None
    for i, line in enumerate(lines):
        if re.match(r"\s*\d", line):
            data_start = i
            break
    if data_start is None:
        raise ValueError(f"No numeric data found in {filepath}")

    df = pd.read_csv(
        filepath,
        delim_whitespace=True,
        comment="#",
        skiprows=data_start,
        header=None,
        engine="python"
    )
    print(f"[INFO] Columns in {Path(filepath).name}: {list(df.columns)}")
    return df

def main():
    # Load T & P
    df_tp = read_znd_data(file_temp_press)[[0, 3, 4]]
    df_tp.columns = ["Distance", "Pressure", "Temperature"]

    # Load velocity
    df_vel = read_znd_data(file_velocity)[[0, 1]]
    df_vel.columns = ["Distance", "Velocity"]

    # Merge on Distance (keep original row order)
    df = pd.merge(df_tp, df_vel, on="Distance", how="inner")

    # ---- x[m] = 1 - Distance (no row reordering) ----
    x_out = 1.0 - df["Distance"]

    # Build output with requested headers
    df_out = pd.DataFrame({
        "x[m]": x_out,
        "p[Pa]": df["Pressure"],
        "T[K]": df["Temperature"],
        "u[m/s]": df["Velocity"],
    })

    # x_contact[m]: 0.5 for first 5 rows, blank afterwards
    df_out["x_contact[m]"] = ""
    n = len(df_out)
    df_out.loc[:n-1, "x_contact[m]"] = 0.995

    # Write CSV
    df_out.to_csv(output_file, index=False)
    print(f"[INFO] Saved merged driver profile to {output_file}")
    print(f"[INFO] Final shape: {df_out.shape}")

if __name__ == "__main__":
    main()

