
#!/usr/bin/env python3
"""
state_variable_comparison.py
----------------------------
Produce three figures (u, a, rho), each with a 2x2 grid of subplots for the four
test cases: shot68, shot75, shot90, shot93. Each subplot shows three curves
(Eilmer, Pitot3, L1d). Curves are horizontal (constant) because, for tindx=0,
the state variables are constant; we take the FIRST available value for each
technique (as requested).

How Eilmer data are accessed (workflow copied from your postprocess_snapshot.py):
1) Prefer fast ASCII path via .pvd + ASCII VTU:
   - Parse the PVD to get filenames for the chosen time.
   - For each VTU piece, read CellData arrays (ASCII) for: pos.x and the needed vars.
   - Concatenate and sort by pos.x (for a clean x-grid if needed).
2) If ASCII parsing fails (e.g., VTUs are binary/appended), fall back to PyVista:
   - Read the .pvd or a single .pvtu with PyVista.
   - Convert cell data to point data and sample the centerline.
   - Extract arrays and take the first value for each required variable.
This mirrors the two-path design used in postprocess_snapshot.py, just trimmed to
what is needed here.

How L1d data are accessed:
- Read ./shotXX/l1d/state_variables/slug-0000-cells.data (tindx=0). The header
  row names the columns (xmid, rho, u, a, etc.). We take the first row value for
  each requested variable and plot as a constant line over xmid.

How Pitot3 data are provided:
- Populate the PITOT3_STATES dict below with scalar values for u, a, rho for each
  shot, e.g. {"shot68": {"u": 1.23e6, "a": 1200.0, "rho": 0.45}, ...}.

Outputs:
- ./figs/state_u.png (and .pdf), ./figs/state_a.png (and .pdf), ./figs/state_rho.png (and .pdf)

Notes:
- Styling aims for journal-quality: larger fonts, tight layout, consistent axes,
  gridlines, and unobtrusive legends located at 'center right' in each subplot.
- If a field name differs in your Eilmer VTU (e.g., 'e' vs 'u', 'sound_speed' vs 'a'),
  adjust ALIASES below.
"""

from __future__ import annotations
import os
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt

# --------------------
# User configuration
# --------------------

SHOTS = ["shot68", "shot75", "shot90", "shot93"]

# Where to find Eilmer outputs for each shot.
# Provide either a 'pvd' path (preferred) or a 'pvtu' path per shot.
# Example default guesses (edit to match your layout):
EILMER_SOURCES = {
    # Prefer a .pvd time series; we will take time_index=-1 by default
    "shot68": {"pvd": "./shot68/eilmer/state_variables/cst_static.pvd", "time_index": 0, "use_vtk": False},
    "shot75": {"pvd": "./shot75/eilmer/state_variables/cst_static.pvd", "time_index": 0, "use_vtk": False},
    "shot90": {"pvd": "./shot90/eilmer/state_variables/cst_static.pvd", "time_index": 0, "use_vtk": False},
    "shot93": {"pvd": "./shot93/eilmer/state_variables/cst_static.pvd", "time_index": 0, "use_vtk": False},
    # If your VTUs are binary/appended, set "use_vtk": True or provide a "pvtu" key instead.
}

# L1d file location template (tindx=0)
L1D_FILE_TMPL = "./{shot}/l1d/state_variables/slug-0000-cells.data"

# Provide Pitot3 scalar states here (example placeholders; replace with real values).
# Units should match Eilmer/L1d (u: J/kg, a: m/s, rho: kg/m^3).

def h_to_u(h, p, rho):
    return h - p*1/rho

PITOT3_STATES: Dict[str, Dict[str, float]] = {
    "shot68": {"u": h_to_u(8.55e6, 34.76e6, 22.90), "a": 1333, "rho": 22.9},
    "shot75": {"u": h_to_u(3.01e6, 15.07e6, 14.31), "a": 1230, "rho": 14.31},
    "shot90": {"u": h_to_u(3.65e6, 19.26e6, 16.02), "a": 1295, "rho": 16.02},
    "shot93": {"u": h_to_u(3.65e6, 19.61e6, 16.31), "a": 1295, "rho": 16.31},
}

# Variable aliases to tolerate different naming conventions in Eilmer VTU files
ALIASES = {
    "u": ["u", "e", "e_int", "internal_energy"],
    "a": ["a", "sound_speed", "c"],
    "rho": ["rho", "density"],
    "x": ["pos.x", "x", "xmid", "arc_length"],
}

# Figure output directory
OUTDIR = Path("./figs")
OUTDIR.mkdir(parents=True, exist_ok=True)

# --------------------
# Utilities
# --------------------

def _first_existing(d: dict, keys: List[str]):
    for k in keys:
        if k in d:
            return k
    return None

def _find_alias_name(have: List[str], want: str) -> Optional[str]:
    """Return an available name matching any alias for 'want'."""
    aliases = ALIASES.get(want, [want])
    for a in aliases:
        if a in have:
            return a
    return None

# --------------------
# Eilmer readers (mirroring postprocess_snapshot.py workflow)
# --------------------

def parse_pvd(pvd_path: Path) -> Tuple[List[float], dict]:
    tree = ET.parse(str(pvd_path))
    root = tree.getroot()
    by_time = defaultdict(list)
    for ds in root.findall(".//DataSet"):
        t = float(ds.attrib.get("timestep", "0.0"))
        by_time[t].append(ds.attrib["file"])
    times = sorted(by_time.keys())
    return times, by_time

def read_vtu_ascii_cell_arrays(path: Path, fields: set[str] | None = None) -> Tuple[dict, int]:
    tree = ET.parse(str(path))
    root = tree.getroot()
    piece = root.find(".//UnstructuredGrid/Piece")
    if piece is None:
        raise RuntimeError(f"Could not find <Piece> in {path}")
    ncells = int(piece.attrib["NumberOfCells"])
    cell_data = piece.find("CellData")
    if cell_data is None:
        raise RuntimeError(f"No <CellData> section in {path}")
    out = {}
    for da in cell_data.findall("DataArray"):
        name = da.attrib.get("Name", "")
        if fields is not None and name not in fields:
            continue
        txt = (da.text or "").strip()
        if not txt:
            # Likely binary/appended; force VTK path
            raise ValueError(f"{path} appears not to be ASCII for array '{name}'.")
        arr = np.fromstring(txt, sep=" ")
        out[name] = arr
    return out, ncells

def load_eilmer_snapshot_ascii(pvd_path: Path, time_index: int, fields: List[str]) -> Tuple[dict, float]:
    pvd_dir = pvd_path.parent
    times, by_time = parse_pvd(pvd_path)
    if len(times) == 0:
        raise RuntimeError(f"No timesteps in {pvd_path}")
    if time_index < 0:
        time_index = len(times) + time_index
    if not (0 <= time_index < len(times)):
        raise IndexError(f"time_index out of range (0..{len(times)-1})")
    t = times[time_index]
    arrays_all = {f: [] for f in fields}
    for rel in by_time[t]:
        arrays, _ = read_vtu_ascii_cell_arrays(pvd_dir / rel, fields=set(fields))
        for f in fields:
            arrays_all[f].append(arrays[f])
    concat = {f: np.concatenate(arrays_all[f]) for f in fields}
    # Sort by x if present
    xname = _find_alias_name(list(concat.keys()), "x")
    if xname:
        order = np.argsort(concat[xname])
        for f in concat:
            concat[f] = concat[f][order]
    return concat, t

def load_eilmer_snapshot_vtk(pvd_or_pvtu: Path, is_pvd: bool, time_index: int) -> Tuple[dict, float]:
    try:
        import pyvista as pv
    except Exception as e:
        raise RuntimeError("PyVista is required for VTK path but is not installed.") from e
    if is_pvd:
        reader = pv.get_reader(str(pvd_or_pvtu))
        times = reader.time_values
        if len(times) == 0:
            raise RuntimeError(f"No time values in {pvd_or_pvtu}")
        if time_index < 0:
            time_index = len(times) + time_index
        if not (0 <= time_index < len(times)):
            raise IndexError(f"time_index out of range (0..{len(times)-1})")
        reader.set_active_time_value(times[time_index])
        ds = reader.read()
        tval = float(times[time_index])
    else:
        ds = pv.read(str(pvd_or_pvtu))
        # If no explicit time, treat as 0.0
        tval = 0.0
    if isinstance(ds, pv.MultiBlock):
        ds = ds.combine()
    # convert cells -> points for sampling (centerline)
    if ds.n_cells > 0 and ds.cell_data:
        ds = ds.cell_data_to_point_data(pass_cell_data=False)
    # Sample centerline along x
    xmin, xmax, ymin, ymax, zmin, zmax = ds.bounds
    xmid, ymid, zmid = 0.5*(xmin+xmax), 0.5*(ymin+ymax), 0.5*(zmin+zmax)
    sampled = ds.sample_over_line((xmin, ymid, zmid), (xmax, ymid, zmid), 2048)
    arrays = {name: np.asarray(sampled[name]) for name in sampled.array_names if sampled[name].ndim == 1}
    arrays["pos.x"] = np.asarray(sampled["arc_length"])
    return arrays, tval

def get_eilmer_scalar(shot: str, want: str) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """Return (value, xgrid) where value is the first datapoint for the aliased var 'want'."""
    src = EILMER_SOURCES.get(shot, {})
    pvd = src.get("pvd")
    pvtu = src.get("pvtu")
    time_index = int(src.get("time_index", -1))
    use_vtk = bool(src.get("use_vtk", False))
    fields_needed = ["pos.x"] + ALIASES.get(want, [want])
    arrays = {}
    try:
        if pvd and not use_vtk:
            arrays, _ = load_eilmer_snapshot_ascii(Path(pvd), time_index, fields_needed)
        else:
            path = Path(pvd) if pvd else Path(pvtu)
            if not path:
                raise RuntimeError(f"No Eilmer source path provided for {shot}")
            is_pvd = bool(pvd)
            arrays, _ = load_eilmer_snapshot_vtk(path, is_pvd=is_pvd, time_index=time_index)
    except Exception as e:
        # If ASCII failed, try VTK automatically as a fallback
        if pvd and not use_vtk:
            try:
                arrays, _ = load_eilmer_snapshot_vtk(Path(pvd), is_pvd=True, time_index=time_index)
            except Exception as e2:
                print(f"[EILMER] Failed for {shot}: {e2}")
                return None, None
        else:
            print(f"[EILMER] Failed for {shot}: {e}")
            return None, None

    have = list(arrays.keys())
    name = _find_alias_name(have, want)
    xname = _find_alias_name(have, "x")
    if name is None:
        print(f"[EILMER] '{want}' (aliases {ALIASES.get(want)}) not found for {shot}. Have: {have[:10]}...")
        return None, arrays.get(xname, None)
    val = float(np.asarray(arrays[name])[0])
    xgrid = np.asarray(arrays.get(xname)) if xname in arrays else None
    return val, xgrid

# --------------------
# L1d readers
# --------------------

def get_l1d_scalar(shot: str, want: str) -> Tuple[Optional[float], Optional[np.ndarray]]:
    """Read slug-0000-cells.data and return (value, xgrid)."""
    fpath = Path(L1D_FILE_TMPL.format(shot=shot))
    if not fpath.exists():
        print(f"[L1D] Missing file for {shot}: {fpath}")
        return None, None
    # Read header
    with fpath.open("r") as f:
        header = f.readline().strip("# \n").split()
        _ = f.readline()  # '# tindx 0' (ignored)
    try:
        data = np.loadtxt(str(fpath), comments="#")
    except Exception as e:
        print(f"[L1D] Could not load {fpath}: {e}")
        return None, None
    have = header
    name = _find_alias_name(have, want)
    xname = _find_alias_name(have, "x")
    if name is None:
        print(f"[L1D] '{want}' not in columns. Columns: {have}")
        return None, None
    icol = have.index(name)
    val = float(data[0, icol])
    xgrid = data[:, have.index(xname)] if xname in have else None
    return val, xgrid

# --------------------
# Pitot3 access
# --------------------

def get_pitot3_scalar(shot: str, want: str) -> Optional[float]:
    entry = PITOT3_STATES.get(shot, {})
    return entry.get(want, None)

# --------------------
# Plotting
# --------------------

def plot_grid_for_var(varname: str, ylabel: str, fname_stub: str):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.0), sharex=False, sharey=False)
    axes = axes.ravel()
    # Styling
    for ax in axes:
        ax.grid(True, which="both", alpha=0.25)
        ax.tick_params(axis='both', labelsize=10)

    for i, shot in enumerate(SHOTS):
        ax = axes[i]
        # Eilmer
        e_val, e_x = get_eilmer_scalar(shot, varname)
        # L1d
        l_val, l_x = get_l1d_scalar(shot, varname)
        # Pitot3
        p_val = get_pitot3_scalar(shot, varname)

        # Build an x-grid to draw horizontal lines over
        # Priority: L1d xmid -> Eilmer pos.x -> default
        if l_x is not None:
            xgrid = np.asarray(l_x)
        elif e_x is not None:
            xgrid = np.asarray(e_x)
        else:
            xgrid = np.linspace(0.0, 1.0, 500)

        # Plot available series as horizontal lines
        labels_drawn = []
        if e_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, e_val, dtype=float), lw=1.8, label="Eilmer")
            labels_drawn.append("Eilmer")
        if p_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, p_val, dtype=float), lw=1.8, linestyle="--", label="Pitot3")
            labels_drawn.append("Pitot3")
        if l_val is not None:
            ax.plot(xgrid, np.full_like(xgrid, l_val, dtype=float), lw=1.8, linestyle=":", label="L1d")
            labels_drawn.append("L1d")

        ax.set_title(shot, fontsize=12, pad=8)
        ax.set_xlabel("x (m)", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)

        if labels_drawn:
            ax.legend(loc="center right", frameon=False, fontsize=10)
        else:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")

    fig.suptitle(f"{varname} comparison (Eilmer vs Pitot3 vs L1d)", fontsize=14, y=0.98)
    fig.tight_layout()
    out_png = OUTDIR / f"state_{fname_stub}.png"
    out_pdf = OUTDIR / f"state_{fname_stub}.pdf"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] Wrote {out_png} and {out_pdf}")

def main():
    # u (internal energy)
    plot_grid_for_var("u", ylabel="u (J/kg)", fname_stub="u")
    # a (sound speed)
    plot_grid_for_var("a", ylabel="a (m/s)", fname_stub="a")
    # rho (density)
    plot_grid_for_var("rho", ylabel=r"$\rho$ (kg/m$^3$)", fname_stub="rho")

if __name__ == "__main__":
    main()
