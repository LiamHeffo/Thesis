#!/usr/bin/env python3
"""
postprocess_snapshot.py
-----------------------
Generate 1D plots (p, T, velocity, etc.) from your simulation field snapshots.

This script supports two access paths:

1) ASCII VTU via PVD (minimal dependencies)
   - Use when your piece files `cst-b####-t####.vtu` are ASCII.
   - Example:
       python postprocess_snapshot.py --pvd ./plot/cst.pvd --time-index -1 --vars p T vel.x

2) VTK/PyVista (robust; works for binary/appended VTU and for slicing/sampling)
   - Use a `.pvtu` for a single snapshot or `.pvd` for a time series.
   - Example (single snapshot):
       python postprocess_snapshot.py --pvtu ./plot/cst-t0000.pvtu --vars p T vel.x
   - Example (time series with PyVista):
       python postprocess_snapshot.py --pvd ./plot/cst.pvd --time-index -1 --vars p T vel.x --use-vtk

Output:
- A stacked PNG figure saved to --outdir with the chosen variables vs x (centerline or cell-centroids).
- An optional CSV of the plotted data (same basename).

Notes:
- Your VTU files store fields in CellData (e.g., p, T, rho, vel.x/y/z, massf[*], etc.).
- For 1D profiles, this script uses `pos.x` (cell-centroid x) from the VTU when parsing ASCII,
  or samples along the geometric centerline when using VTK/PyVista.

Author: Collated for Liam Heffernan
"""

import argparse
import sys
import os
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

def _vars_str(vars_list):
    try:
        return ", ".join(vars_list)
    except Exception:
        return str(vars_list)

def _sanitize_for_filename(s: str) -> str:
    # Keep alphanum, replace others with underscore, collapse repeats
    import re
    s = re.sub(r"[^A-Za-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "var"

def _vars_token(vars_list, max_len: int = 80) -> str:
    try:
        toks = [_sanitize_for_filename(v) for v in vars_list]
    except Exception:
        toks = [_sanitize_for_filename(str(vars_list))]
    token = "+".join(toks)
    # limit length to avoid OS path limits
    if len(token) > max_len:
        token = token[:max_len].rstrip("_+")
    return token


# -----------------------------
# Minimal-dependency ASCII path
# -----------------------------

def read_vtu_ascii_cell_arrays(path, fields=None):
    """
    Read an ASCII .vtu file and return {name: np.ndarray} for CellData arrays.

    Parameters
    ----------
    path : str or Path
        Path to VTU file (ASCII format expected).
    fields : set[str] or None
        If provided, only return arrays whose Name is in this set.

    Returns
    -------
    (arrays_dict, ncells)
      arrays_dict: dict[str, np.ndarray] of length = NumberOfCells
      ncells: int
    """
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
            # likely binary/appended; raise to trigger VTK fallback
            raise ValueError(f"{path} appears not to be ASCII for array '{name}'.")
        arr = np.fromstring(txt, sep=" ")
        if arr.size != ncells:
            print(f"[warn] {path}: '{name}' length {arr.size} != NumberOfCells {ncells}", file=sys.stderr)
        out[name] = arr
    return out, ncells


def parse_pvd(pvd_path):
    """
    Parse a ParaView .pvd (Collection) file.

    Returns
    -------
    times : list[float]
    by_time : dict[float, list[str]]
      Mapping from time value to list of VTU piece file names.
    """
    tree = ET.parse(str(pvd_path))
    root = tree.getroot()
    by_time = defaultdict(list)
    for ds in root.findall(".//DataSet"):
        t = float(ds.attrib.get("timestep", "0.0"))
        by_time[t].append(ds.attrib["file"])
    times = sorted(by_time.keys())
    return times, by_time


def load_snapshot_from_pvd_ascii(pvd_path, time_index=-1, fields=("pos.x","p","T","vel.x")):
    """
    Load one time snapshot by concatenating arrays from all VTU pieces for that time.

    Parameters
    ----------
    pvd_path : str or Path
      Path to cst.pvd (or similar).
    time_index : int
      Which time to load (allows negatives: -1 = last).
    fields : tuple[str,...]
      Names of arrays to fetch from CellData in the VTUs.

    Returns
    -------
    (concat_dict, t)
      concat_dict: dict[str, np.ndarray] (concatenated across partitions, sorted by pos.x)
      t: absolute time of the chosen snapshot (float)
    """
    pvd_dir = Path(pvd_path).parent
    times, by_time = parse_pvd(pvd_path)
    if len(times) == 0:
        raise RuntimeError(f"No timesteps found in {pvd_path}.")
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

    # Concatenate partitions and sort by x for nicer plots
    concat = {f: np.concatenate(arrays_all[f]) for f in fields}
    order = np.argsort(concat["pos.x"])
    for f in concat:
        concat[f] = concat[f][order]
    return concat, t


def plot_stack_over_x(snapshot, fields=("p","T","vel.x"), xname="pos.x",
                      title_prefix="", out_png=None, show=False, figsize=(9, 9)):
    """
    Make vertically stacked plots of selected fields vs x.
    """
    x = snapshot[xname]
    fig, axes = plt.subplots(len(fields), 1, sharex=True, figsize=figsize)
    # Ensure axes is always iterable
    axes = np.atleast_1d(axes)

    for ax, f in zip(axes, fields):
        if f not in snapshot:
            ax.text(0.5, 0.5, f"'{f}' not found", ha="center", va="center", transform=ax.transAxes)
            continue
        ax.plot(x, snapshot[f], lw=2.0)
        ax.set_xlabel("x (m)")
        if f == "p":
            text = "(a)"
            y_label = "Pressure (Pa)"
        elif f == "T":
            text = "(b)"
            y_label = "Temperature (K)"
        elif f in ("vel.x", "u", "u_mag", "|u|"):
            text = "(c)"
            y_label = "Velocity (m/s)"
        ax.set_ylabel(y_label)
        ax.text(1, 1.02, text, transform=ax.transAxes, ha="right", va="bottom", fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)

    
    # if title_prefix:
    #     fig.suptitle(title_prefix, y=0.98)
    for ax in axes: ax.tick_params(axis='x', which='both', labelbottom=True)
    fig.tight_layout()

    if out_png:
        Path(out_png).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_png, dpi=800)
    if show:
        plt.show()
    plt.close(fig)


def write_csv_from_snapshot(path, snapshot, fields, xname="pos.x"):
    """
    Write a CSV with columns: x, field1, field2, ...
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data_cols = [snapshot[xname]] + [snapshot[f] for f in fields if f in snapshot]
    header = ["x"] + [f for f in fields if f in snapshot]
    arr = np.vstack(data_cols).T
    np.savetxt(path, arr, delimiter=",", header=",".join(header), comments="")


# ---------------------
# VTK / PyVista path
# ---------------------

def _require_pyvista():
    try:
        import pyvista as pv  # noqa: F401
    except Exception as e:
        raise RuntimeError("PyVista is required for --use-vtk or --pvtu usage but is not installed.") from e


def load_snapshot_from_pvtu(pvtu_path):
    """
    Read a single-time snapshot (.pvtu) and return a combined dataset.
    """
    _require_pyvista()
    import pyvista as pv
    ds = pv.read(str(pvtu_path))
    if isinstance(ds, pv.MultiBlock):
        ds = ds.combine()
    return ds


def load_snapshot_from_pvd_vtk(pvd_path, time_index=-1):
    """
    Read a .pvd time series with PyVista and return (dataset, time_value).
    """
    _require_pyvista()
    import pyvista as pv
    reader = pv.get_reader(str(pvd_path))
    times = reader.time_values
    if len(times) == 0:
        raise RuntimeError(f"No time values found in {pvd_path}.")
    if time_index < 0:
        time_index = len(times) + time_index
    if not (0 <= time_index < len(times)):
        raise IndexError(f"time_index out of range (0..{len(times)-1})")
    reader.set_active_time_value(times[time_index])
    ds = reader.read()
    if isinstance(ds, pv.MultiBlock):
        ds = ds.combine()
    return ds, float(times[time_index])


def to_point_data(ds):
    """
    Convert cell-centered arrays to point data for smooth sampling.
    """
    _require_pyvista()
    if ds.n_cells > 0 and ds.cell_data:
        ds = ds.cell_data_to_point_data(pass_cell_data=False)
    return ds


def sample_centerline(ds, npts=4000, axis="x"):
    """
    Sample along the geometric centerline. Returns a PyVista dataset with 'arc_length' and the fields.
    """
    _require_pyvista()
    import pyvista as pv
    xmin, xmax, ymin, ymax, zmin, zmax = ds.bounds
    xmid, ymid, zmid = 0.5*(xmin+xmax), 0.5*(ymin+ymax), 0.5*(zmin+zmax)
    if axis == "x":
        p0, p1 = (xmin, ymid, zmid), (xmax, ymid, zmid)
    elif axis == "y":
        p0, p1 = (xmid, ymin, zmid), (xmid, ymax, zmid)
    else:
        p0, p1 = (xmid, ymid, zmin), (xmid, ymid, zmax)
    sampled = ds.sample_over_line(p0, p1, npts)
    return sampled


def extract_arrays_from_sampled(sampled, var_names, compute_mag_alias=True):
    """
    Build a dict of numpy arrays from a PyVista sampled dataset.
    Supports 'vel.mag' alias that computes sqrt(vel.x^2+vel.y^2+vel.z^2).
    """
    out = {}
    out["pos.x"] = sampled["arc_length"]
    have = set(sampled.array_names)

    for name in var_names:
        if name in have:
            out[name] = np.asarray(sampled[name])
            continue
        # Aliases
        if compute_mag_alias and name in ("vel.mag", "u_mag", "|u|"):
            need = {"vel.x", "vel.y", "vel.z"}
            if need.issubset(have):
                ux = np.asarray(sampled["vel.x"])
                uy = np.asarray(sampled["vel.y"])
                uz = np.asarray(sampled["vel.z"])
                out[name] = np.sqrt(ux*ux + uy*uy + uz*uz)
            else:
                print(f"[warn] Cannot compute {name}; components missing.", file=sys.stderr)
        elif name == "u" and "vel.x" in have:
            out[name] = np.asarray(sampled["vel.x"])
        else:
            print(f"[warn] '{name}' not found in sampled arrays.", file=sys.stderr)
    return out


# ---------------
# CLI / main
# ---------------

def main():
    ap = argparse.ArgumentParser(description="Snapshot post-processor for VTU/PVD/PVTU data.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pvd", type=str, help="Path to .pvd (time series).")
    src.add_argument("--pvtu", type=str, help="Path to .pvtu (single snapshot).")

    ap.add_argument("--time-index", type=int, default=-1, help="Time index to load (for .pvd). -1 = last (default).")
    ap.add_argument("--vars", nargs="+", default=["p","T","vel.x"], help="Variables to plot over x.")
    ap.add_argument("--axis", type=str, default="x", choices=["x","y","z"], help="Axis for centerline sampling (VTK path).")
    ap.add_argument("--npts", type=int, default=4000, help="Number of sampling points along centerline (VTK path).")
    ap.add_argument("--use-vtk", action="store_true", help="Force VTK/PyVista reader for .pvd (instead of ASCII parser).")
    ap.add_argument("--outdir", type=str, default="./postproc", help="Output directory for figures/CSVs.")
    ap.add_argument("--basename", type=str, default=None, help="Override output basename (no extension).")
    ap.add_argument("--csv", action="store_true", help="Also write CSV of plotted data.")
    ap.add_argument("--show", action="store_true", help="Show figures interactively.")

    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Decide path
    if args.pvtu:
        # VTK path (single snapshot)
        ds = load_snapshot_from_pvtu(args.pvtu)
        ds = to_point_data(ds)
        sampled = sample_centerline(ds, npts=args.npts, axis=args.axis)
        snap = extract_arrays_from_sampled(sampled, args.vars)

        # Prepare names/paths
        base = args.basename or (Path(args.pvtu).stem)
        var_tok = _vars_token(args.vars)
        png_path = outdir / f"{base}__{var_tok}_stack.png"
        title = f"{base} (centerline {args.axis}) — vars: {_vars_str(args.vars)}"

        plot_stack_over_x(snap, fields=args.vars, xname="pos.x",
                          title_prefix=title, out_png=str(png_path), show=args.show)
        if args.csv:
            var_tok = _vars_token(args.vars)
            csv_path = outdir / f"{base}__{var_tok}.csv"
            write_csv_from_snapshot(str(csv_path), snap, args.vars, xname="pos.x")
        print(f"[ok] Wrote {png_path}")
        if args.csv:
            print(f"[ok] Wrote {csv_path}")
        return 0

    # .pvd path
    if args.use_vtk:
        # Robust VTK path for .pvd
        ds, t = load_snapshot_from_pvd_vtk(args.pvd, time_index=args.time_index)
        ds = to_point_data(ds)
        sampled = sample_centerline(ds, npts=args.npts, axis=args.axis)
        snap = extract_arrays_from_sampled(sampled, args.vars)
        base = args.basename or (f"{Path(args.pvd).stem}-t{args.time_index:04d}")
        var_tok = _vars_token(args.vars)
        png_path = outdir / f"{base}__{var_tok}_stack.png"
        # title = f"{Path(args.pvd).name} @ t={t:g} (centerline {args.axis}) — vars: {_vars_str(args.vars)}"
        plot_stack_over_x(snap, fields=args.vars, xname="pos.x",
                          title_prefix=title, out_png=str(png_path), show=args.show)
        if args.csv:
            var_tok = _vars_token(args.vars)
            csv_path = outdir / f"{base}__{var_tok}.csv"
            write_csv_from_snapshot(str(csv_path), snap, args.vars, xname="pos.x")
        print(f"[ok] Wrote {png_path}")
        if args.csv:
            print(f"[ok] Wrote {csv_path}")
        return 0
    else:
        # Fast ASCII path for .pvd (requires ASCII VTUs)
        # Try/except to give a clear hint to use --use-vtk if ASCII parsing fails.
        try:
            fields_needed = ["pos.x"] + args.vars
            snap, t = load_snapshot_from_pvd_ascii(args.pvd, time_index=args.time_index, fields=tuple(fields_needed))
        except Exception as e:
            print(f"[error] ASCII parse failed: {e}", file=sys.stderr)
            print("Tip: the VTU files may be binary/appended. Re-run with --use-vtk (requires PyVista).", file=sys.stderr)
            return 2

        base = args.basename or (f"{Path(args.pvd).stem}-t{args.time_index:04d}")
        var_tok = _vars_token(args.vars)
        png_path = outdir / f"{base}__{var_tok}_stack.png"
        title = f"{Path(args.pvd).name} @ t={t:g} (cell centroids) — vars: {_vars_str(args.vars)}"

        plot_stack_over_x(snap, fields=args.vars, xname="pos.x",
                          title_prefix=title, out_png=str(png_path), show=args.show)
        if args.csv:
            var_tok = _vars_token(args.vars)
            csv_path = outdir / f"{base}__{var_tok}.csv"
            write_csv_from_snapshot(str(csv_path), snap, args.vars, xname="pos.x")
        print(f"[ok] Wrote {png_path}")
        if args.csv:
            print(f"[ok] Wrote {csv_path}")
        return 0


if __name__ == "__main__":
    sys.exit(main())