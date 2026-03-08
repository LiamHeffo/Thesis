
#!/usr/bin/env python3
"""
l1dpp_io.py
-----------
I/O helpers for L1d post-processing:
- parse history files
- locate and load history location map
- choose a suitable driven slug file for grid-based P2/P1
"""
from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple
import csv
import re
import numpy as np

NUM_RE = re.compile(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?')

def extract_nums(line: str) -> List[float]:
    return [float(x) for x in NUM_RE.findall(line)]

def find_history_files(data_dir: Path) -> List[Path]:
    return sorted(data_dir.glob("history-loc-*.data"))

def parse_history_series_extra(path: Path):
    """
    Return (t_s, p_Pa, vel_mps, T_K, a_mps) for one history-loc file.
    Columns expected (by index): 0:t [s], 4:p [Pa], 1:vel [m/s], 5:T [K], 7:a [m/s]
    """
    t, p, vel, T, a = [], [], [], [], []
    with path.open("r") as fh:
        for line in fh:
            if not line or line.lstrip().startswith("#"):
                continue
            nums = extract_nums(line)
            if len(nums) < 8:
                continue
            t.append(nums[0]); vel.append(nums[1]); p.append(nums[4]); T.append(nums[5]); a.append(nums[7])
    import numpy as np
    return (np.array(t, float), np.array(p, float), np.array(vel, float),
            np.array(T, float), np.array(a, float))

def _count_tindx_blocks(path: Path) -> int:
    try:
        with path.open("r") as fh:
            return sum(1 for line in fh if line.startswith("# tindx"))
    except Exception:
        return 0

def choose_driven_slug_file(data_dir: Path, configured: str | Path) -> Path | None:
    """
    Choose a slug file to compute grid-based P2/P1 speeds.
    Preference:
      1) The configured path (absolute or relative to DATA_DIR), if it exists and has >1 tindx blocks.
      2) Among all slug-*-cells.data under DATA_DIR, pick the one with the *most* tindx blocks.
      3) Fall back to the configured path even if it has only 1 block.
    """
    configured = Path(configured)
    fallback = None
    if configured.is_file():
        if _count_tindx_blocks(configured) > 1:
            return configured
        fallback = configured
    else:
        c2 = (data_dir / configured)
        if c2.is_file():
            if _count_tindx_blocks(c2) > 1:
                return c2
            fallback = c2

    best = None; best_n = -1
    for p in sorted(data_dir.glob("slug-*-cells.data")):
        n = _count_tindx_blocks(p)
        if n > best_n:
            best, best_n = p, n
    if best is not None and best_n > 1:
        return best
    return fallback

def load_history_map(config: dict, ids_found: List[int], base_dir: Path | None = None) -> Dict[int, float]:
    """
    Resolve history location x-positions (metres).
    Priority:
      1) CONFIG["HISTORY_MAP"] if non-empty.
      2) CSV 'HISTORY_MAP_CSV' searched at:
           • CWD
           • CWD / HISTORY_MAP_DIR
           • DATA_DIR
           • DATA_DIR / HISTORY_MAP_DIR
      3) Uniform lattice X0 + i*DX (only if user did NOT provide dict/CSV).
    """
    hm = dict(config.get("HISTORY_MAP", {})) if "HISTORY_MAP" in config else {}
    if hm:
        print(f"[info] Using HISTORY_MAP dict with {len(hm)} entries.")
        return hm

    csv_name = str(config.get("HISTORY_MAP_CSV", "") or "").strip()
    if csv_name:
        dir_hint = str(config.get("HISTORY_MAP_DIR", "") or "").strip()
        candidates = []
        csv_path = Path(csv_name)
        if csv_path.is_absolute():
            candidates.append(csv_path)
        else:
            if dir_hint:
                candidates.append(Path(dir_hint) / csv_name)
            candidates.append(Path(csv_name))
            if base_dir:
                if dir_hint:
                    candidates.append(base_dir / dir_hint / csv_name)
                candidates.append(base_dir / csv_name)

        picked = next((p for p in candidates if p.is_file()), None)
        if picked is None:
            msg = ["HISTORY_MAP_CSV not found in any candidate location:"]
            msg += [f"  - {c}" for c in candidates]
            raise FileNotFoundError("\n".join(msg))

        rows: Dict[int, float] = {}
        with picked.open("r", newline="") as fh:
            rd = csv.reader(fh)
            for row in rd:
                if not row:
                    continue
                k = row[0].strip().lower()
                if k in ("id", "index", "#"):
                    continue
                try:
                    i = int(float(row[0])); x = float(row[1])
                except Exception:
                    continue
                rows[i] = x
        if not rows:
            raise ValueError(f"No id,x rows parsed from HISTORY_MAP_CSV='{picked}'.")
        print(f"[info] Loaded {len(rows)} history x-positions from {picked}")
        return rows

    x0 = float(config.get("X0", 0.0))
    dx = float(config.get("DX", 1.0))
    print(f"[warn] Using uniform lattice for history x: X0={x0}, DX={dx}")
    return {i: x0 + i * dx for i in ids_found}
