
#!/usr/bin/env python3
"""
plot_history_pressure.py
------------------------
Parse one or more L1d history files (history-loc-####.data) and plot
**pressure vs time** for each on a single figure.

How it works
- Looks in DATA_DIR for files named history-loc-*.data.
- If HISTORY_IDS is provided, only those IDs are plotted (e.g., [0,1,2,3]).
- Otherwise, all matching files are plotted.
- Pressure is taken from column 5 (Pa) and displayed in MPa.
- Time is taken from column 1 (s) and displayed in ms.
- Handles "..." elisions by extracting numeric tokens only.

Outputs
- {OUTPUT_DIR}/history_pressure.png

Run
- Edit the CONFIG block, then:
    python3 plot_history_pressure.py
"""
# ================= CONFIG =================
CONFIG = {
    "DATA_DIR": "HYPULSE_SID_with_profile",                 # directory containing history-loc-*.data
    "OUTPUT_DIR": "postproc",        # where to save the plot
    "HISTORY_IDS": [0, 1, 2, 3, 4],     # set to None to include all found; or a list like [0,1,2,3]
    "TITLE": "Pressure vs Time at History Locations",
}

# ================ CODE ====================
import re
from pathlib import Path
from typing import List, Tuple
import numpy as np
import matplotlib.pyplot as plt

NUM_RE = re.compile(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?')

def extract_nums(line: str) -> List[float]:
    return [float(x) for x in NUM_RE.findall(line)]

def parse_history_series(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (t_ms, p_MPa) for one history-loc file.
    Assumes numeric columns in order: t, vel, L_bar, rho, p, T, u, a, ...
    """
    t_s, p_Pa = [], []
    with path.open("r") as fh:
        for line in fh:
            if not line or line.lstrip().startswith("#"):
                continue
            nums = extract_nums(line)
            if len(nums) < 5:
                continue
            t_s.append(nums[0])
            p_Pa.append(nums[4])
    t_ms = np.array(t_s, dtype=float) * 1e3
    p_MPa = np.array(p_Pa, dtype=float) * 1e-6
    return t_ms, p_MPa

def find_history_files(data_dir: Path, ids: List[int] | None) -> List[Path]:
    all_files = sorted(data_dir.glob("history-loc-*.data"))
    if ids is None:
        return all_files
    wanted = set(int(i) for i in ids)
    picked = []
    for p in all_files:
        m = re.search(r'history-loc-(\d+)\.data$', p.name)
        if m and int(m.group(1)) in wanted:
            picked.append(p)
    # sort by the id order given
    def file_id(path: Path) -> int:
        m = re.search(r'(\d+)', path.stem)
        return int(m.group(1)) if m else 0
    picked.sort(key=file_id)
    return picked

def main():
    cfg = CONFIG
    data_dir = Path(cfg["DATA_DIR"]).resolve()
    out_dir = Path(cfg["OUTPUT_DIR"]).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    files = find_history_files(data_dir, cfg.get("HISTORY_IDS", None))
    if not files:
        raise SystemExit(f"No history-loc-*.data files found in {data_dir}")

    plt.figure(figsize=(10,6))
    for p in files:
        t_ms, p_MPa = parse_history_series(p)
        label = p.stem  # e.g., history-loc-0000
        plt.plot(t_ms, p_MPa, label=label, linewidth=1.5)

    plt.xlabel("Time (ms)")
    plt.ylabel("Pressure (MPa)")
    plt.title(cfg.get("TITLE", "Pressure vs Time at History Locations"))
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    out_path = out_dir / "history_pressure.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[OK] Wrote {out_path}")

if __name__ == "__main__":
    main()
