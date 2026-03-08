from pathlib import Path
import re

def _extract_nums(s: str):
    return [float(x) for x in re.findall(r'[+\-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+\-]?\d+)?', s)]

def read_third_row_last_col(csv_path: Path) -> float:
    numeric_rows = []
    with csv_path.open('r') as fh:
        for line in fh:
            nums = _extract_nums(line)
            if nums:
                numeric_rows.append(nums)
            if len(numeric_rows) >= 3:
                # we can keep reading, but we already have what we need
                pass
    if len(numeric_rows) < 3:
        raise RuntimeError(f"{csv_path} must contain at least 3 numeric rows.")
    third = numeric_rows[2]            # 0-based: the 3rd numeric row
    return float(third[-1])            # last numeric entry in that row


