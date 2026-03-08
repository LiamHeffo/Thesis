
#!/usr/bin/env python3
"""
l1dpp_shock.py
--------------
Core algorithms for shock arrival and speed:
- arrival detection (multiplier/slope)
- baseline P1, early P2 peak
- P2/P1 -> Us (ideal or SDToolbox/Cantera equilibrium)
- shock speeds from slug grid across tindx
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Tuple
import numpy as np
import re
import l1dpp_io as io

# Optional heavy deps
try:
    import cantera as ct
    from sdtoolbox.postshock import PostShock_eq
    HAVE_SDTOOLBOX = True
except Exception:
    HAVE_SDTOOLBOX = False

def moving_average(x: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window == 1: return x.copy()
    pad = window // 2
    xpad = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(window)/window
    y = np.convolve(xpad, kernel, mode="same")
    return y[pad:-pad]

def arrival_by_multiplier(t_ms: np.ndarray,
                          p_MPa: np.ndarray,
                          factor: float,
                          *,
                          smooth: bool = True,
                          sustain_ms: float | None = 0.02,
                          baseline_frac: float = 0.10,
                          baseline_stat: str = "median") -> float:
    p = p_MPa
    if smooth:
        win = max(5, int(0.005 * len(p_MPa)))
        p = moving_average(p_MPa, win)

    n0 = max(1, int(baseline_frac * len(p)))
    base_slice = p[:n0]
    if baseline_stat == "median":
        P0 = float(np.nanmedian(base_slice))
    elif baseline_stat == "mean":
        P0 = float(np.nanmean(base_slice))
    else:
        P0 = float(np.nanmin(base_slice))
    thr = factor * P0

    idxs = np.nonzero(p >= thr)[0]
    if len(idxs) == 0:
        return float("nan")
    j = int(idxs[0])

    if sustain_ms is not None and sustain_ms > 0 and j < len(t_ms) - 1:
        target_t = t_ms[j] + sustain_ms
        j2 = j
        while j2 < len(t_ms) and t_ms[j2] < target_t:
            if p[j2] < 0.9 * thr:
                mask = np.nonzero(p[j2 + 1:] >= thr)[0]
                if len(mask) == 0: break
                j = j2 + 1 + int(mask[0])
                target_t = t_ms[j] + sustain_ms
            j2 += 1

    if j > 0:
        p1, p2 = float(p[j - 1]), float(p[j])
        t1, t2 = float(t_ms[j - 1]), float(t_ms[j])
        if p2 > p1:
            frac = (thr - p1) / (p2 - p1)
            return t1 + frac * (t2 - t1)
    return float(t_ms[j])

def estimate_arrival_time_ms(t_ms: np.ndarray, p_MPa: np.ndarray) -> float:
    t_ms = np.asarray(t_ms, dtype=float); p_MPa = np.asarray(p_MPa, dtype=float)
    if t_ms.ndim != 1 or p_MPa.ndim != 1 or t_ms.size != p_MPa.size:
        return float("nan")
    finite = np.isfinite(t_ms) & np.isfinite(p_MPa)
    if finite.sum() < 5: return float("nan")
    t_ms = t_ms[finite]; p_MPa = p_MPa[finite]
    dt = np.diff(t_ms); keep = np.r_[True, dt > 0]; t_ms = t_ms[keep]; p_MPa = p_MPa[keep]
    n = t_ms.size; 
    if n < 5: return float("nan")

    win = max(5, int(0.005*n))
    pad = win // 2
    if win > 1:
        xpad = np.pad(p_MPa, (pad, pad), mode="edge")
        kernel = np.ones(win, dtype=float) / win
        p_s = np.convolve(xpad, kernel, mode="same")[pad:-pad]
    else:
        p_s = p_MPa.copy()

    t_s = t_ms * 1e-3
    try: dpdt = np.gradient(p_s, t_s)
    except Exception: dpdt = np.gradient(p_s)

    k = max(5, int(0.1*n))
    base = dpdt[:k]; base = base[np.isfinite(base)]
    if base.size == 0: return float("nan")
    mu  = float(np.mean(base)); sd = float(np.std(base, ddof=1)) if base.size > 2 else float(np.std(base))
    thr = mu + 5.0*sd if (np.isfinite(sd) and sd > 0.0) else float(np.nanpercentile(base, 99.0))

    idx = np.where(dpdt > thr)[0]
    if idx.size: i_arr = int(idx[0])
    else:
        finite_dp = np.where(np.isfinite(dpdt), dpdt, -np.inf); i_arr = int(np.argmax(finite_dp))
    i_arr = max(1, min(i_arr, n-2))

    p_lo = float(np.nanmedian(p_s[:k]))
    tail = p_s[max(i_arr, k):]
    p_hi = float(np.nanpercentile(tail, 95.0)) if tail.size >= 5 else float(np.nanmax(p_s))
    mid  = 0.5*(p_lo + p_hi)

    i0 = max(1, i_arr - max(5, int(0.02*n))); i1 = min(n-2, i_arr + max(5, int(0.02*n)))
    for j in range(i0, i1+1):
        a, b = float(p_s[j-1]), float(p_s[j])
        if np.isfinite(a) and np.isfinite(b) and (a <= mid < b):
            t1, t2 = float(t_ms[j-1]), float(t_ms[j])
            if b == a: return float(t2)
            frac = (mid - a) / (b - a)
            return float(t1 + frac*(t2 - t1))
    return float(t_ms[i_arr])

def estimate_p1_p2(t_ms: np.ndarray, p_MPa: np.ndarray, t_arr_ms: float,
                   *, baseline_frac: float, baseline_stat: str,
                   post_guard_ms: float, post_window_ms: float, smooth_frac: float) -> Tuple[float, float]:
    if len(p_MPa) == 0 or not np.isfinite(t_arr_ms):
        return float("nan"), float("nan")
    n = len(p_MPa); n0 = max(1, int(baseline_frac * n))
    base = p_MPa[:n0]
    if baseline_stat == "median": P1 = float(np.nanmedian(base))
    elif baseline_stat == "mean": P1 = float(np.nanmean(base))
    else: P1 = float(np.nanmin(base))

    t_start = t_arr_ms + post_guard_ms; t_end = t_arr_ms + post_window_ms
    t_ms = np.asarray(t_ms, float); p = np.asarray(p_MPa, float)
    if not (np.isfinite(t_start) and np.isfinite(t_end) and t_end > t_start):
        return float(P1), float("nan")

    i0 = int(np.searchsorted(t_ms, t_start, side="left"))
    i1 = int(np.searchsorted(t_ms, t_end, side="right"))
    i0 = max(1, min(i0, n-2)); i1 = max(i0+1, min(i1, n))
    p_seg = p[i0:i1]; t_seg = t_ms[i0:i1]
    if p_seg.size < 3: return float(P1), float("nan")

    win = max(3, int(smooth_frac * p_seg.size)); 
    if win % 2 == 0: win += 1
    if win > 1:
        kernel = np.ones(win) / win; p_s = np.convolve(p_seg, kernel, mode="same")
    else: p_s = p_seg.copy()

    dp = np.gradient(p_s, t_seg*1e-3)
    jmax = None
    for j in range(1, len(dp)):
        if dp[j-1] > 0 and dp[j] <= 0: jmax = j; break
    P2 = float(p_seg[jmax]) if jmax is not None else float(np.nanmax(p_seg))
    return float(P1), float(P2)

def us_from_pjump(P1_Pa: float, P2_Pa: float, *, method: str = "ideal",
                  gamma: float = 1.4, T1_K: float = 300.0, a1_hint: float | None = None,
                  comp: str = "O2:1 N2:3.76", mech: str = "airNASA9noions.cti",
                  R_air: float = 287.0) -> float:
    if not (P2_Pa > P1_Pa > 0.0) or not (np.isfinite(P1_Pa) and np.isfinite(P2_Pa)):
        return float("nan")
    if a1_hint is None or not np.isfinite(a1_hint):
        a1_hint = float(np.sqrt(max(gamma*R_air*T1_K, 1e-12)))

    method = (method or "ideal").lower()
    if method.startswith("equil") and HAVE_SDTOOLBOX:
        try:
            # ideal-based initial guess
            r = P2_Pa / P1_Pa
            M1_sq = ((gamma + 1.0) * r + (gamma - 1.0)) / (2.0 * gamma)
            U0 = float(np.sqrt(max(M1_sq, 1.01)) * a1_hint)
            U1 = max(U0*1.1, U0 + 10.0)
            gas1 = ct.Solution(mech); gas1.TPX = T1_K, P1_Pa, comp
            def f(U):
                try:
                    g2 = PostShock_eq(U, P1_Pa, T1_K, comp, mech)
                    return float(g2.P - P2_Pa)
                except Exception:
                    return np.nan
            f0 = f(U0); f1 = f(U1)
            if not np.isfinite(f0): f0 = 0.0
            if not np.isfinite(f1): f1 = f0*0.5 if f0 != 0 else 1.0
            U = U1
            for _ in range(50):
                denom = (f1 - f0)
                if denom == 0: U = U1 + 1.0
                else: U = U1 - f1 * (U1 - U0) / denom
                U = float(max(50.0, min(U, 12000.0)))
                f2 = f(U)
                if np.isfinite(f2) and abs(f2) <= 1e-3*P2_Pa: return U
                U0, f0, U1, f1 = U1, f1, U, f2 if np.isfinite(f2) else f1
        except Exception:
            pass
    # ideal fallback
    r = P2_Pa / P1_Pa
    M1_sq = ((gamma + 1.0) * r + (gamma - 1.0)) / (2.0 * gamma)
    if not np.isfinite(M1_sq) or M1_sq <= 1.0: return float("nan")
    return float(np.sqrt(M1_sq) * a1_hint)

def _map_header_indices(header_line: str) -> dict:
    cols = [c.strip().strip(",") for c in header_line[1:].split() if c != "#"]
    return {name: i for i, name in enumerate(cols)}

def compute_shock_speeds_from_slug(slug_path: Path, *, gamma: float = 1.4, method: str = "ideal",
                                   comp: str = "O2:1 N2:3.76", mech: str = "airNASA9noions.cti",
                                   R_air: float = 287.0) -> 'np.ndarray':
    """
    For each '# tindx' block in the slug file, find the largest adjacent pressure jump,
    take upstream (lower-pressure) cell's (P1, T1, a1) and compute U_s from P2/P1.
    Returns structured array with fields ('tindx','x_m','Us_mps').
    """
    header_idx = None
    rows = []
    with slug_path.open("r") as fh:
        current_t = None
        x_list, p_list, a_list, T_list = [], [], [], []
        for raw in fh:
            line = raw.strip()
            if not line: continue
            if line.startswith("#") and ("xmid" in line and "p" in line and "a" in line):
                header_idx = _map_header_indices(line); continue
            if line.startswith("# tindx"):
                if current_t is not None and x_list:
                    x = np.asarray(x_list,float); p = np.asarray(p_list,float); a = np.asarray(a_list,float); T = np.asarray(T_list,float)
                    order = np.argsort(x); x, p, a, T = x[order], p[order], a[order], T[order]
                    r = np.maximum(p[1:],p[:-1]) / np.maximum(1e-12, np.minimum(p[1:],p[:-1]))
                    if r.size:
                        i_max = int(np.argmax(r))
                        if r[i_max] > 1.2:
                            if p[i_max] < p[i_max+1]: i_pre, i_post = i_max, i_max+1
                            else: i_pre, i_post = i_max+1, i_max
                            P1, P2 = float(p[i_pre]), float(p[i_post])
                            a1 = float(a[i_pre]); T1 = float(T[i_pre]) if np.isfinite(T[i_pre]) else 300.0
                            Us = us_from_pjump(P1, P2, method=method, gamma=gamma, T1_K=T1, a1_hint=a1, comp=comp, mech=mech, R_air=R_air)
                            x_mid = 0.5*(float(x[i_pre]) + float(x[i_post]))
                            rows.append((int(current_t), x_mid, Us))
                import re as _re
                m = _re.search(r'tindx\s+(\d+)', line); current_t = int(m.group(1)) if m else None
                x_list, p_list, a_list, T_list = [], [], [], []
                continue
            if line.startswith("# end"):
                if current_t is not None and x_list:
                    x = np.asarray(x_list,float); p = np.asarray(p_list,float); a = np.asarray(a_list,float); T = np.asarray(T_list,float)
                    order = np.argsort(x); x, p, a, T = x[order], p[order], a[order], T[order]
                    r = np.maximum(p[1:],p[:-1]) / np.maximum(1e-12, np.minimum(p[1:],p[:-1]))
                    if r.size:
                        i_max = int(np.argmax(r))
                        if r[i_max] > 1.2:
                            if p[i_max] < p[i_max+1]: i_pre, i_post = i_max, i_max+1
                            else: i_pre, i_post = i_max+1, i_max
                            P1, P2 = float(p[i_pre]), float(p[i_post])
                            a1 = float(a[i_pre]); T1 = float(T[i_pre]) if np.isfinite(T[i_pre]) else 300.0
                            Us = us_from_pjump(P1, P2, method=method, gamma=gamma, T1_K=T1, a1_hint=a1, comp=comp, mech=mech, R_air=R_air)
                            x_mid = 0.5*(float(x[i_pre]) + float(x[i_post]))
                            rows.append((int(current_t), x_mid, Us))
                current_t = None; continue
            if line.startswith("#"):
                continue
            nums = io.extract_nums(line)
            if len(nums) < 9: continue
            xmid = nums[0]; pval = nums[5]; Tval = nums[6] if len(nums) > 6 else np.nan; aval = nums[8]
            if header_idx:
                def at(name, default):
                    i = header_idx.get(name, None)
                    return nums[i] if (i is not None and i < len(nums)) else default
                xmid = at("xmid", xmid); pval = at("p", pval); Tval = at("T", Tval); aval = at("a", aval)
            x_list.append(xmid); p_list.append(pval); a_list.append(aval); T_list.append(Tval)

    if not rows:
        return np.empty((0,), dtype=[('tindx', int), ('x_m', float), ('Us_mps', float)])
    arr = np.array(rows, dtype=[('tindx', int), ('x_m', float), ('Us_mps', float)])
    arr.sort(order='x_m')
    return arr
