# moc/numerics.py
import numpy as np

def cumtrapz_np(y, x, *, initial=None):
    """
    Cumulative trapezoid integral of y(x) using NumPy only.
    Returns array of same length as x. If 'initial' is given, it's
    used as the first element; otherwise the integral starts at 0.
    """
    y = np.asarray(y); x = np.asarray(x)
    if y.size != x.size:
        raise ValueError("cumtrapz_np: x and y must have same length")
    dx = np.diff(x)
    avg = 0.5*(y[:-1] + y[1:])
    acc = np.concatenate(([0.0], np.cumsum(dx*avg)))
    if initial is None:
        return acc
    out = acc.copy(); out[0] = float(initial); return out
