# moc/plotting.py
import numpy as np
import matplotlib.pyplot as plt
from moc.numerics import cumtrapz_np

def plot_pressure_velocity(x, p, u, *, L_static_driver, x_contact=None, x_cplus_rightmost=None,
                           title="Driver section snapshot: Pressure & Velocity vs distance",
                           savepath=None, show=True):
    fig, (ax_p, ax_u) = plt.subplots(2,1,sharex=True,figsize=(10,8))
    ax_p.plot(x, p*1e6/1e6, label="Pressure")   # plotted in MPa
    ax_u.plot(x, u, color="orange", label="Velocity")
    ax_p.axvline(L_static_driver, color='red', ls='--', label='Static/Detonation Driver Interface')
    ax_u.axvline(L_static_driver, color='red', ls='--', label='Static/Detonation Driver Interface')
    if x_contact is not None:
        ax_p.axvline(x_contact, color='k', ls='--', label='Contact')
        ax_u.axvline(x_contact, color='k', ls='--', label='Contact')
    if x_cplus_rightmost is not None:
        ax_p.axvline(x_cplus_rightmost, color='g', ls=':', label='Right-most C+')
        ax_u.axvline(x_cplus_rightmost, color='g', ls=':', label='Right-most C+')
    ax_p.set_ylabel("Pressure (MPa)"); ax_u.set_ylabel("Velocity (m/s)"); ax_u.set_xlabel("Position x (m)")
    ax_p.grid(alpha=0.3); ax_u.grid(alpha=0.3)
    ax_p.legend(loc="best"); ax_u.legend(loc="best")
    fig.suptitle(title)
    fig.tight_layout(rect=(0,0,1,0.96))
    if savepath: fig.savefig(savepath, dpi=200, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

def plot_temperature_profile(
    x, T, *,
    L_static_driver,
    x_contact=None,
    x_cplus_rightmost=None,
    title="Driver section snapshot: Temperature vs distance",
    savepath=None,
    show=True,
):
    """
    Single-panel temperature profile along the driver.
    Draws the static/detonation interface (diaphragm), contact surface,
    and right-most C+ location if provided.

    Parameters
    ----------
    x : array  -> position [m] (0 at left end of static driver)
    T : array  -> temperature [K]
    L_static_driver : float -> x-location of the diaphragm
    x_contact : float or None -> contact location to plot (dashed black)
    x_cplus_rightmost : float or None -> right-most C+ location (dotted green)
    """
    import numpy as np
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(x, T, lw=2.0, color="C2", label="Temperature")

    # Diaphragm (static/detonation driver interface)
    ax.axvline(float(L_static_driver), color="C3", ls="--", lw=1.6,
               label="Static/Detonation Driver Interface")

    # Contact
    if x_contact is not None:
        ax.axvline(float(x_contact), color="k", ls="--", lw=1.6, label="Contact")

    # Right-most C+
    if x_cplus_rightmost is not None:
        ax.axvline(float(x_cplus_rightmost), color="C2", ls=(0, (4, 2)), lw=1.6,
                   label="Right-most C+")

    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Temperature (K)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")

    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_xt_diagram(*, L_static_driver, t_end, a4, a4_star_He, u_star,
                    t_hist, uC_hist, t_lead, x_lead,
                    point4=None, catchup=None, tail_diag=None,
                    savepath=None, show=True):

    # incident fan slopes (centered frame)
    t_hit  = float(L_static_driver / a4)
    s_head = -float(a4)
    s_tail = float(u_star - a4_star_He)

    # contact trajectory
    x_c_hist = cumtrapz_np(uC_hist, t_hist, initial=0.0)

    # time span for head (always straight to wall-hit)
    t_h_line = np.linspace(0.0, t_hit, 300)
    x_head   = s_head * t_h_line

    # time at which the *tail* hits the wall (if tracked)
    if tail_diag is not None and "hit_wall" in tail_diag:
        hit_wall, t_wall = tail_diag["hit_wall"]
        t_tail_end = float(t_wall) if (hit_wall and t_wall is not None) else float(t_end)
    else:
        t_tail_end = float(t_end)

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.set_title("x–t diagram (centered frame)")
    ax.axvline(-L_static_driver, color='k', lw=1.2, label="End wall")
    ax.axvline(0.0,              color='k', lw=1.0, ls='--', label="Diaphragm")

    # --- Incident C- head (straight) ---
    ax.plot(x_head, t_h_line, 'C1-', lw=1.6, label="Incident C⁻ head")

    # --- Incident C- tail (piecewise: simple then non-simple) ---
    drew_tail = False
    if tail_diag is not None and tail_diag.get("t", None) is not None and tail_diag.get("t4", None) is not None:
        # Piece 1: simple (0 → t4)
        t4 = float(tail_diag["t4"]); x4 = float(tail_diag["x4"])
        t_pre  = np.linspace(0.0, min(t4, t_tail_end), 200)
        x_pre  = s_tail * t_pre
        ax.plot(x_pre, t_pre, 'C1-', lw=1.6, label="Incident C⁻ tail")

        # Piece 2: non-simple (t4 → t_tail_end) using the tracked curve
        t_tail = np.asarray(tail_diag["t"], dtype=float)
        x_tail = np.asarray(tail_diag["x"], dtype=float)
        m = (t_tail >= t4 - 1e-12) & (t_tail <= t_tail_end + 1e-12)
        if np.any(m):
            ax.plot(x_tail[m], t_tail[m], 'C1-', lw=1.6)
            drew_tail = True

        # mark Point 4 (entry into pocket)
        ax.plot([x4], [t4], 'C1o', ms=5)
        ax.annotate("Point 4", (x4, t4), xytext=(6, -6),
                    textcoords="offset points", color='C1')

        # optional wall marker
        if tail_diag.get("hit_wall", (False, None))[0] and tail_diag["hit_wall"][1] is not None:
            ax.plot([-L_static_driver], [float(tail_diag['hit_wall'][1])], 'ko', ms=5)
    if not drew_tail:
        # fallback: straight guide to end
        t_tail_line = np.linspace(0.0, t_tail_end, 300)
        ax.plot(s_tail * t_tail_line, t_tail_line, 'C1-', lw=1.6, label="Incident C⁻ tail")

    # --- Contact ---
    ax.plot(x_c_hist, t_hist, 'C0-', lw=2.0, label="Contact")

    # --- Leading reflected C+ (as you had it) ---
    mask = (t_lead >= t_hit - 1e-12)
    if np.any(mask):
        tL = np.asarray(t_lead)[mask]; xL = np.asarray(x_lead)[mask]
        drew = False
        if point4 and point4[0] and (point4[1] is not None):
            t4p, x4p = float(point4[1]), float(point4[2])
            if (t4p >= tL[0]) and (t4p <= tL[-1]):
                k4 = np.searchsorted(tL, t4p, side='right')
                if k4 > 1:
                    ax.plot(xL[:k4], tL[:k4], 'C3--', lw=2.2, label="Reflected C⁺ (non-simple)")
                    drew = True
                ax.plot(xL[max(k4-1, 0):], tL[max(k4-1, 0):], 'C3-', lw=2.2, label="Reflected C⁺ (simple)")
                ax.plot([x4p], [t4p], 'C3o'); ax.annotate("Point 4", (x4p, t4p), xytext=(6, -6),
                                                          textcoords="offset points", color='C3')
                drew = True
        if not drew:
            ax.plot(xL, tL, 'C3--', lw=2.2, label="Leading reflected C⁺")
        xmax = max(float(x_c_hist[-1]), float(np.max(xL)))
    else:
        xmax = float(x_c_hist[-1])

    # Arrival marker (optional)
    if catchup and (catchup[0] is not None):
        ax.plot([catchup[1]], [catchup[0]], 'C2*', ms=10)
        ax.annotate("Front hits contact", (catchup[1], catchup[0]),
                    xytext=(6, 8), textcoords="offset points", color="C2")

    ax.set_xlim(-L_static_driver*1.05, xmax*1.05 + 0.05*L_static_driver)
    ax.set_ylim(0.0, 1.05 * max(float(t_end), float(t_tail_end)))
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=9)

    if savepath: fig.savefig(savepath, dpi=200, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)


def plot_reflected_cplus_diagnostics(lead_diag, point4=None, t_on=None,
                                     savepath="cplus_diagnostics.png", show=True):
    import numpy as np, matplotlib.pyplot as plt
    t  = lead_diag["t"]
    if t.size == 0:
        print("No post-hit diagnostics to plot."); return
    Jm, Phi, cplus, x = lead_diag["Jm"], lead_diag["Phi"], lead_diag["cplus"], lead_diag["x"]
    t_hit = float(lead_diag.get("t_hit", t[0]))
    dxdt = np.gradient(x, t, edge_order=2) if t.size >= 3 else np.full_like(t, np.nan)
    to_ms = 1e3

    fig, ax = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)

    # -- shade non-simple window (from t_on to Point 4)
    if t_on is not None:
        ax[0].axvspan(t_on*to_ms, (point4[1]*to_ms if (point4 and point4[0]) else t[-1]*to_ms),
                      color="0.9", zorder=0, label="non-simple (front)")

    ax[0].plot(t*to_ms, Jm, lw=2.0, label=r"$J^- = u - \frac{2a}{\gamma-1}$")
    ax[0].plot(t*to_ms, Phi, lw=1.8, ls="--", label=r"$\Phi = \frac{2a}{\gamma-1}$")
    if point4 and point4[0] and (point4[1] is not None):
        t4 = point4[1]
        ax[0].axvline(t4*to_ms, color="C3", ls=":", lw=1.7)
        ax[0].annotate("Point 4", (t4*to_ms, np.interp(t4, t, Jm)),
                       xytext=(6, -12), textcoords="offset points", color="C3")
    ax[0].axvline(t_hit*to_ms, color="k", ls="--", lw=1.2, alpha=0.6, label=r"$t_{\rm hit}$")
    ax[0].set_ylabel("Invariants / integral"); ax[0].grid(alpha=0.25); ax[0].legend(loc="best")

    ax[1].plot(t*to_ms, cplus, lw=2.1, label=r"$c^+ = u+a$ (local)")
    ax[1].plot(t*to_ms, dxdt,  lw=1.6, ls="--", label=r"$dx/dt$ (tracked)")
    if point4 and point4[0] and (point4[1] is not None):
        ax[1].axvline(point4[1]*to_ms, color="C3", ls=":", lw=1.7)
    if t_on is not None:
        ax[1].axvspan(t_on*to_ms, (point4[1]*to_ms if (point4 and point4[0]) else t[-1]*to_ms),
                      color="0.9", zorder=0)
    ax[1].axvline(t_hit*to_ms, color="k", ls="--", lw=1.2, alpha=0.6, label=r"$t_{\rm hit}$")
    ax[1].set_xlabel("Time (ms)"); ax[1].set_ylabel("Speed (m/s)")
    ax[1].grid(alpha=0.25); ax[1].legend(loc="best")

    fig.suptitle("Diagnostics along the leading reflected $C^+$")
    fig.tight_layout(); 
    if savepath: plt.savefig(savepath, dpi=180, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

def plot_front_nonsimple_zoom(
    *,
    L_static_driver,
    lead_diag,          # xt['lead_diag'] from snapshot()
    point4,             # xt['point4']  = (found4, t4, x4)
    a4,                 # helium initial sound speed
    savepath=None,
    show=True,
):
    """
    Three-panel figure zoomed on the non-simple pocket traversed by the
    leading reflected C+. Panels:
      1) x–t trajectory (actual vs simple a4 line).
      2) front speed c+ along the actual path vs a4.
      3) residual Δx(t) = x_actual(t) - x_simple(t).

    The window spans from t_hit to Point 4 (or to the last available sample if
    Point 4 is not yet reached).
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # unpack diagnostics from the He marcher
    t_hit = float(lead_diag.get("t_hit", 0.0))
    tL = np.asarray(lead_diag.get("t", []), dtype=float)
    xL = np.asarray(lead_diag.get("x", []), dtype=float)
    uL = np.asarray(lead_diag.get("u", []), dtype=float)
    aL = np.asarray(lead_diag.get("a", []), dtype=float)
    if "cplus" in lead_diag:
        cL = np.asarray(lead_diag["cplus"], dtype=float)
    else:
        cL = uL + aL

    found4, t4, x4 = point4 if point4 is not None else (False, None, None)
    if not (tL.size and xL.size):
        raise ValueError("plot_front_nonsimple_zoom: no leading-front history available.")

    # window: from t_hit to point 4 (or last available)
    t0 = max(t_hit, tL[0])
    if found4 and (t4 is not None):
        t1 = float(t4); x4 = float(x4)
    else:
        t1 = float(tL[-1]); x4 = float(xL[-1])

    mask = (tL >= t0 - 1e-12) & (tL <= t1 + 1e-12)
    t_seg = tL[mask]; x_seg = xL[mask]; c_seg = cL[mask]

    # "simple reflection" reference: straight line from the wall with slope a4
    x_wall = -float(L_static_driver)
    x_simple_seg = x_wall + float(a4) * (t_seg - float(t_hit))

    # residual Δx(t)
    dx_seg = x_seg - x_simple_seg
    rms = np.sqrt(np.mean(dx_seg**2)) if dx_seg.size else 0.0
    dmax = float(np.max(np.abs(dx_seg))) if dx_seg.size else 0.0

    # ---- figure (3 rows, 1 column) ----
    fig, axes = plt.subplots(3, 1, figsize=(8.6, 9.2), sharex=False)
    ax1, ax2, ax3 = axes

    # Panel 1: trajectory
    ax1.plot(x_seg, t_seg, color='C3', lw=2.2, label='Reflected C⁺ (non-simple)')
    ax1.plot(x_simple_seg, t_seg, 'k--', lw=1.8, label='If simple: c⁺ = a₄')
    ax1.plot([x_seg[0]], [t_seg[0]], 'ko', ms=4)
    if found4 and (t4 is not None):
        ax1.plot([x4], [t4], 'C3o', ms=6)
        ax1.annotate("Point 4", (x4, t4), xytext=(6, -8),
                     textcoords="offset points", color='C3')
    ax1.set_ylabel("t (s)")
    ax1.set_title("Leading C⁺ through the non-simple region")
    ax1.grid(alpha=0.3); ax1.legend(loc="best")

    # Panel 2: speed along the path vs x
    ax2.plot(x_seg, c_seg, color='C0', lw=2.0, label='c⁺(x) = u + a (tracked)')
    ax2.hlines(float(a4), xmin=float(np.min(x_seg)), xmax=float(np.max(x_seg)),
               colors='k', linestyles='--', label='a₄ (simple ref.)')
    ax2.set_ylabel("Speed (m/s)")
    ax2.set_title("Front speed along path")
    ax2.grid(alpha=0.3); ax2.legend(loc="best")

    # Panel 3: residual Δx(t)
    ax3.plot(t_seg, dx_seg, color='C2', lw=2.0, label='Δx(t) = x_actual - x_simple')
    ax3.axhline(0.0, color='k', lw=1.0)
    ax3.set_xlabel("t (s)")
    ax3.set_ylabel("Δx (m)")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="best")
    ax3.annotate(f"RMS = {rms:.3e} m\n|Δx|max = {dmax:.3e} m",
                 xy=(0.02, 0.95), xycoords="axes fraction",
                 va="top", ha="left", fontsize=9,
                 bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

def plot_trailing_tail_nonsimple_zoom(
    *,
    L_static_driver,
    tail_diag,           # new dict returned by helium_moc_snapshot_dynamic
    u_star, a4_star,     # plateau u*, a4*  (for the simple reference speed)
    savepath=None,
    show=True,
):
    """
    Three-panel figure for the trailing C- after it *enters* the non-simple pocket.
      1) x–t trajectory (actual) vs a straight reference from Point 4 with slope c_ref = u* - a4*.
      2) along-path speed c-(x) = u - a vs constant reference c_ref.
      3) residual Δx(t) = x_actual(t) - x_simple(t).
    Window: from t4 (entry) to the earlier of 'hit_wall' or the last available sample.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # unpack
    t_tail = np.asarray(tail_diag.get("t", []), dtype=float)
    x_tail = np.asarray(tail_diag.get("x", []), dtype=float)
    c_minus = np.asarray(tail_diag.get("cminus", []), dtype=float)
    t4 = tail_diag.get("t4", None)
    x4 = tail_diag.get("x4", None)
    hit_wall, t_wall = tail_diag.get("hit_wall", (False, None))

    if (t_tail.size == 0) or (t4 is None) or (x4 is None):
        raise ValueError("No trailing C- history / no Point 4 available for plotting.")

    # time window: from t4 to min(t_wall, last sample)
    t0 = float(t4)
    t1 = float(min(t_tail[-1], t_wall)) if (hit_wall and t_wall is not None) else float(t_tail[-1])
    mask = (t_tail >= t0 - 1e-12) & (t_tail <= t1 + 1e-12)
    t_seg = t_tail[mask]; x_seg = x_tail[mask]; c_seg = c_minus[mask]

    # straight "simple" reference from Point 4 with slope c_ref = u* - a4*
    c_ref = float(u_star - a4_star)
    x_simple = float(x4) + c_ref * (t_seg - float(t4))

    # residual
    dx = x_seg - x_simple
    rms = float(np.sqrt(np.mean(dx**2))) if dx.size else 0.0
    dmax = float(np.max(np.abs(dx))) if dx.size else 0.0

    # --- figure ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(8.6, 9.2))

    # 1) trajectory
    ax1.plot(x_seg, t_seg, color='C3', lw=2.2, label='Trailing C⁻ (non-simple)')
    ax1.plot(x_simple, t_seg, 'k--', lw=1.6, label='Simple ref: c⁻ = u* − a₄*')
    ax1.plot([x4], [t4], 'C3o', ms=6)
    ax1.annotate("Point 4 (entry)", (x4, t4), xytext=(6, -8),
                 textcoords="offset points", color='C3')
    if hit_wall and (t_wall is not None):
        ax1.plot([-L_static_driver], [t_wall], 'ko', ms=5)
        ax1.annotate("Wall hit", (-L_static_driver, t_wall),
                     xytext=(6, 8), textcoords="offset points")
    ax1.set_ylabel("t (s)")
    ax1.set_title("Trailing C⁻ through the non-simple region")
    ax1.grid(alpha=0.3); ax1.legend(loc="best")

    # 2) speed vs x
    ax2.plot(x_seg, c_seg, color='C0', lw=2.0, label='c⁻(x) = u − a (tracked)')
    ax2.hlines(c_ref, xmin=float(np.min(x_seg)), xmax=float(np.max(x_seg)),
               colors='k', linestyles='--', label='u* − a₄* (ref)')
    ax2.set_ylabel("Speed (m/s)")
    ax2.set_title("Along-path characteristic speed")
    ax2.grid(alpha=0.3); ax2.legend(loc="best")

    # 3) residual Δx(t)
    ax3.plot(t_seg, dx, color='C2', lw=2.0, label='Δx(t) = x_actual − x_simple')
    ax3.axhline(0.0, color='k', lw=1.0)
    ax3.set_xlabel("t (s)")
    ax3.set_ylabel("Δx (m)")
    ax3.grid(alpha=0.3); ax3.legend(loc="best")
    ax3.annotate(f"RMS = {rms:.3e} m\n|Δx|max = {dmax:.3e} m",
                 xy=(0.02, 0.95), xycoords="axes fraction",
                 va="top", ha="left", fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.7'))

    fig.tight_layout()
    if savepath: fig.savefig(savepath, dpi=200, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)