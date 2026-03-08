# moc/plotting.py
import numpy as np
import matplotlib.pyplot as plt
from moc.numerics import cumtrapz_np

def plot_pressure_velocity(x, p, u, *, L_static_driver, x_contact=None, x_cplus_rightmost=None,
                           title="Driver section snapshot: Pressure & Velocity vs distance",
                           savepath=None, show=True, shot_title=None):
    fig, (ax_p, ax_u) = plt.subplots(2,1,sharex=True,figsize=(10,8))
    ax_p.plot(x, p/1e6, label="Pressure")   # plotted in MPa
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
    title = f"{title} -- {shot_title}" if shot_title else title
    fig.suptitle(title)
    fig.tight_layout(rect=(0,0,1,0.96))
    if savepath: fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

def plot_temperature_profile(
    x, T, *,
    L_static_driver,
    x_contact=None,
    x_cplus_rightmost=None,
    title="Driver section snapshot: Temperature vs distance",
    savepath=None,
    show=True, shot_title=None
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
    title = f"{title} -- {shot_title}" if shot_title else title
    # ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend(loc="best")

    if savepath:
        fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_xt_diagram(*, L_static_driver, t_end, a4, a4_star_He, u_star,
                    t_hist, uC_hist, t_lead, x_lead,
                    point4=None, catchup=None, tail_diag=None,
                    savepath=None, show=True, shot_title=None):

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
    # ax.set_title(f"x–t diagram (centered frame) -- {shot_title}" if shot_title else "x–t diagram (centered frame)")
    ax.axvline(-L_static_driver, color='k', lw=1.2, label="End wall")
    ax.axvline(0.0,              color='k', lw=1.0, ls='--', label="Diaphragm")

    # --- Incident C- head (straight) ---
    ax.plot(x_head, t_h_line*1e3, 'C1-', lw=1.6)

    # --- Incident C- tail (piecewise: simple then non-simple) ---
    drew_tail = False
    if tail_diag is not None and tail_diag.get("t", None) is not None and tail_diag.get("t4", None) is not None:
        # Piece 1: simple (0 → t4)
        t4 = float(tail_diag["t4"]); x4 = float(tail_diag["x4"])
        t_pre  = np.linspace(0.0, min(t4, t_tail_end), 200)
        x_pre  = s_tail * t_pre
        ax.plot(x_pre, t_pre*1e3, 'C1-', lw=1.6, label="C⁻ Characteristic")

        # Piece 2: non-simple (t4 → t_tail_end) using the tracked curve
        t_tail = np.asarray(tail_diag["t"], dtype=float)
        x_tail = np.asarray(tail_diag["x"], dtype=float)
        m = (t_tail >= t4 - 1e-12) & (t_tail <= t_tail_end + 1e-12)
        if np.any(m):
            ax.plot(x_tail[m], t_tail[m]*1e3, 'C1-', lw=1.6)
            drew_tail = True

        # mark Point 4 (entry into pocket)
        ax.plot([x4], [t4*1e3], 'C1o', ms=5)
        ax.annotate("Point 4", (x4, t4*1e3), xytext=(6, -6),
                    textcoords="offset points", color='C1')

        # optional wall marker
        if tail_diag.get("hit_wall", (False, None))[0] and tail_diag["hit_wall"][1] is not None:
            ax.plot([-L_static_driver], [float(tail_diag['hit_wall'][1])*1e3], 'ko', ms=5)
    if not drew_tail:
        # fallback: straight guide to end
        t_tail_line = np.linspace(0.0, t_tail_end, 300)
        ax.plot(s_tail * t_tail_line, t_tail_line*1e3, 'C1-', lw=1.6, label="C⁻ Characteristic")

    # --- Contact ---
    ax.plot(x_c_hist, t_hist*1e3, 'C0-', lw=2.0, label="Contact")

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
                    ax.plot(xL[:k4], tL[:k4]*1e3, 'C3--', lw=2.2, label="Reflected C⁺ (non-simple)")
                    drew = True
                ax.plot(xL[max(k4-1, 0):], tL[max(k4-1, 0):]*1e3, 'C3-', lw=2.2, label="Reflected C⁺ (simple)")
                ax.plot([x4p], [t4p*1e3], 'C3o'); ax.annotate("Point 4", (x4p, t4p*1e3), xytext=(6, -6),
                                                          textcoords="offset points", color='C3')
                drew = True
        if not drew:
            ax.plot(xL, tL*1e3, 'C3--', lw=2.2, label="Leading reflected C⁺")
        xmax = max(float(x_c_hist[-1]), float(np.max(xL)))
    else:
        xmax = float(x_c_hist[-1])

    # Arrival marker (optional)
    if catchup and (catchup[0] is not None):
        ax.plot([catchup[1]], [catchup[0]*1e3], 'C2*', ms=10)
        ax.annotate("Front hits contact", (catchup[1], catchup[0]*1e3),
                    xytext=(6, 8), textcoords="offset points", color="C2")

    ax.set_xlim(-L_static_driver*1.05, xmax*1.05 + 0.05*L_static_driver)
    ax.set_ylim(0.0, 1.05 * max(float(t_end)*1e3, float(t_tail_end)*1e3))
    ax.set_xlabel("Position x (m)"); ax.set_ylabel("Time t (ms)")
    ax.grid(alpha=0.25); ax.legend(loc="best", fontsize=9)

    if savepath: fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)


def plot_reflected_cplus_diagnostics(lead_diag, point4=None, t_on=None,
                                     savepath="cplus_diagnostics.png", show=True, shot_title=None):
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
    ax[0].set_title("(a)")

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
    ax[1].set_title("(b)")

    # fig.suptitle("Diagnostics along the leading reflected $C^+$ " + (f" -- {shot_title}" if shot_title else ""))
    fig.tight_layout(); 
    if savepath: plt.savefig(savepath, dpi=800, bbox_inches="tight")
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
    shot_title=None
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
    ax1.plot(x_seg, t_seg*1e3, color='C3', lw=2.2, label='Reflected C⁺ (non-simple)')
    ax1.plot(x_simple_seg, t_seg*1e3, 'k--', lw=1.8, label='If simple: c⁺ = a₄')
    ax1.plot([x_seg[0]], [t_seg[0]*1e3], 'ko', ms=4)
    if found4 and (t4 is not None):
        ax1.plot([x4], [t4*1e3], 'C3o', ms=6)
        ax1.annotate("Point 4", (x4, t4*1e3), xytext=(6, -8),
                     textcoords="offset points", color='C3')
    ax1.set_ylabel("t (ms)")
    ax1.set_xlabel("Position x (m)")
    ax1.set_title("(a) Leading C⁺ through the non-simple region")
    ax1.grid(alpha=0.3); ax1.legend(loc="best")

    # Panel 2: speed along the path vs x
    ax2.plot(x_seg, c_seg, color='C0', lw=2.0, label='c⁺(x) = u + a (tracked)')
    ax2.hlines(float(a4), xmin=float(np.min(x_seg)), xmax=float(np.max(x_seg)),
               colors='k', linestyles='--', label='a₄ (simple ref.)')
    ax2.set_ylabel("Speed (m/s)")
    ax2.set_xlabel("Position x (m)")
    ax2.set_title("(b) Front speed along path")
    ax2.grid(alpha=0.3); ax2.legend(loc="best")

    # Panel 3: residual Δx(t)
    ax3.plot(t_seg*1e3, dx_seg, color='C2', lw=2.0, label='Δx(t) = x_actual - x_simple')
    ax3.axhline(0.0, color='k', lw=1.0)
    ax3.set_xlabel("t (ms)")
    ax3.set_ylabel("Δx (m)")
    ax3.grid(alpha=0.3)
    ax3.legend(loc="best")
    # ax3.annotate(f"RMS = {rms:.3e} m\n|Δx|max = {dmax:.3e} m",
    #              xy=(0.95, 0.95), xycoords="axes fraction",
    #              va="top", ha="right", fontsize=9,
    #              bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7"))
    ax3.set_title(f"(c) Residual from simple-ref. line")

    fig.tight_layout()
    if savepath:
        fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

def plot_trailing_tail_nonsimple_zoom(
    *,
    L_static_driver,
    tail_diag,           # new dict returned by helium_moc_snapshot_dynamic
    u_star, a4_star,     # plateau u*, a4*  (for the simple reference speed)
    savepath=None,
    show=True, shot_title=None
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
    ax1.plot(x_seg, t_seg*1e3, color='C3', lw=2.2, label='Trailing C⁻ (non-simple)')
    ax1.plot(x_simple, t_seg*1e3, 'k--', lw=1.6, label='Simple ref: c⁻ = u* − a₄*')
    ax1.plot([x4], [t4*1e3], 'C3o', ms=6)
    ax1.annotate("Point 4 (entry)", (x4, t4*1e3), xytext=(6, -8),
                 textcoords="offset points", color='C3')
    if hit_wall and (t_wall is not None):
        ax1.plot([-L_static_driver], [t_wall*1e3], 'ko', ms=5)
        ax1.annotate("Wall hit", (-L_static_driver, t_wall),
                     xytext=(6, 8), textcoords="offset points")
    ax1.set_ylabel("t (ms)")
    ax1.set_xlabel("Position x (m)")
    ax1.set_title("(d) Trailing C⁻ through the non-simple region")
    ax1.grid(alpha=0.3); ax1.legend(loc="best")

    # 2) speed vs x
    ax2.plot(x_seg, c_seg, color='C0', lw=2.0, label='c⁻(x) = u − a (tracked)')
    ax2.hlines(c_ref, xmin=float(np.min(x_seg)), xmax=float(np.max(x_seg)),
               colors='k', linestyles='--', label='u* − a₄* (ref)')
    ax2.set_ylabel("Speed (m/s)")
    ax2.set_xlabel("Position x (m)")
    ax2.set_title("(e) Along-path characteristic speed")
    ax2.grid(alpha=0.3); ax2.legend(loc="best")

    # 3) residual Δx(t)
    ax3.plot(t_seg*1e3, dx, color='C2', lw=2.0, label='Δx(t) = x_actual − x_simple')
    ax3.axhline(0.0, color='k', lw=1.0)
    ax3.set_xlabel("t (ms)")
    ax3.set_ylabel("Δx (m)")
    ax3.grid(alpha=0.3); ax3.legend(loc="best")
    # ax3.annotate(f"RMS = {rms:.3e} m\n|Δx|max = {dmax:.3e} m",
    #              xy=(0.95, 0.95), xycoords="axes fraction",
    #              va="top", ha="right", fontsize=9,
    #              bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='0.7'))
    ax3.set_title("(f) Residual from simple-ref. line.")

    fig.tight_layout()
    if savepath: fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)

def plot_xt_regions_demarcation(
    *,
    L_static_driver,
    t_end,
    a4, a4_star_He, u_star,
    t_hist, uC_hist,
    t_lead, x_lead,
    point4=None,
    tail_diag=None,

    # NEW:
    U_wave=None,           # CJ or shock speed (required for full products domain)
    a_star=None,           # products plateau sound speed
    s_head_prod=None,      # products Taylor-fan head speed (u+a at fan head)

    savepath=None,
    show=True,
    shot_title=None
):
    # ---------- small helpers ----------

    def _intersections_time(t_a, x_a, t_b, x_b, *, tol=1e-12):
        """
        Return intersection times between two x(t) curves, linearized on a merged grid.
        Also detects exact/endpoint coincidences within 'tol'.
        """
        t_a = np.asarray(t_a, float); x_a = np.asarray(x_a, float)
        t_b = np.asarray(t_b, float); x_b = np.asarray(x_b, float)
        tg = np.unique(np.concatenate([t_a, t_b])); tg.sort()

        xa = np.interp(tg, t_a, x_a, left=x_a[0], right=x_a[-1])
        xb = np.interp(tg, t_b, x_b, left=x_b[0], right=x_b[-1])
        s  = xa - xb

        out = []

        # exact/near-exact coincidences at grid points
        k_eq = np.where(np.abs(s) <= tol)[0]
        if k_eq.size:
            out.extend(tg[k_eq].tolist())

        # sign-change crossings between grid points
        k_chg = np.where(np.signbit(s[:-1]) != np.signbit(s[1:]))[0]
        for i in k_chg:
            t0, t1 = tg[i], tg[i+1]; s0, s1 = s[i], s[i+1]
            if np.abs(s1 - s0) > tol:
                out.append(t0 - s0 * (t1 - t0) / (s1 - s0))
            else:
                out.append(0.5 * (t0 + t1))  # nearly parallel over [t0,t1]

          # ensure numeric dtype even when empty
        out = np.array(sorted(out), dtype=float)
        return out
    
    def _fill_between_in_time(ax, t, x_left, x_right, **kwargs):
        """
        Fill for time-param curves x_left(t) .. x_right(t).
        Accepts scalars or arrays for x_left/x_right and splits into contiguous
        segments where x_right > x_left.
        """
        t = np.asarray(t, dtype=float)

        xl = np.asarray(x_left, dtype=float)
        xr = np.asarray(x_right, dtype=float)

        # broadcast scalars / 0-D arrays to the time grid
        if xl.ndim == 0:
            xl = np.full_like(t, float(xl))
        if xr.ndim == 0:
            xr = np.full_like(t, float(xr))

        # sanity guard on lengths
        if xl.shape != t.shape:
            xl = np.interp(t, t, xl) if xl.size == t.size else np.resize(xl, t.shape)
        if xr.shape != t.shape:
            xr = np.interp(t, t, xr) if xr.size == t.size else np.resize(xr, t.shape)

        good = np.isfinite(xl) & np.isfinite(xr) & (xr > xl + 1e-12)
        if not np.any(good):
            return

        idx = np.flatnonzero(good)
        # split into contiguous runs
        cuts = np.where(np.diff(idx) > 1)[0]
        starts = np.r_[0, cuts + 1]
        ends   = np.r_[cuts, len(idx) - 1]

        for s, e in zip(starts, ends):
            sl = slice(idx[s], idx[e] + 1)
            xs = np.concatenate([xr[sl], xl[sl][::-1]])
            ts = np.concatenate([t[sl],  t[sl][::-1]])
            ax.fill(xs, ts * 1e3, **kwargs)

    def _tail_curve_piecewise(tq, s_tail, t4_front, tt_trk, xx_trk):
        """
        Return x_tail(t) where:
        - for t < t4_front: simple tail  x = s_tail * t
        - for t >= t4_front and tracking exists: use tracked (tt_trk, xx_trk)
        """
        tq = np.asarray(tq, float)
        x = s_tail * tq  # simple
        if tt_trk.size:
            x_trk = np.interp(tq, tt_trk, xx_trk, left=np.nan, right=np.nan)
            use_trk = tq >= (float(t4_front) - 1e-12)
            x[use_trk] = x_trk[use_trk]
        return x


    # ---------- kinematics & boundaries ----------
    L = float(L_static_driver)
    t0 = 0.0
    t_end = float(t_end)

    t_hit  = float(L / a4)               # incident head hits wall
    s_head = -float(a4)                  # x_head = s_head * t
    s_tail = float(u_star - a4_star_He)  # x_tail_simple = s_tail * t

    # contact trajectory x_c(t)
    t_hist = np.asarray(t_hist, float)
    uC_hist = np.asarray(uC_hist, float)
    x_contact = cumtrapz_np(uC_hist, t_hist, initial=0.0)

    # simple incident C- head
    t_head = np.linspace(t0, t_hit, 300)
    x_head = s_head * t_head

  # reflected C+ (non-simple) samples; DO NOT drop pre-hit points
    tL_all = np.asarray(t_lead, float)
    xL_all = np.asarray(x_lead, float)
    if tL_all.size and np.any(np.diff(tL_all) < 0):
        order = np.argsort(tL_all)
        tL_all = tL_all[order]; xL_all = xL_all[order]

    if point4 and point4[0] and (point4[1] is not None):
        t4_front = float(point4[1]); x4_front = float(point4[2])
        mask_to_p4 = (tL_all <= t4_front + 1e-12)
        tL_cap, xL_cap = tL_all[mask_to_p4], xL_all[mask_to_p4]   # dashed up to Point 4
    else:
        t4_front = (tL_all[-1] if tL_all.size else t_hit)
        x4_front = (xL_all[-1] if tL_all.size else -L)
        tL_cap, xL_cap = tL_all, xL_all


    # optional tracked (non-simple) tail after simple portion
    tt_trk = np.array([], float); xx_trk = np.array([], float)
    if tail_diag is not None and tail_diag.get("t", None) is not None:
        tt_trk = np.asarray(tail_diag["t"], float)
        xx_trk = np.asarray(tail_diag["x"], float)

    # ---- Products-side rays (from the diaphragm at x=0) ----
    # These describe the *baseline* products structure before any reflected C+ arrives:
    #   x = (u_star) t         : plateau left edge (contact if uC is still u*)
    #   x = (u_star+a_star) t  : Taylor-fan tail
    #   x = (s_head_prod) t    : Taylor-fan head (== tail in shock mode)
    #   x = (U_wave) t         : CJ/shock front
    if (U_wave is None) or (a_star is None):
        raise ValueError("plot_xt_regions_demarcation: U_wave and a_star are required to draw products-side regions.")
    s_tail_prod = float(u_star + a_star)
    s_head_prod = float(s_head_prod) if (s_head_prod is not None) else s_tail_prod  # shock mode: no fan

    t_all = np.linspace(0.0, t_end, 600)
    x_cj   = U_wave * t_all
    x_fanT = s_tail_prod * t_all
    x_fanH = s_head_prod * t_all
    x_uplt = u_star * t_all  # straight u*-ray from diaphragm (reference)


    # ---------- figure ----------
    fig, ax = plt.subplots(figsize=(15, 5.6))

    ax.axvline(-L, color="k", lw=1.2, label="End wall")
    ax.axvline(0.0, color="k", lw=1.0, ls="--", label="Diaphragm")

    # plot lines for context
    ax.plot(x_contact, t_hist*1e3, "C0-", lw=2.0, label="Contact")
    ax.plot(x_head,    t_head*1e3, "C1-", lw=1.6)

    #--- Incident C⁻ tail: simple up to Point 4, then tracked (non-simple) ---
    # simple segment (t ∈ [0, min(t4_front, t_end)])
    t_simple_end = min(float(t4_front), float(t_end))
    if t_simple_end > t0 + 1e-12:
        t_tail_simple = np.linspace(t0, t_simple_end, 400)
        x_tail_simple = s_tail * t_tail_simple
        ax.plot(x_tail_simple, t_tail_simple*1e3, "C1-", lw=1.6, alpha=0.95,
                label="C⁻ Characteristics - Primary Rarefaction")

    # non-simple tracked segment (t ≥ t4_front)
    if tt_trk.size:
        mask_trk = (tt_trk >= float(t4_front) - 1e-12) & (tt_trk <= float(t_end) + 1e-12)
        if np.any(mask_trk):
            ax.plot(xx_trk[mask_trk], tt_trk[mask_trk]*1e3, "C1-.", lw=1.8)
    

    # ---- Reflected C⁺ plotting (keep visible regardless of fills) ----
    if tL_cap.size:
        ax.plot(xL_cap, tL_cap*1e3, "C3--", lw=2.0)

    if tL_all.size and point4 and point4[0] and (point4[1] is not None):
        mask_after = (tL_all >= t4_front - 1e-12)
        if np.any(mask_after):
            ax.plot(xL_all[mask_after], tL_all[mask_after]*1e3, "C3-", lw=2.0,
                    label="Reflected C⁺ Characteristics - Primary Rarefaction")
        ax.plot([x4_front], [t4_front*1e3], "C3o", ms=5)
        ax.annotate("Point 4", (x4_front, t4_front*1e3), xytext=(6, -8),
                    textcoords="offset points", color="C3")


    # ---------- SIMPLE REGION (botttom-left) ----------
    # Fill where: x_upper = dashed; x_lower = max(head, tail); and clip against the non-simple right boundary.

    x_prof = xL_cap if tL_cap.size else np.array([], float)
    y_prof = tL_cap*1e3 if tL_cap.size else np.array([], float)

    A = (xL_cap[0], tL_cap[0])
    B = (xL_cap[-1], tL_cap[-1])

    apex = (0, 0)  # (x, t)

    poly_x = np.concatenate([x_prof, [apex[0]]])
    poly_y = np.concatenate([y_prof, [apex[1]]])
    plt.fill(poly_x, poly_y, facecolor='C2', edgecolor='k', alpha=0.12, linewidth=1.5, label="Simple region")

    # ---------- SIMPLE REGION (top-right) ----------

    x_prof = xx_trk[mask_trk]
    y_prof = tt_trk[mask_trk]*1e3

    A = (x_prof[-1], y_prof[-1])
    B = (x4_front, t4_front*1e3)

    apex = (xL_all[mask_after][-1], t_end*1e3)  # (x, t)

    poly_x = np.concatenate([x_prof, [apex[0]]])
    poly_y = np.concatenate([y_prof, [apex[1]]])
    plt.fill(poly_x, poly_y, facecolor='C2', edgecolor='k', alpha=0.12, linewidth=1.5)

       # ---------- PRODUCTS-SIDE REGIONS ----------
    # Use the *actual* contact trajectory on the left boundary of the plateau,
    # capped against the fan tail and the CJ front.
    # Plateau (products): from contact x_c(t) to min(fan tail, CJ)
    # x_contact_full = np.interp(t_all, t_hist, x_contact)  # x_contact is the cumtrapz of uC_hist
    # x_right_plat = np.minimum(x_fanT, x_cj)
    # _fill_between_in_time(ax, t_all, x_contact_full, x_right_plat,
    #                       color="C0", alpha=0.10, label="products: constant (plateau)")

    # Taylor fan (detonation mode): between fan tail and min(fan head, CJ)
    if s_head_prod > s_tail_prod + 1e-12:
        x_right_fan = np.minimum(x_fanH, x_cj)
        _fill_between_in_time(ax, t_all, x_fanT, x_right_fan,
                              color="C2", alpha=0.12)

    # Detonation / shock block: between fan head (or tail in shock mode) and CJ/shock
    _fill_between_in_time(ax, t_all,
                          (x_fanH if s_head_prod > s_tail_prod + 1e-12 else x_fanT),
                          x_cj, color="C5", alpha=0.10)

    # ---------- NON-SIMPLE (left pocket) ----------
    # Right boundary is min(tail, dashed) up to Point 4; then the tail alone to tail∩wall.

    # base time grids
    tt_ns = np.linspace(t_hit, t_end, 900)
    # piecewise tail: simple before P4, tracked after
    x_tail_ns = _tail_curve_piecewise(tt_ns, s_tail, t4_front, tt_trk, xx_trk)

    # tail ∩ wall (time when s_tail * t = -L)
    t_tail_wall = _intersections_time(
        tt_ns, x_tail_ns, np.array([0.0, t_end]), np.array([-L, -L])
    )
    t_tail_wall = float(t_tail_wall[0]) if t_tail_wall.size else t_end

    # region A: t in [t_hit, min(Point 4, tail∩wall, last dashed up to P4)]
    tA_right = min(float(t4_front), float(t_tail_wall),
                float(tL_cap[-1]) if tL_cap.size else float(t4_front))
    maskA = (tt_ns >= t_hit - 1e-12) & (tt_ns <= tA_right + 1e-12)

    x_dash_ns = np.interp(tt_ns, tL_cap, xL_cap) if tL_cap.size else np.full_like(tt_ns, np.nan)
    rightA = np.minimum(x_tail_ns, x_dash_ns)

    _fill_between_in_time(ax, tt_ns[maskA], -L, rightA[maskA], color="C3", alpha=0.12, label="Non-simple region")

    # region B: t in [max(Point 4, t_hit), min(t_end, tail∩wall)]
    tB_left  = max(float(t4_front), float(t_hit))
    tB_right = min(float(t_end), float(t_tail_wall))
    maskB = (tt_ns >= tB_left - 1e-12) & (tt_ns <= tB_right + 1e-12)

    _fill_between_in_time(ax, tt_ns[maskB], -L, x_tail_ns[maskB], color="C3", alpha=0.12)

    # ---------- region annotations ----------
    def _place_label(ax, x, t_ms, text):
        ax.text(x, t_ms, text, ha="center", va="center", fontsize=10,
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.75))

    # SIMPLE label: between dashed C+ (x_dash) and the right-most orange bound max(head, tail)
    if tL_cap.size:
        t_sm_left  = float(t_hit)
        t_sm_right = float(min(t4_front, t_end))
        if t_sm_right > t_sm_left + 1e-12:
            t_sm_mid = 0.5*(t_sm_left + t_sm_right)
            x_head_mid = np.interp(t_sm_mid, t_head, x_head)
            x_tail_mid = s_tail * t_sm_mid
            x_dash_mid = np.interp(t_sm_mid, tL_cap, xL_cap)
            x_left_sm  = max(x_head_mid, x_tail_mid)
            x_mid_sm   = 0.5*(x_left_sm + x_dash_mid)
            _place_label(ax, x_mid_sm, t_sm_mid*1e3-0.8, "simple")

    # NON-SIMPLE label: left pocket (wall to min(tail, dashed) up to P4, then wall↔tail)
    #   pick a representative time in the red region
    tt_ns_lbl = np.linspace(max(t_hit, 1e-12), min(t_end, t4_front if t4_front>t_hit else t_end), 5)
    if tt_ns_lbl.size:
        t_ns_mid = float(tt_ns_lbl[len(tt_ns_lbl)//2])
        # piecewise tail (simple before P4, tracked after)
        x_tail_mid = _tail_curve_piecewise(np.array([t_ns_mid]), s_tail, t4_front, tt_trk, xx_trk)[0]
        x_dash_mid = np.interp(t_ns_mid, tL_cap, xL_cap) if tL_cap.size else np.nan
        # right boundary of red pocket at this time:
        x_right_ns = min(x_tail_mid, x_dash_mid) if np.isfinite(x_dash_mid) and (t_ns_mid <= t4_front + 1e-12) else x_tail_mid
        x_mid_ns = 0.5*(-L + x_right_ns)
        _place_label(ax, x_mid_ns+0.1, t_ns_mid*1e3+0.5, "non-simple")

    # CONSTANT label: wedge bounded by wall and C- head (up to t_hit)
    if t_hit > 1e-9:
        t_c_mid  = 0.45*float(t_hit)
        x_head_c = np.interp(t_c_mid, t_head, x_head)
        x_mid_c  = 0.5*(-L + x_head_c)
        _place_label(ax, x_mid_c, t_c_mid*1e3, "constant")


        # Guide rays on products side
    ax.plot(x_fanT, t_all*1e3, color="green", ls="-", lw=1.6, label="TR - C⁻ Tail")
    if s_head_prod > s_tail_prod + 1e-12:
        ax.plot(x_fanH, t_all*1e3, color="C7", ls="-.", lw=1.2)
    ax.plot(x_cj,   t_all*1e3, color="purple", ls="-", lw=1.6, label="Detonation Wave")

    # ---------- axes, legend ----------
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels, loc="best", fontsize=9)

    xmax = max(
        float(np.max(x_contact)),
        float(np.max(x_head)),
        float(np.max(s_tail * np.array([t0, t_end]))),
        float(np.max(xL_all)) if tL_all.size else -L,
        float(np.max(x_cj)),                      # NEW
    )

    ax.set_xlim(-L*1.05, xmax*1.05 + 0.05*L)
    ax.set_ylim(0.0, 1.05 * max(float(t_end)*1e3, float(t_head[-1])*1e3, float(t_hist[-1])*1e3))
    ax.set_xlabel("Position x (m)")
    ax.set_ylabel("Time t (ms)")
    ax.grid(alpha=0.25)

    if savepath:
        fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

def plot_pressure_with_xt(
    x, P, *,
    L_static_driver,
    xt,                          # dict returned by snapshot_profile_over_driver(...)[6]
    x_contact=None,
    x_cplus_rightmost=None,
    title="Pressure snapshot (top) + x–t diagram (bottom)",
    savepath=None,
    show=True,
    shot_title=None,
):
    """
    Two-panel figure sharing the same horizontal x-axis:
        Top:  Pressure profile (MPa) at the snapshot time t = xt['t_end'].
        Bottom: x–t diagram of the whole driver (He + products), drawn on the same x-axis.

    Parameters
    ----------
    x, P : arrays
        Spatial grid (0 at the left end wall) and pressure [Pa] returned by snapshot_profile_over_driver().
    L_static_driver : float
        Length of the static driver (m). Used to shift xt-geometry from the centered frame.
    xt : dict
        The 'xt_info' dict from snapshot_profile_over_driver(...) (keys: 't_end','a4','a4_star_He','u_star',
        't_hist','uC_hist','t_lead','x_lead','point4','tail_diag','U_wave','a_star','s_head_prod', ...).
    x_contact, x_cplus_rightmost : float or None
        Optional vertical markers (already in the plotting frame with x >= 0).
    """
    import numpy as np
    import matplotlib.pyplot as plt
    from moc.numerics import cumtrapz_np

    # --- small helper: interpolate x(t) at a given time on a monotone grid ---
    def _x_at_time(t_arr, x_arr, t_val):
        """Linear interpolate x(t) at t_val. If t_val is out of bounds, clip to nearest end."""
        t_arr = np.asarray(t_arr, float); x_arr = np.asarray(x_arr, float)
        if t_arr.size == 0:
            return None
        if t_val <= t_arr[0]:
            return float(x_arr[0])
        if t_val >= t_arr[-1]:
            return float(x_arr[-1])
        i = np.searchsorted(t_arr, t_val) - 1
        i = max(0, min(i, t_arr.size - 2))
        t0, t1 = t_arr[i], t_arr[i+1]
        x0, x1 = x_arr[i], x_arr[i+1]
        w = (t_val - t0) / max(t1 - t0, 1e-300)
        return float(x0 + w*(x1 - x0))

    # --- unpack xt info ---
    t_end         = float(xt["t_end"])
    a4            = float(xt["a4"])
    a4_star_He    = float(xt["a4_star_He"])
    u_star        = float(xt["u_star"])
    t_hist        = np.asarray(xt["t_hist"], float)
    uC_hist       = np.asarray(xt["uC_hist"], float)
    t_lead        = np.asarray(xt["t_lead"], float)
    x_lead        = np.asarray(xt["x_lead"], float)
    point4        = xt.get("point4", (False, None, None))
    tail_diag     = xt.get("tail_diag", None)

    # products-side helpers (for CJ/shock & Taylor fan)
    U_wave        = float(xt["U_wave"])         # CJ or shock speed
    a_star        = float(xt["a_star"])         # products plateau a*
    s_head_prod   = float(xt["s_head_prod"])    # products fan head; == tail in non-fan (shock-only) mode
    s_tail_prod   = u_star + a_star

    # --- geometry in centered frame (diaphragm at x=0, wall at x=-L) ---
    L = float(L_static_driver)
    t_hit  = L / a4
    s_head = -a4
    s_tail = (u_star - a4_star_He)

    # contact trajectory (centered), then shift by +L for plotting frame
    x_c_hist_centered = cumtrapz_np(uC_hist, t_hist, initial=0.0)
    x_c_hist = x_c_hist_centered + L

    # incident C- head (centered), shift to plotting frame
    t_h = np.linspace(0.0, min(t_hit, t_end), 300)
    x_head = s_head * t_h + L

    # incident C- tail: straight simple piece up to Point 4; tracked thereafter if available
    found4, t4, x4 = point4 if point4 else (False, None, None)
    # tail simple (pre-P4 or if no P4)
    t_tail_simple_end = min(t4 if (found4 and t4 is not None) else t_end, t_end)
    t_tail_simple = np.linspace(0.0, t_tail_simple_end, 400)
    x_tail_simple = (s_tail * t_tail_simple) + L

    # tail tracked (non-simple), if provided
    tt_trk = np.asarray(tail_diag.get("t", []), float) if (tail_diag and "t" in tail_diag) else np.array([], float)
    xx_trk = np.asarray(tail_diag.get("x", []), float) if (tail_diag and "x" in tail_diag) else np.array([], float)
    if tt_trk.size:
        m_trk = (tt_trk >= (t4 if (found4 and t4 is not None) else 0.0) - 1e-12) & (tt_trk <= t_end + 1e-12)
        tt_trk = tt_trk[m_trk]; xx_trk = xx_trk[m_trk] + L

    # reflected C+ (centered -> shifted)
    tL_all = t_lead
    xL_all = x_lead + L
    tL_cap, xL_cap = tL_all, xL_all
    if found4 and (t4 is not None):
        mask_to_p4 = (tL_all <= t4 + 1e-12)
        tL_cap, xL_cap = tL_all[mask_to_p4], xL_all[mask_to_p4]

    # products-side rays (from diaphragm at x=L in plotting frame)
    t_all = np.linspace(0.0, t_end, 600)
    x_cj   = L + U_wave * t_all
    x_fanT = L + s_tail_prod * t_all
    x_fanH = L + s_head_prod * t_all

    # ---------------- figure ----------------
    fig, (ax_p, ax_xt) = plt.subplots(
        2, 1, figsize=(14, 8.2), sharex=True,
        gridspec_kw={"height_ratios": [1.0, 1.25]}
    )

    # ===== Top: Pressure profile =====
    ax_p.plot(x, P/1e6, lw=2.0, label="Pressure", color='black')
    # End wall at x=0; diaphragm at x=L
    ax_p.axvline(0.0, color='k', lw=1.2)
    # ax_p.axvline(L,   color='k', lw=1.0, ls='--', label='Diaphragm')

    if x_contact is not None:
        ax_p.axvline(float(x_contact), color='C0', ls='--', lw=1.2, alpha=0.8, label='Contact')
    if x_cplus_rightmost is not None:
        ax_p.axvline(float(x_cplus_rightmost), color='red', ls='--', lw=1.4, label='Right-most C+')
    # --- NEW: verticals at trailing edges (snapshot time) ---
    # Taylor rarefaction trailing edge (products tail)
    x_te_taylor = L + s_tail_prod * t_end
    ax_p.axvline(x_te_taylor, color='green', ls='--', lw=1.6, label='Taylor tail @ t')

    # Non-simple C- tail trailing edge (prefer tracked; fallback to simple)
    x_te_cminus = None
    if tt_trk.size:
        x_te_cminus = _x_at_time(tt_trk, xx_trk, t_end)
    # Fallback if no tracked segment available
    if (x_te_cminus is None) or (not np.isfinite(x_te_cminus)):
        x_te_cminus = float(s_tail * t_end + L)
    ax_p.axvline(x_te_cminus, color='C1', ls='--', lw=1.6, label='C⁻ tail (non-simple) @ t')

    ax_p.set_ylabel("Pressure (MPa)")
    ax_p.grid(alpha=0.3)
    ax_p.legend(loc="best")

    # ===== Bottom: x–t diagram (shifted so x shares axis with top) =====
    to_ms = 1e3
    # End wall & diaphragm
    ax_xt.axvline(0.0, color='k', lw=1.2, label="End wall")
    # ax_xt.axvline(L,   color='k', lw=1.0, ls='--', label="Diaphragm")

    # contact
    ax_xt.plot(x_c_hist, t_hist*to_ms, "C0-", lw=2.0, label="Contact")

    # incident head
    ax_xt.plot(x_head, t_h*to_ms, "C1-", lw=1.6, label="C⁻ characteristics")

    # incident tail: simple piece
    if t_tail_simple.size:
        ax_xt.plot(x_tail_simple, t_tail_simple*to_ms, "C1-", lw=1.6, alpha=0.95)
    # incident tail: tracked piece (non-simple)
    if tt_trk.size:
        ax_xt.plot(xx_trk, tt_trk*to_ms, "C1-.", lw=1.8)
    # point 4
    if found4 and (t4 is not None) and (x4 is not None):
        ax_xt.plot([x4 + L], [t4*to_ms], "C1o", ms=5)
        ax_xt.annotate("Point 4", (x4 + L, t4*to_ms), xytext=(6, -8),
                       textcoords="offset points", color="C1")

    # reflected C+: dashed up to P4, solid after
    if tL_cap.size:
        ax_xt.plot(xL_cap, tL_cap*to_ms, "C3--", lw=2.0)
    if tL_all.size and found4 and (t4 is not None):
        mask_after = (tL_all >= t4 - 1e-12)
        if np.any(mask_after):
            ax_xt.plot(xL_all[mask_after], tL_all[mask_after]*to_ms, "C3-", lw=2.0, label="Reflected C⁺ characteristics")

    # products guide rays
    ax_xt.plot(x_fanT, t_all*to_ms, color="green", ls="-", lw=1.6, label="Taylor fan tail")
    if s_head_prod > s_tail_prod + 1e-12:
        ax_xt.plot(x_fanH, t_all*to_ms, color="C7", ls="-.", lw=1.2)
    ax_xt.plot(x_cj,   t_all*to_ms, color="purple", ls="-", lw=1.6, label="Detonation Wave")

    # labels, limits, legend
    ax_xt.set_xlabel("Position x (m)")
    ax_xt.set_ylabel("Time t (ms)")
    ax_xt.grid(alpha=0.3)
    ax_xt.legend(loc="best")  # << NEW: legend for the x–t panel

    # x-limits: span what the snapshot covers (x array) and the farthest xt feature
    xmax_features = max(
        float(np.max(x)),
        float(np.max(x_c_hist)),
        float(np.max(x_head)),
        float(L + s_tail * t_end),
        float(np.max(x_cj))
    )
    ax_xt.set_xlim(-0.02*L, xmax_features*1.03)

    # Figure title & save
    supt = f"{title} — t = {t_end*1e3:.3f} ms"
    if shot_title:
        supt += f" — {shot_title}"
    # fig.suptitle(supt)
    fig.tight_layout(rect=(0,0,1,0.96))

    if savepath:
        fig.savefig(savepath, dpi=800, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

