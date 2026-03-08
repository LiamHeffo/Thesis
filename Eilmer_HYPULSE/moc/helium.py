# moc/helium.py
import numpy as np
from moc.numerics import cumtrapz_np

def he_state_from_similarity(s, *, P4, T4, a4, gamma4, u_star, a4_star):
    """
    Exact centred C- fan (He) from the diaphragm at x=0, t>0.
    Returns (u, a, P, T).
    """
    s_head = -a4
    s_tail = u_star - a4_star
    if s <= s_head:
        u = 0.0; a = a4
    elif s >= s_tail:
        u = u_star; a = a4_star
    else:
        u = 2.0*(s + a4)/(gamma4 + 1.0)
        a = (2.0*a4 - (gamma4 - 1.0)*s)/(gamma4 + 1.0)
    P = P4 * (a/a4)**(2.0*gamma4/(gamma4 - 1.0))
    T = T4 * (a/a4)**2
    return u, a, P, T

def helium_moc_snapshot_dynamic(
    *,
    L_static_driver, x_right_final,
    t_start, t_final,
    P4, T4, a4, gamma4, u_star, a4_star,
    CFL=0.8, tol=1e-12
):
    """
    March He on x∈[-L_static, x_right_final] from t=t_start to t_final.
    BCs: wall u=0 (J+=-J-); contact incoming J-(t) from exact centred fan at s_c=x_c/t.
    Returns grid & fields at t_final + histories & front diagnostics.
    """
    # grid
    nx = max(400, int(1200*(x_right_final + L_static_driver)/max(L_static_driver, 1e-6)))
    x = np.linspace(-L_static_driver, x_right_final, nx)
    t = float(t_start)

    # initialise invariants from exact fan at t_start
    Jp = np.empty_like(x); Jm = np.empty_like(x)
    for j, xj in enumerate(x):
        u, a, *_ = he_state_from_similarity(xj/max(t,1e-16),
                                            P4=P4, T4=T4, a4=a4, gamma4=gamma4,
                                            u_star=u_star, a4_star=a4_star)
        Jp[j] = u + 2.0*a/(gamma4 - 1.0)
        Jm[j] = u - 2.0*a/(gamma4 - 1.0)

    # contact
    x_c = u_star*t
    t_hist = [t]; uC_hist=[0.5*(Jp[-1]+Jm[-1])]; pC_hist=[]

    # Compute and seed pC at t_start so histories are aligned
    aC0 = 0.25*(gamma4 - 1.0) * (Jp[-1] - Jm[-1])
    pC0 = P4 * (aC0 / a4)**(2.0 * gamma4 / (gamma4 - 1.0))
    pC_hist = [pC0]

    # leading C+ front bookkeeping
    t_hit = L_static_driver/a4
    t_lead=[t]; x_lead=[x[0]]
    found4=False; t4=None; x4=None; prev_diff=None
    lead_diag = {"t":[], "x":[], "u":[], "a":[], "Jm":[], "Jp":[], "Phi":[], "cplus":[], "t_hit":t_hit}

    # --- at the top of the function, with other diagnostic initialisation ---
    tail_on = False                      # start tracking after Point 4
    t_tail_hist = []; x_tail_hist = []
    u_tail_hist = []; a_tail_hist = []; cminus_tail_hist = []
    hit_wall = False; t_wall = None

    # helpers
    s_head = -a4; s_tail = u_star - a4_star
    Jm_head = -2.0*a4/(gamma4-1.0)
    Jm_tail =  u_star - 2.0*a4_star/(gamma4-1.0)

    def Jminus_bc_at_contact(t_now, x_c_now):
        if t_now <= tol: return Jm_head
        s_c = x_c_now/t_now
        if s_c <= s_head: return Jm_head
        if s_c >= s_tail: return Jm_tail
        u, a, *_ = he_state_from_similarity(s_c, P4=P4, T4=T4, a4=a4,
                                            gamma4=gamma4, u_star=u_star, a4_star=a4_star)
        return u - 2.0*a/(gamma4-1.0)

    dx_min = np.min(np.diff(x))
    while t < t_final - 1e-16:
        u = 0.5*(Jp+Jm); a = 0.25*(gamma4-1.0)*(Jp-Jm)
        cp = u + a; cm = u - a
        cmax = np.max(np.abs(u)+a)
        dt = min(CFL*dx_min/max(cmax,1e-12), t_final - t)

        Jp_new = Jp.copy(); Jm_new = Jm.copy()
        # interior: backtrace along characteristics
        for j in range(1, x.size-1):
            Jp_new[j] = np.interp(x[j] - cp[j]*dt, x, Jp)
            Jm_new[j] = np.interp(x[j] - cm[j]*dt, x, Jm)

        # boundaries
        Jm_new[0]  = np.interp(x[0] - cm[0]*dt, x, Jm)  # inflow for J-
        Jp_new[0]  = -Jm_new[0]                         # u=0 at wall
        Jm_new[-1] = Jminus_bc_at_contact(t, x_c)       # incoming C- at contact
        Jp_new[-1] = np.interp(x[-1] - cp[-1]*dt, x, Jp)

        # clamp J- to physical range -> prevents P < P*
        Jm_new = np.clip(Jm_new, min(Jm_head,Jm_tail), max(Jm_head,Jm_tail))
        Jp_new[0] = -Jm_new[0]   # re-enforce wall BC after clamp

        # advance time & contact
        Jp, Jm = Jp_new, Jm_new
        t += dt
        uC = 0.5*(Jp[-1]+Jm[-1]);  aC = 0.25*(gamma4-1.0)*(Jp[-1]-Jm[-1])
        # contact pressure from isentropic relation referenced to the initial He state (P4, a4, gamma4)
        pC = P4 * (aC / a4)**(2.0*gamma4/(gamma4 - 1.0))            # (caller will compute from aC and P4)
        x_c += uC*dt
        t_hist.append(t); uC_hist.append(uC); pC_hist.append(pC)

        # trace leading C+ (after hit)
        if t >= t_hit - tol:
            u_loc = np.interp(x_lead[-1], x, u)
            a_loc = np.interp(x_lead[-1], x, a)
            c_loc = u_loc + a_loc
            x_lead.append(x_lead[-1] + c_loc*dt); t_lead.append(t)
            lead_diag["t"].append(t); lead_diag["x"].append(x_lead[-1])
            lead_diag["u"].append(u_loc); lead_diag["a"].append(a_loc)
            lead_diag["Jm"].append(u_loc - 2.0*a_loc/(gamma4-1.0))
            lead_diag["Jp"].append(u_loc + 2.0*a_loc/(gamma4-1.0))
            lead_diag["Phi"].append(2.0*a_loc/(gamma4-1.0))
            lead_diag["cplus"].append(c_loc)
            # Point 4
            diff = x_lead[-1] - s_tail*t
            if (not found4) and (prev_diff is not None) and (prev_diff < 0.0) and (diff >= 0.0):
                alpha = -prev_diff/((diff - prev_diff) + 1e-30)
                t4 = t - dt + alpha*dt
                x4 = x_lead[-2] + alpha*(x_lead[-1] - x_lead[-2])
                found4 = True
            prev_diff = diff

        # --- start trailing C- tracking at Point 4 (entering the non-simple pocket) ---
        if (not tail_on) and found4 and (t >= t4 - 1e-12):
            tail_on = True
            # initialise at Point 4
            x_tail = float(x4)
            # store first sample at current time level
            u_loc = np.interp(x_tail, x, u)
            a_loc = np.interp(x_tail, x, a)
            c_minus = u_loc - a_loc
            t_tail_hist.append(float(t))
            x_tail_hist.append(x_tail)
            u_tail_hist.append(u_loc)
            a_tail_hist.append(a_loc)
            cminus_tail_hist.append(c_minus)

        # --- march the tail inside the pocket until it hits the wall ---
        if tail_on and (not hit_wall):
            u_loc = np.interp(x_tail, x, u)
            a_loc = np.interp(x_tail, x, a)
            c_minus = u_loc - a_loc
            x_tail += c_minus * dt

            # sample *after* move
            t_tail_hist.append(float(t + dt))
            x_tail_hist.append(x_tail)
            u_tail_hist.append(u_loc)
            a_tail_hist.append(a_loc)
            cminus_tail_hist.append(c_minus)

            # stop when it reaches the end wall
            if x_tail <= -L_static_driver + 1e-12:
                hit_wall = True
                t_wall = float(t + dt)

        # --- NEW: if Point 4 never occurs, populate a simple C- tail history ---
        if not tail_on:
            # print("Note: Point 4 never reached; populating simple C- tail history.")
            # Sample at the same times used for the contact history so diagnostics align
            t_tail_hist = [float(tt) for tt in t_hist]
            # simple-wave tail follows x = s_tail * t
            x_tail_hist = [s_tail * tt for tt in t_tail_hist]
            # state along the tail is the star state for the centred fan
            u_tail_hist = [float(u_star)] * len(t_tail_hist)
            a_tail_hist = [float(a4_star)] * len(t_tail_hist)
            cminus_tail_hist = [float(s_tail)] * len(t_tail_hist)

            # In the simple case, check if the tail would hit the left wall during [t_start, t_final]
            hit_wall = False
            t_wall = None
            if s_tail < 0.0:
                t_hit_w = L_static_driver / (-s_tail)
                # consider a small tolerance around bounds
                if (t_tail_hist[0] - 1e-12) <= t_hit_w <= (t_tail_hist[-1] + 1e-12):
                    hit_wall = True
                    t_wall = float(t_hit_w)


    tail_diag = {
    "t": np.asarray(t_tail_hist, dtype=float),
    "x": np.asarray(x_tail_hist, dtype=float),
    "u": np.asarray(u_tail_hist, dtype=float),
    "a": np.asarray(a_tail_hist, dtype=float),
    "cminus": np.asarray(cminus_tail_hist, dtype=float),
    "hit_wall": (hit_wall, t_wall),
    "t4": float(t4) if found4 else None,
    "x4": float(x4) if found4 else None,
    }

    # final fields
    u = 0.5*(Jp+Jm); a = 0.25*(gamma4-1.0)*(Jp-Jm)

    np.savez("he_snapshot_debug.npz",
        x=x, Jp=Jp, Jm=Jm,
        u=0.5*(Jp+Jm),
        a=0.25*(gamma4-1.0)*(Jp-Jm),
        P = P4 * (0.25*(gamma4-1.0)*(Jp-Jm)/a4)**(2.0*gamma4/(gamma4-1.0)),
        t_hist=np.array(t_hist),
        uC_hist=np.array(uC_hist),
        pC_hist=np.array(pC_hist),
    )

    return (x,                # x grid (He domain)
            u, a,            # useful for plotting or P/T if desired
            np.array(t_hist), np.array(uC_hist), np.array(pC_hist),
            (np.array(t_lead), np.array(x_lead)),
            (found4, t4, x4),
            {k:np.array(v) if isinstance(v,list) else v for k,v in lead_diag.items()},
            tail_diag)
