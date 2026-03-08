# demo_CJstate_isentrope.py  (with wall-reflection / non-simple region for He)
import cantera as ct
import numpy as np
from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import CJspeed, PostShock_eq
import matplotlib.pyplot as plt
from scipy.integrate import cumulative_trapezoid as cumtrapz

# ---------------- User inputs ----------------
P4 = 6.76e6        # static He initial pressure [Pa]
q4 = 'He:100'      # static driver mixture
T4 = 295.0         # static He initial temperature [K]
# ---------------------------------------------
P100 = 0.34e6      # detonation-driver initial pressure [Pa]
T100 = 300.0       # detonation-driver initial temperature [K]
q100 = 'O2:12 H2:23 Ar:65'
mech = 'Mevel2017.cti'
P1   = 20e3        # driven initial pressure [Pa]
T1   = 300.0       # driven initial temperature [K]
L_tube   = 2.0     # total tube length used for timing [m]
L_det_driver   = 10.177  # detonation-driver length exported [m]
L_static_driver = 2.4     # static He length [m]
L_driver = L_det_driver + L_static_driver
# ---------------------------------------------
nx       = 4574       # total points across [-L_static, +L_det]
out_file = "driver_profile.csv"
CFL      = 0.8        # time-march CFL for helium MOC
# ---------------------------------------------

class ProductsIsentrope:
    """
    Tabulates the CJ-products isentrope you already integrate, and exposes:
      phi(P) = int dp/(rho a) referenced to the plateau (phi(P*) = 0),
      P(phi), a(P), T(P).
    For your existing tables, phi(P) = u_star - u(P).
    """
    def __init__(self, P_tab, T_tab, a_tab, u_tab, P_star, u_star):
        P = np.asarray(P_tab); T = np.asarray(T_tab)
        a = np.asarray(a_tab); u = np.asarray(u_tab)
        # enforce monotone-in-P order
        order = np.argsort(P)
        self.P = P[order]; self.T = T[order]
        self.a = a[order]; self.u = u[order]
        # ensure the plateau point is in the table
        if not (self.P.min() <= P_star <= self.P.max()):
            self.P = np.append(self.P, P_star)
            self.T = np.append(self.T, T[ np.argmin(np.abs(P-P_star)) ])
            self.a = np.append(self.a, a[ np.argmin(np.abs(P-P_star)) ])
            self.u = np.append(self.u, u[ np.argmin(np.abs(P-P_star)) ])
            order = np.argsort(self.P)
            self.P=self.P[order]; self.T=self.T[order]
            self.a=self.a[order]; self.u=self.u[order]
        # phi(P) := u_star - u(P)  (so phi(P*) = 0)
        self.phi = self.u - u_star

    def phi_of_P(self, P):
        return np.interp(P, self.P, self.phi)

    def P_of_phi(self, phi):
        return np.interp(phi, self.phi, self.P)

    def a_of_P(self, P):
        return np.interp(P, self.P, self.a)

    def T_of_P(self, P):
        return np.interp(P, self.P, self.T)

# ---------- existing helpers (unchanged) ----------
def compute_cj_state(T100, P100, q100, mech, filename="cj_state.txt"):
    gas100 = ct.Solution(mech)
    gas100.TPX = T100, P100, q100
    a100_fr = soundspeed_fr(gas100)
    cj_speed = CJspeed(P100, T100, q100, mech)
    gas_cj = PostShock_eq(cj_speed, P100, T100, q100, mech)
    u2 = cj_speed - gas100.density * cj_speed / gas_cj.density  # gas vel behind shock
    P_cj = gas_cj.P; T_cj = gas_cj.T
    a_eq = soundspeed_eq(gas_cj); rho_cj = gas_cj.density
    gamma42_eq = a_eq**2 * rho_cj / P_cj
    print(f"Computed CJ state: P_CJ = {P_cj:.6e} Pa, T_CJ = {T_cj:.2f} K")
    print(f"a_eq = {a_eq:.6f} m/s, cj_speed = {cj_speed:.6f} m/s, u2 = {u2:.6f} m/s")
    with open(filename, "w") as f:
        f.write("P_CJ [Pa],T_CJ [K],a_eq [m/s],cj_speed [m/s],u2 [m/s],gamma42 [m/s]\n")
        f.write(f"{P_cj:.6e},{T_cj:.6f},{a_eq:.6f},{cj_speed:.6f},{u2:.6f},{gamma42_eq:.6f}\n")
    return gas_cj, cj_speed, u2, a100_fr

def integrate_Riemann_on_isentrope(gas_cj, u2, P4, T4=295.0, q4='He:100'):
    # march down products isentrope and match to He fan p(u); identical to your version
    P2 = gas_cj.P; T2 = gas_cj.T; D2 = gas_cj.density; V2 = 1.0/D2
    S2 = gas_cj.entropy_mass
    a2_eq = soundspeed_eq(gas_cj)
    gas4 = ct.Solution(mech); gas4.TPX = T4, P4, q4
    a4 = soundspeed_fr(gas4); rho4 = gas4.density
    gamma4 = a4*a4*rho4/P4
    npoints = 8000
    V = np.zeros(npoints); P = np.zeros(npoints)
    D = np.zeros(npoints); a = np.zeros(npoints)
    u = np.zeros(npoints); T = np.zeros(npoints)
    V[1]=V2; P[1]=P2; D[1]=D2; a[1]=a2_eq; u[1]=u2; T[1]=T2
    vv = V2; i = 1
    P_drv_prev = P4 * (1.0 - 0.5*(gamma4-1.0)*(u[1]/a4))**(2.0*gamma4/(gamma4-1.0))
    while i < npoints-1:
        i += 1
        vv *= 1.001
        xsp = gas_cj.X
        gas_cj.SVX = S2, vv, xsp
        gas_cj.equilibrate('SV')
        P[i] = gas_cj.P; D[i] = gas_cj.density; V[i]=1.0/D[i]
        T[i] = gas_cj.T;  a[i] = soundspeed_eq(gas_cj)
        u[i] = u[i-1] + 0.5*(P[i]-P[i-1])*(1.0/(D[i]*a[i]) + 1.0/(D[i-1]*a[i-1]))
        P_drv = P4 * (1.0 - 0.5*(gamma4-1.0)*(u[i]/a4))**(2.0*gamma4/(gamma4-1.0))
        f_prev = P[i-1] - P_drv_prev
        f_curr = P[i]   - P_drv
        if f_prev * f_curr <= 0.0:
            w = abs(f_prev) / (abs(f_prev) + abs(f_curr) + 1e-30)
            u400 = u[i-1] + w*(u[i] - u[i-1])
            P400 = P[i-1] + w*(P[i] - P[i-1])
            a400 = a[i-1] + w*(a[i] - a[i-1])
            T400 = T[i-1] + w*(T[i] - T[i-1])
            nfinal = i
            break
        P_drv_prev = P_drv
    else:
        raise RuntimeError("Matching to He expansion failed to bracket. Increase npoints or check P4/T4.")
    idx = np.arange(1, nfinal+1)
    s_tab = (u[idx] + a[idx])
    order = np.argsort(s_tab)
    s_tab = s_tab[order]
    P_tab = P[idx][order]
    T_tab = T[idx][order]
    u_tab = u[idx][order]
    a_tab = a[idx][order]
    a4_star = a4 * (P400/P4)**((gamma4-1.0)/(2.0*gamma4))
    T4_star = T4 * (a4_star/a4)**2
    return (s_tab, P_tab, T_tab, u_tab, a_tab,
            P400, T400, a400, u400,
            a4, gamma4, a4_star, T4_star)

# ---------- (old) centered-fan evaluator kept for t <= t_hit ----------
def helium_state_from_s(s, P4, T4, a4, gamma4, u_star, a4_star, P_star, T4_star):
    s_head = -a4
    s_tail = u_star - a4_star
    if s < s_head:
        return P4, T4, 0.0
    if s_head <= s < s_tail:
        a = (2.0*a4 - (gamma4 - 1.0)*s) / (gamma4 + 1.0)
        u = 2.0*(s + a4) / (gamma4 + 1.0)
        P = P4 * (a/a4)**(2.0*gamma4/(gamma4-1.0))
        T = T4 * (a/a4)**2
        return P, T, u
    if s_tail <= s <= u_star:
        return P_star, T4_star, u_star
    return P_star, T4_star, u_star

# ---------- NEW: He wall-reflection with a tiny MOC time-march ----------
def helium_moc_snapshot_dynamic(
    L_static_driver,
    x_right_final,
    t_final, *,
    P4, T4, a4, gamma4,
    u_star, a4_star,
    CFL=0.8, tol=1e-12,
    t_start=None,            # <— NEW: start time (default: 0.0; we’ll pass t_hit)
):
    """
    March He on x∈[-L_static_driver, x_right_final] from t=t_start to t=t_final.
    At t=t_start we initialise (J+,J-) with the *exact* centered C- fan.
    """
    import numpy as np

    # --- grid, left node pinned at the wall
    nx = max(400, int(1200*(x_right_final + L_static_driver)/max(L_static_driver, 1e-6)))
    x = np.linspace(-L_static_driver, x_right_final, nx)

    # start time
    if t_start is None:
        t_start = 0.0
    t = float(t_start)

    # invariants at t=t_start from the exact fan
    Jp = np.empty_like(x, dtype=float)
    Jm = np.empty_like(x, dtype=float)
    for j, xj in enumerate(x):
        u, a, _, _ = he_state_from_similarity(xj/max(t, 1e-16),
                                              P4=P4, T4=T4, a4=a4, gamma4=gamma4,
                                              u_star=u_star, a4_star=a4_star)
        Jp[j] = u + 2.0*a/(gamma4 - 1.0)
        Jm[j] = u - 2.0*a/(gamma4 - 1.0)

    # contact position at t_start (centered frame)
    x_c = u_star * t

    # histories (we’ll append the current state as the first sample)
    t_hist = [t]
    uC = 0.5*(Jp[-1] + Jm[-1]);  aC = 0.25*(gamma4 - 1.0)*(Jp[-1] - Jm[-1])
    pC = P4 * (aC/a4)**(2.0*gamma4/(gamma4 - 1.0))
    uC_hist = [uC];  pC_hist = [pC]

    # leading C+ bookkeeping
    t_hit = L_static_driver / a4
    x_lead = x[0]                  # at the wall
    t_lead_vec = [t];  x_lead_vec = [x_lead]
    found4 = False;  t4 = None;  x4 = None;  prev_diff = None

    # diagnostics along the front
    lead_diag_t=[]; lead_diag_x=[]; lead_diag_u=[]; lead_diag_a=[]
    lead_diag_Jm=[]; lead_diag_Jp=[]; lead_diag_Phi=[]; lead_diag_cplus=[]

    # helper: incoming J- from the fan at the (moving) contact
    s_head = -a4
    s_tail = u_star - a4_star
    Jm_tail = u_star - 2.0*a4_star/(gamma4 - 1.0)
    def Jminus_bc_at_contact(t_now, x_c_now):
        if t_now <= tol:  # avoid divide by zero
            return -2.0*a4/(gamma4 - 1.0)
        s_c = x_c_now / t_now
        if s_c <= s_head:
            return -2.0*a4/(gamma4 - 1.0)
        elif s_c >= s_tail:
            return Jm_tail
        else:
            u, a, _, _ = he_state_from_similarity(s_c, P4=P4, T4=T4, a4=a4,
                                                  gamma4=gamma4, u_star=u_star, a4_star=a4_star)
            return u - 2.0*a/(gamma4 - 1.0)

    dx_min = np.min(np.diff(x)) if x.size > 1 else 1e-6
    while t < t_final - 1e-16:
        # reconstruct fields
        u  = 0.5*(Jp + Jm)
        a  = 0.25*(gamma4 - 1.0)*(Jp - Jm)
        cp = u + a;  cm = u - a
        cmax = np.max(np.abs(u) + a)
        dt = min(CFL * dx_min / max(cmax, 1e-12), t_final - t)

        # interior update
        Jp_new = Jp.copy();  Jm_new = Jm.copy()
        for j in range(1, x.size-1):
            Jp_new[j] = np.interp(x[j] - cp[j]*dt,  x, Jp)
            Jm_new[j] = np.interp(x[j] - cm[j]*dt,  x, Jm)

        # boundaries
        Jm_new[0]  = np.interp(x[0] - cm[0]*dt, x, Jm)    # wall inflow for J-
        Jp_new[0]  = - Jm_new[0]                          # u=0  ⇒  J+ = -J-
        Jm_new[-1] = Jminus_bc_at_contact(t, x_c)         # incoming C- at contact
        Jp_new[-1] = np.interp(x[-1] - cp[-1]*dt, x, Jp)  # outgoing C+

        # --- enforce physical bounds on J- to prevent under/overshoot ---
        Jm_head = -2.0 * a4 / (gamma4 - 1.0)
        Jm_tail =  u_star - 2.0 * a4_star / (gamma4 - 1.0)
        Jm_min  = min(Jm_head, Jm_tail)
        Jm_max  = max(Jm_head, Jm_tail)

        # clip the updated J- everywhere
        Jm_new = np.clip(Jm_new, Jm_min, Jm_max)

        # re-enforce the wall BC after clipping
        Jp_new[0] = -Jm_new[0]

        # advance
        Jp, Jm = Jp_new, Jm_new
        t += dt
        # contact advance
        uC = 0.5*(Jp[-1] + Jm[-1]);  aC = 0.25*(gamma4 - 1.0)*(Jp[-1] - Jm[-1])
        pC = P4 * (aC/a4)**(2.0*gamma4/(gamma4 - 1.0))
        x_c += uC * dt
        t_hist.append(t);  uC_hist.append(uC);  pC_hist.append(pC)

        # trace the *leading* reflected C+ only for t ≥ t_hit
        if t >= t_hit - tol:
            u_loc = np.interp(x_lead, x, u)
            a_loc = np.interp(x_lead, x, a)
            c_loc = u_loc + a_loc
            x_lead += c_loc * dt

            # diagnostics at the front
            lead_diag_t.append(t);  lead_diag_x.append(x_lead)
            lead_diag_u.append(u_loc);  lead_diag_a.append(a_loc)
            lead_diag_Jm.append(u_loc - 2.0*a_loc/(gamma4-1.0))
            lead_diag_Jp.append(u_loc + 2.0*a_loc/(gamma4-1.0))
            lead_diag_Phi.append(2.0*a_loc/(gamma4-1.0))
            lead_diag_cplus.append(c_loc)

        t_lead_vec.append(t);  x_lead_vec.append(x_lead)

        # POINT 4: first time the front meets the trailing C- (x = s_tail t)
        diff = x_lead - s_tail * t
        if (not found4) and (prev_diff is not None) and (prev_diff < 0.0) and (diff >= 0.0):
            t0 = t - dt;  x0 = x_lead_vec[-2];  d0 = prev_diff;  d1 = diff
            alpha = 0.0 if abs(d1-d0) < 1e-30 else -d0/(d1-d0)
            t4 = t0 + alpha*dt
            x4 = x0 + alpha*(x_lead - x0)
            found4 = True
        prev_diff = diff

    # final fields
    u = 0.5*(Jp + Jm)
    a = 0.25*(gamma4 - 1.0)*(Jp - Jm)
    P = P4 * (a/a4)**(2.0*gamma4/(gamma4 - 1.0))
    T = T4 * (a/a4)**2

    # diagnostics bundle
    lead_diag = {
        "t": np.array(lead_diag_t), "x": np.array(lead_diag_x),
        "u": np.array(lead_diag_u), "a": np.array(lead_diag_a),
        "Jm": np.array(lead_diag_Jm), "Jp": np.array(lead_diag_Jp),
        "Phi": np.array(lead_diag_Phi), "cplus": np.array(lead_diag_cplus),
        "t_hit": t_hit
    }

    return (x, P, T, u,
            np.array(t_hist), np.array(uC_hist), np.array(pC_hist),
            (np.array(t_lead_vec), np.array(x_lead_vec)),
            (found4, t4, x4),
            lead_diag)

    
def propagate_reflected_into_products(x_grid, t_final, *,
                                      prod_iso: ProductsIsentrope,
                                      u_star, U_CJ,
                                      t_contact, uC_t, pC_t,
                                      t_lead, x_lead, s_tail, a4_star_He,
                                      eps=1e-12):
    xR = np.asarray(x_grid)

    # Has the reflected *front* actually reached the contact?
    arrived, tau_front, x_c_front, t4, x4 = reflected_front_at_contact(
        t_lead, x_lead, s_tail, u_star, a4_star_He, t_contact, uC_t
    )
    if (not arrived) or (t_final <= tau_front + 1e-15):
        return None

    # contact state & trajectory
    x_c_hist  = cumtrapz(uC_t, t_contact, initial=0.0)
    x_c_final = float(np.interp(t_final, t_contact, x_c_hist))
    u_c_final = float(np.interp(t_final, t_contact, uC_t))
    p_c_final = float(np.interp(t_final, t_contact, pC_t))


    # Build history after the front arrives (launch times τ >= tau_front)
    mask_hist = (t_contact >= tau_front) & (t_contact <= t_final)
    tau     = t_contact[mask_hist]
    uc_tau  = uC_t[mask_hist]
    pc_tau  = pC_t[mask_hist]
    xc_tau  = x_c_hist[mask_hist]

    # J+(τ) = u_c(τ) + Phi(P_c(τ))
    Jp_tau  = uc_tau + prod_iso.phi_of_P(np.clip(pc_tau, prod_iso.P.min(), prod_iso.P.max()))

    # Simple-wave with J- = u*: compute c+(τ) from products isentrope
    phi_tau = 0.5*(Jp_tau - u_star)         # = Phi(P_tau)
    P_tau   = prod_iso.P_of_phi(phi_tau)
    a_tau   = prod_iso.a_of_P(P_tau)
    u_tau   = 0.5*(Jp_tau + u_star)
    c_tau   = u_tau + a_tau

    # Where is each C+ ray at t_final?  x(τ; t_final) = x_c(τ) + c+(τ)*(t_final-τ)
    x_end   = xc_tau + c_tau*(t_final - tau)
    x_shock = U_CJ * t_final
    x_end   = np.minimum(x_end, x_shock - 1e-12)

    # Sort by final position to invert x(τ) consistently
    order   = np.argsort(x_end)
    x_map   = np.maximum.accumulate(x_end[order])
    tau_map = tau[order]
    Jp_map  = Jp_tau[order]

    # Region reached at t_final
    region_mask = (xR >= x_c_final - eps) & (xR <= x_map[-1] + eps)
    if not np.any(region_mask):
        return None

    # Invert x→τ and recover state from invariants
    tau_x = np.interp(xR[region_mask], x_map,  tau_map)
    Jp_x  = np.interp(tau_x,          tau_map, Jp_map)

    phi_x = 0.5*(Jp_x - u_star)
    P_x   = prod_iso.P_of_phi(phi_x)
    T_x   = prod_iso.T_of_P(P_x)
    u_x   = 0.5*(Jp_x + u_star)

    # Enforce exact continuity at the contact
    P_x[0] = p_c_final
    u_x[0] = u_c_final
    T_x[0] = prod_iso.T_of_P(P_x[0])

    # The *front* of the transmitted reflected fan is the ray launched at tau_front
    # (from x_c_front) moving with c+(tau_front):
    phi_front = 0.5*((u_c_final + prod_iso.phi_of_P(p_c_final)) - u_star)  # not used; shown for clarity
    # recompute c_front at the *launch* time:
    Jp_front  = float( uc_tau[0] + prod_iso.phi_of_P(pc_tau[0]) )  # first element = tau_front
    phi_front = 0.5*(Jp_front - u_star)
    a_front   = float(prod_iso.a_of_P(prod_iso.P_of_phi(phi_front)))
    u_front   = 0.5*(Jp_front + u_star)
    c_front   = u_front + a_front
    x_front   = float(x_c_front + c_front*(t_final - tau_front))
    x_front   = min(x_front, x_shock - 1e-12)

    return region_mask, P_x, T_x, u_x, x_c_final, x_front

def contact_position(t, u_star, t_hist=None, uC_hist=None):
    # use u* t before reflection has altered the contact velocity history
    if t_hist is None or uC_hist is None:
        return u_star * t
    # otherwise integrate the actual contact velocity history
    return np.trapz(uC_hist, t_hist)

def front_non_simple_window(lead_diag, *, a4, gamma4, u_star, a4_star,
                            frac_tol=5e-3):
    """
    From the diagnostics along the leading reflected C+ (lead_diag),
    return:
      - t_on: first time Jm_front deviates from head value,
      - t4, x4: first time Jm_front reaches the tail value (Point 4).
    """
    t = lead_diag["t"];  Jm = lead_diag["Jm"];  x = lead_diag["x"]
    if t.size == 0:
        return (None, None, None)

    Jm_head = -2.0*a4/(gamma4-1.0)
    Jm_tail =  u_star - 2.0*a4_star/(gamma4-1.0)
    tol = frac_tol * abs(Jm_tail - Jm_head)

    # onset: first time Jm > Jm_head + tol
    i_on = next((i for i,v in enumerate(Jm) if v > Jm_head + tol), None)

    # Point 4: first time Jm >= Jm_tail - tol
    i_4 = next((i for i,v in enumerate(Jm) if v >= Jm_tail - tol), None)

    t_on = t[i_on] if i_on is not None else None
    t4   = t[i_4]  if i_4  is not None else None
    x4   = x[i_4]  if i_4  is not None else None
    return (t_on, t4, x4)

def he_state_from_similarity(s, *, P4, T4, a4, gamma4, u_star, a4_star):
    """
    Exact centered C- fan (He) from the diaphragm at x=0, t>0.

    s in (-inf, +inf) is the similarity speed x/t in the centered frame.
      s <= -a4          : unprocessed He (u=0, a=a4)
     -a4 < s < u*-a4*   : inside the fan
      s >= u*-a4*       : plateau (state "3": u=u*, a=a4*)

    Returns (u, a, P, T).
    """
    s_head = -a4
    s_tail = u_star - a4_star
    if s <= s_head:
        u = 0.0
        a = a4
    elif s >= s_tail:
        u = u_star
        a = a4_star
    else:
        # self-similar solution (perfect gas)
        u = 2.0*(s + a4)/(gamma4 + 1.0)
        a = (2.0*a4 - (gamma4 - 1.0)*s)/(gamma4 + 1.0)
    P = P4 * (a/a4)**(2.0*gamma4/(gamma4 - 1.0))
    T = T4 * (a/a4)**2
    return u, a, P, T


def reflected_front_at_contact(
    t_lead, x_lead,                 # history of the *leading reflected C+* in He (from helium_moc_snapshot)
    s_tail,                         # slope of trailing C- in centred frame: s_tail = u_star - a4_star  (<0)
    u_star, a4_star_He,            # He plateau values (state "3"): u3, a3  -> front speed in He = u3 + a3
    t_contact, uC_t                # contact history from the He march (same run): times and u_c(t)
):
    """
    Returns: (arrived: bool, tau_front: float, x_c_at_front: float, t4: float, x4: float)

    Logic:
      1) Find POINT 4 as the first crossing of the *leading reflected C+* with the
         trailing C- of the incident fan:
             x_lead(t) = s_tail * t.
      2) For t >= t4 the front moves in *helium* at constant speed c_front_He = u* + a*_He.
         Its trajectory is x_front_He(t) = x4 + c_front_He*(t - t4).
      3) The contact path is x_c(t) = ∫ u_c(t) dt built on the same t_contact grid.
         The transmitted fan starts when x_front_He(t) = x_c(t).
    """
    t_lead = np.asarray(t_lead, dtype=float)
    x_lead = np.asarray(x_lead, dtype=float)
    t_contact = np.asarray(t_contact, dtype=float)
    uC_t = np.asarray(uC_t, dtype=float)

    # ---- (1) POINT 4: first crossing x_lead(t) = s_tail * t
    diff = x_lead - s_tail * t_lead
    k = None
    for i in range(1, diff.size):
        if (diff[i-1] < 0.0) and (diff[i] >= 0.0):
            k = i
            break
    if k is None:
        return (False, None, None, None, None)

    # linear interpolation between i-1 and i
    t0, t1 = t_lead[k-1], t_lead[k]
    d0, d1 = diff[k-1], diff[k]
    alpha = 0.0 if abs(d1 - d0) < 1e-30 else -d0/(d1 - d0)
    t4 = t0 + alpha*(t1 - t0)
    x4 = x_lead[k-1] + alpha*(x_lead[k] - x_lead[k-1])

    # ---- (2) front trajectory in He after point 4
    c_front_He = u_star + a4_star_He
    # evaluate the He-front at the contact time grid (only for t >= t4)
    x_front_on_tc = x4 + c_front_He*(t_contact - t4)
    x_front_on_tc[t_contact < t4] = -1e99  # sentinel so it can't "arrive" before t4

    # ---- (3) contact trajectory and the catch-up time
    x_c_hist = cumtrapz(uC_t, t_contact, initial=0.0)

    diff2 = x_front_on_tc - x_c_hist
    k2 = None
    for i in range(1, diff2.size):
        if (diff2[i-1] < 0.0) and (diff2[i] >= 0.0):
            k2 = i
            break
    if k2 is None:
        return (False, None, None, t4, x4)

    # linear interpolation for arrival time and position at the contact
    t0, t1 = t_contact[k2-1], t_contact[k2]
    d0, d1 = diff2[k2-1], diff2[k2]
    beta = 0.0 if abs(d1 - d0) < 1e-30 else -d0/(d1 - d0)
    tau_front = t0 + beta*(t1 - t0)
    x_c_at_front = x_c_hist[k2-1] + beta*(x_c_hist[k2] - x_c_hist[k2-1])

    return (True, float(tau_front), float(x_c_at_front), float(t4), float(x4))

# ---------- build the whole snapshot (left He + right products) ----------
def snapshot_profile_over_driver(L_det_driver, L_static_driver):
    # --- CJ state (products) and products-side self-similar tables ---
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)
    U_CJ = cj_speed

    (s_tab, P_tab, T_tab, u_tab, a_tab,
     P400, T400, a400, u400,
     a4, gamma4, a4_star, T4_star) = integrate_Riemann_on_isentrope(gas_cj, u2, P4)

    # snapshot time: CJ shock reaches end of detonation driver
    t = L_det_driver / U_CJ
    # t = L_static_driver / a4 + 0.002  # (optional) slightly after He reflection begins

    prod_iso = ProductsIsentrope(P_tab, T_tab, a_tab, u_tab, P400, u400)

    # --- centered x-grid (x=0 at diaphragm; wall at x=-L_static_driver) ---
    x_centered = np.linspace(-L_static_driver, L_det_driver, nx)
    s = x_centered / t

    # output arrays
    Pout = np.empty_like(x_centered)
    Tout = np.empty_like(x_centered)
    Uout = np.empty_like(x_centered)

    # plotting aids
    x_contact_plot = None
    x_cplus_rightmost_plot = None

    # defaults (used if we are pre-hit)
    t_hit = L_static_driver / a4
    print(f'L_static_driver = {L_static_driver:.3f} m, a4 = {a4:.3f} m/s, t_hit = {t_hit:.6f} s')

    # histories (will be overwritten in post-hit branch)
    t_hist_full  = np.array([0.0, min(t, t_hit)])
    uC_hist_full = np.array([u400, u400])     # contact velocity = u* before reflection
    pC_hist_full = np.array([P400, P400])
    t_lead_vec = np.array([0.0])              # leading C+ history (filled after hit)
    x_lead_vec = np.array([-L_static_driver])
    found4, t4, x4 = False, None, None
    tau_front, x_front_at_tau = None, None
    lead_diag = {"t": np.array([])}
    t_on = None

    # --- LEFT: helium ---
    if t <= t_hit + 1e-15:
        # Pre-reflection: left side from centered self-similar solution; contact at u* t
        x_c = contact_position(t, u400)
        x_contact_plot = x_c + L_static_driver
        left_mask = x_centered <= x_c + 1e-12

        # fill helium by similarity (incident fan + plateau)
        for j in np.where(left_mask)[0]:
            Pout[j], Tout[j], Uout[j] = helium_state_from_s(
                s[j], P4, T4, a4, gamma4, u400, a4_star, P400, T4_star
            )

    else:
        # --- Post-hit: march He with time-varying J- at the contact; start at t_hit with exact fan
        x_he, P_L, T_L, U_L, t_hist, uC_hist, pC_hist, lead_hist, point4, lead_diag = \
            helium_moc_snapshot_dynamic(
                L_static_driver=L_static_driver,
                x_right_final=u400*t,
                t_final=t,
                P4=P4, T4=T4, a4=a4, gamma4=gamma4,
                u_star=u400, a4_star=a4_star,
                CFL=CFL,
                t_start=t_hit
            )
        t_lead_vec, x_lead_vec = lead_hist

        # Prefer invariant-based Point 4 (also get non-simple onset) if available
        t_on, t4_inv, x4_inv = front_non_simple_window(
            lead_diag, a4=a4, gamma4=gamma4, u_star=u400, a4_star=a4_star
        )
        if t4_inv is not None:
            found4, t4, x4 = True, t4_inv, x4_inv
        else:
            found4, t4, x4 = point4

        # ---- prepend the pre-hit contact segment [0, t_hit] so contact starts at t=0 ----
        t_hist_full  = np.concatenate(([0.0, t_hit], t_hist))
        uC_hist_full = np.concatenate(([u400, u400], uC_hist))
        pC_hist_full = np.concatenate(([P400, P400], pC_hist))

        # contact trajectory and position at the snapshot (use FULL history)
        x_c_hist_full = cumtrapz(uC_hist_full, t_hist_full, initial=0.0)
        x_c = float(x_c_hist_full[-1])
        x_contact_plot = x_c + L_static_driver
        print(f"\nt = {t:.6f} s > t_hit = {t_hit:.6f} s; contact at x_c = {x_contact_plot:.6f} m\n")

        # Fill the left domain by interpolating FROM the He MOC grid x_he
        left_mask = x_centered <= x_c + 1e-12
        x_left = x_centered[left_mask]
        Pout[left_mask] = np.interp(x_left, x_he, P_L)
        Tout[left_mask] = np.interp(x_left, x_he, T_L)
        Uout[left_mask] = np.interp(x_left, x_he, U_L)

        s_tail_He = (u400 - a4_star)
        x_tail = s_tail_He * t
        x_front_now = float(t_lead_vec.size and x_lead_vec[-1] or -1e9)
        x_plat_start = max(x_tail, x_front_now)

        if x_plat_start < x_c - 1e-12:
            mask_plat = (x_centered >= x_plat_start - 1e-12) & (x_centered <= x_c + 1e-12)
            Pout[mask_plat] = P400;  Tout[mask_plat] = T400;  Uout[mask_plat] = u400

        # ---------- Catch-up: solve x_lead(t) = x_c(t) on a common time grid ----------
        if found4:
            # Evaluate both curves on the contact's time grid after t>=t4
            t_min = max(t4, t_lead_vec[0], t_hist_full[0])
            t_max = min(t_lead_vec[-1], t_hist_full[-1])
            mask_eval = (t_hist_full >= t_min) & (t_hist_full <= t_max)
            if np.count_nonzero(mask_eval) >= 2:
                t_eval = t_hist_full[mask_eval]
                xL_eval = np.interp(t_eval, t_lead_vec, x_lead_vec)
                xC_eval = np.interp(t_eval, t_hist_full, x_c_hist_full)
                diff = xL_eval - xC_eval
                # first crossing from negative to >= 0
                idx = np.where((diff[:-1] < 0.0) & (diff[1:] >= 0.0))[0]
                if idx.size > 0:
                    k = idx[0]
                    t0, t1 = t_eval[k], t_eval[k+1]
                    y0, y1 = diff[k], diff[k+1]
                    tau_front = t0 + (-y0) * (t1 - t0) / (y1 - y0 + 1e-300)
                    x_front_at_tau = np.interp(tau_front, t_lead_vec, x_lead_vec)

        # pretty prints
        if found4:
            print(f"POINT 4 (C+ leaves non-simple): t = {t4:.6e} s, x = {x4 + L_static_driver:.6e} m")
        else:
            print("POINT 4 not reached by this snapshot.")
        if tau_front is not None:
            print(f"Reflected C+ front reaches contact: t = {tau_front:.6e} s, x = {x_front_at_tau + L_static_driver:.6e} m")
        else:
            print("Reflected C+ front has not yet reached the contact by this snapshot.")

    # --- RIGHT: products baseline (plateau + Taylor fan + CJ slab + fresh) ---
    right_mask = ~left_mask
    if np.any(right_mask):
        sp = s[right_mask]
        idx_r = np.where(right_mask)[0]

        s_tail_prod = u400 + a400            # fan tail at the contact (products side)
        s_head_prod = float(np.max(s_tab))    # fan head just behind CJ state

        Rplat  = (sp >= u400)        & (sp <= s_tail_prod)
        Rfan   = (sp >  s_tail_prod) & (sp <= s_head_prod)
        RCJ    = (sp >  s_head_prod) & (sp <= U_CJ)
        Rfresh = (sp >  U_CJ)

        if np.any(Rplat):
            Pout[idx_r[Rplat]] = P400;  Tout[idx_r[Rplat]] = T400;  Uout[idx_r[Rplat]] = u400
        if np.any(Rfan):
            sp_f = sp[Rfan]
            Pout[idx_r[Rfan]] = np.interp(sp_f, s_tab, P_tab, left=P_tab[0], right=P_tab[-1])
            Tout[idx_r[Rfan]] = np.interp(sp_f, s_tab, T_tab, left=T_tab[0], right=T_tab[-1])
            Uout[idx_r[Rfan]] = np.interp(sp_f, s_tab, u_tab, left=u_tab[0], right=u_tab[-1])
        if np.any(RCJ):
            Pout[idx_r[RCJ]] = gas_cj.P;  Tout[idx_r[RCJ]] = gas_cj.T;  Uout[idx_r[RCJ]] = u2
        if np.any(Rfresh):
            # fresh *driven* gas ahead of the CJ shock
            Pout[idx_r[Rfresh]] = P1;  Tout[idx_r[Rfresh]] = T1;  Uout[idx_r[Rfresh]] = 0.0

        # --- Overwrite with the transmitted reflected C+ (after catch-up only) ---
        res = propagate_reflected_into_products(
            x_centered[right_mask], t_final=t,
            prod_iso=prod_iso, u_star=u400, U_CJ=U_CJ,
            # use FULL contact histories so the contact starts at t=0
            t_contact=t_hist_full, uC_t=uC_hist_full, pC_t=pC_hist_full,
            t_lead=t_lead_vec, x_lead=x_lead_vec,
            s_tail=(u400 - a4_star), a4_star_He=a4_star
        )
        if res is not None:
            region_mask_local, P_R, T_R, U_R, x_c_final, x_front = res
            apply_idx = idx_r[region_mask_local]
            Pout[apply_idx] = P_R;  Tout[apply_idx] = T_R;  Uout[apply_idx] = U_R
            x_cplus_rightmost_plot = x_front + L_static_driver   # green line

    # --- shift back to plotting/saving frame (x=0 at left end of static driver) ---
    x = x_centered + L_static_driver

    # x–t diagram payload for the plotter (use FULL histories)
    xt_info = {
        "t_end": t,
        "a4": a4,
        "a4_star_He": a4_star,
        "u_star": u400,
        "t_hist": t_hist_full,
        "uC_hist": uC_hist_full,
        "t_lead": t_lead_vec,
        "x_lead": x_lead_vec,
        "point4": (found4, t4, x4),
        "catchup": (tau_front, x_front_at_tau),
        "lead_diag": lead_diag,
        "t_on": t_on,
    }

    return x, Pout, Tout, Uout, x_contact_plot, x_cplus_rightmost_plot, xt_info



def plot_pressure_velocity_vs_distance(
    x, p, u, *,
    title="Driver snapshot: Pressure & Velocity vs distance",
    x_contact=None,
    x_cplus_rightmost=None,
    savepath=None, show=True
):
    # Two stacked subplots sharing the same x-axis
    fig, (ax_p, ax_u) = plt.subplots(2, 1, sharex=True, figsize=(10, 8))

    # --- Pressure subplot ---
    ax_p.plot(x, p*1e-6, label="Pressure")
    ax_p.axvline(x=L_static_driver, color='red', linestyle='--', label='Static/Detonation Driver Interface')
    ax_p.set_ylabel("Pressure (MPa)")
    ax_p.grid(True, alpha=0.3)

    # --- Velocity subplot ---
    ax_u.plot(x, u, label="Velocity", linestyle="-", color="orange")
    ax_u.axvline(x=L_static_driver, color='red', linestyle='--', label='Static/Detonation Driver Interface')
    ax_u.set_ylabel("Velocity (m/s)")
    ax_u.set_xlabel("Position x (m)")
    ax_u.grid(True, alpha=0.3)

    if x_contact is not None:
        ax_p.axvline(x=x_contact, linestyle="--", color="black", label="Contact")
        ax_u.axvline(x=x_contact, linestyle="--", color="black", label="Contact")

    if x_cplus_rightmost is not None:
        ax_p.axvline(x=x_cplus_rightmost, linestyle=":", color="green", label="Right-most C+")
        ax_u.axvline(x=x_cplus_rightmost, linestyle=":", color="green", label="Right-most C+")

    ax_p.legend(loc="best"); ax_u.legend(loc="best")

    # Title + layout
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if savepath:
        fig.savefig(savepath, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return fig, (ax_p, ax_u)

def print_cj_equilibrium_mass_fractions(tol=1e-6, top=None):
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)
    names = gas_cj.species_names; Y = gas_cj.Y.copy(); X = gas_cj.X.copy()
    order = np.argsort(Y)[::-1]
    if top is not None: order = order[:top]
    print("\n=== CJ Equilibrium Products (post-detonation) ===")
    print(f"Mechanism: {mech}")
    print(f"P_CJ = {gas_cj.P:.6e} Pa, T_CJ = {gas_cj.T:.2f} K")
    print(f"CJ speed = {cj_speed:.6f} m/s, gas vel behind shock u2 = {u2:.6f} m/s")
    print(f"(showing species with Y > {tol:g})")
    print(f"{'Species':>12s}  {'Y (mass)':>12s}  {'X (mole)':>12s}")
    printed = 0
    for i in order:
        if Y[i] > tol:
            print(f"{names[i]:>12s}  {Y[i]:12.6e}  {X[i]:12.6e}")
            printed += 1
    if printed == 0:
        print("No species exceed the specified tolerance.")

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


def plot_xt_diagram(*,
    L_static_driver,
    t_end,
    a4, a4_star_He, u_star,
    t_hist, uC_hist,
    t_lead, x_lead,
    point4=None,                # (found4, t4, x4)
    catchup=None,               # (tau_front, x_front_contact)
    savepath="xt_diagram.png",
    show=True
):
    import numpy as np
    import matplotlib.pyplot as plt

    # --- Derived lines
    tline = np.linspace(0.0, float(t_end), 300)
    s_head = -float(a4)
    s_tail = float(u_star - a4_star_He)
    x_head = s_head * tline
    x_tail = s_tail * tline

    # Contact trajectory
    x_c_hist = cumtrapz(uC_hist, t_hist, initial=0.0)

    # --- Figure
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.set_title("x–t diagram (centered frame)")
    ax.set_xlabel("x (m)"); ax.set_ylabel("t (s)")

    # Wall & diaphragm
    ax.axvline(x=-L_static_driver, color="k", lw=1.2, ls="-", alpha=0.6, label="End wall")
    ax.axvline(x=0.0,               color="k", lw=1.0, ls="--", alpha=0.5, label="Diaphragm")

    # Incident fan head/tail (C-)
    ax.plot(x_head, tline, color="C1", lw=1.6, label="Incident C⁻ head")
    ax.plot(x_tail, tline, color="C1", lw=1.6, ls="--", label="Incident C⁻ tail")

    # Contact
    ax.plot(x_c_hist, t_hist, color="C0", lw=2.0, label="Contact")

    # --- Reflected C+ : plot ONLY after t_hit
    t_hit = float(L_static_driver / a4)
    mask_after_hit = (t_lead >= t_hit - 1e-12)
    if np.any(mask_after_hit):
        tL = t_lead[mask_after_hit]
        xL = x_lead[mask_after_hit]

        drew_reflected = False
        if point4 is not None:
            found4, t4, x4 = point4
            if found4 and (t4 is not None):
                # index in the *sliced* history where t crosses t4
                k4 = np.searchsorted(tL, t4, side="right")
                # non-simple segment: [t_hit, t4]
                if k4 > 1:
                    ax.plot(xL[:k4], tL[:k4], color="C3", lw=2.2, ls="--",
                            label="Reflected C⁺ (non-simple)")
                    drew_reflected = True
                # simple segment: [t4, ...]
                ax.plot(xL[max(k4-1,0):], tL[max(k4-1,0):], color="C3", lw=2.2, ls="-",
                        label="Reflected C⁺ (simple)")
                drew_reflected = True
                # point 4 marker
                ax.plot([x4], [t4], marker="o", ms=7, color="C3")
                ax.annotate("Point 4", (x4, t4), xytext=(6, -6),
                            textcoords="offset points", fontsize=9, color="C3")

        if not drew_reflected:
            # fallback: draw the whole post-hit reflected path as a single curve
            ax.plot(xL, tL, color="C3", lw=2.2, label="Leading reflected C⁺")

    # Catch-up marker (front hits contact)
    if catchup is not None:
        tau_front, x_front_contact = catchup
        if (tau_front is not None) and (x_front_contact is not None):
            ax.plot([x_front_contact], [tau_front], marker="*", ms=10, color="C2")
            ax.annotate("Front hits contact", (x_front_contact, tau_front),
                        xytext=(6, 8), textcoords="offset points", fontsize=9, color="C2")

    ax.set_xlim(-L_static_driver*1.05,
                max(0.0, float(x_c_hist[-1]))*1.05 + 0.05*L_static_driver)
    ax.set_ylim(0.0, float(t_end)*1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

if __name__ == "__main__":
    x, p, T, u, x_contact, x_cplus_max, xt = snapshot_profile_over_driver(L_driver, L_static_driver)

    # (your csv + PT/velocity plot calls here)

    plot_reflected_cplus_diagnostics(xt["lead_diag"], point4=xt["point4"], t_on=xt.get("t_on"))

    # --- x–t diagram
    plot_xt_diagram(
        L_static_driver=L_static_driver,
        t_end=xt["t_end"],
        a4=xt["a4"], a4_star_He=xt["a4_star_He"], u_star=xt["u_star"],
        t_hist=xt["t_hist"], uC_hist=xt["uC_hist"],
        t_lead=xt["t_lead"], x_lead=xt["x_lead"],
        point4=xt["point4"],
        catchup=xt["catchup"],
        savepath="xt_diagram.png",
        show=True
    )

    data = np.column_stack([x, p, T, u])
    header = "x[m],p[Pa],T[K],u[m/s]"
    np.savetxt(out_file, data, delimiter=",", header=header, comments="", fmt="%.10e")
    print(f"Wrote {out_file} with {data.shape[0]} rows.")
    # print_cj_equilibrium_mass_fractions(tol=1e-6, top=None)

    plot_pressure_velocity_vs_distance(
        x, p, u,
        x_contact=x_contact,
        x_cplus_rightmost=x_cplus_max,
        title="Driver section snapshot: Pressure & Velocity vs distance",
        savepath="driver_PT_vs_distance.png",
        show=True
    )
