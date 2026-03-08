# moc/products.py
import numpy as np
import cantera as ct
from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import CJspeed, PostShock_eq

class ProductsIsentrope:
    """
    Tabulates the CJ-products isentrope and exposes:
      phi(P) = u_star - u(P)    [so phi(P*) = 0],
      P(phi), a(P), T(P).
    """
    def __init__(self, P, T, a, u, P_star, u_star):
        P = np.asarray(P); T = np.asarray(T)
        a = np.asarray(a); u = np.asarray(u)
        order = np.argsort(P)     # make monotone in P
        self.P = P[order]; self.T = T[order]
        self.a = a[order]; self.u = u[order]
        # reference integral (phi=0 at plateau)
        self.phi = self.u - u_star
        self.P_star = P_star; self.u_star = u_star

    def phi_of_P(self, P):        return np.interp(P, self.P, self.phi)
    def P_of_phi(self, phi):      return np.interp(phi, self.phi, self.P)
    def a_of_P(self, P):          return np.interp(P, self.P, self.a)
    def T_of_P(self, P):          return np.interp(P, self.P, self.T)

def compute_cj_state(T100, P100, q100, mech):
    """
    CJ equilibrium state behind the detonation; also returns u2 (gas velocity
    behind the shock in lab frame) and CJ speed.
    """
    gas100 = ct.Solution(mech); gas100.TPX = T100, P100, q100
    a100_fr = soundspeed_fr(gas100)  # unused but useful for checks
    cj_speed = CJspeed(P100, T100, q100, mech)
    gas_cj = PostShock_eq(cj_speed, P100, T100, q100, mech)
    u2 = cj_speed - gas100.density * cj_speed / gas_cj.density
    return gas_cj, cj_speed, u2, a100_fr

# === NON-DETONATION (SHOCK) SUPPORT ==========================================
def compute_shock_state(T1, P1, q1, mech, U_shock):
    """
    Standard (non-detonation) normal-shock setup into the driven gas.

    Inputs
    ------
    T1, P1, q1, mech : initial driven-gas state and mechanism
    U_shock          : shock speed [m/s] into quiescent driven gas

    Returns
    -------
    gas_ps   : Cantera state just behind the (equilibrium) shock
    U_shock  : echo of input shock speed
    u2       : post-shock gas velocity in *lab* frame
    a2_eq    : equilibrium sound speed behind the shock
    """
    gas1 = ct.Solution(mech); gas1.TPX = T1, P1, q1
    gas_ps = PostShock_eq(U_shock, P1, T1, q1, mech)  # SDToolbox helper


    rho1 = gas1.density
    rho2 = gas_ps.density

    # Mass conservation across a shock: ρ1(Us - u1) = ρ2(Us - u2).
    # For u1 = 0 (quiescent upstream): ρ1 Us = ρ2 (Us - u2) ⇒ u2 = Us(1 - ρ1/ρ2).
    u2 = float(U_shock) * (1.0 - float(rho1)/float(rho2))

    a2_eq = soundspeed_eq(gas_ps)
    return gas_ps, float(U_shock), float(u2), float(a2_eq)


def products_isentrope_around_state(gas_ref, u_star, *,
                                    P_min_factor=0.60, P_max_factor=1.50,
                                    n_each=1800, mech='airNASA9ions.yaml'):
    """
    Build a *local* products isentrope centered on a reference state (e.g. the
    post-shock plateau), so we can propagate small-amplitude transmitted C⁺ waves
    into the driven gas without invoking a Taylor fan.

    We tabulate along constant entropy S=X: SV-equilibrate while varying V
    around the reference state to cover a pressure range
    [P_ref*P_min_factor, P_ref*P_max_factor].

    Returns
    -------
    iso : ProductsIsentrope  (phi(P), P(phi), a(P), T(P) with phi = u - u_star)
    a_ref, P_ref, T_ref : convenience outputs for the reference plateau
    """
    # Reference (plateau) state
    P_ref = float(gas_ref.P)
    T_ref = float(gas_ref.T)
    D_ref = float(gas_ref.density)
    V_ref = 1.0 / D_ref
    S_ref = float(gas_ref.entropy_mass)
    X_ref = gas_ref.X.copy()
    a_ref = float(soundspeed_eq(gas_ref))

    # We will march in V both directions (compression & expansion).
    # Build two legs, then stitch and sort by P for monotone tables.
    def leg(mult, steps):
        V = np.empty(steps+1); P = np.empty(steps+1)
        T = np.empty(steps+1); a = np.empty(steps+1)
        u = np.empty(steps+1)
        V[0] = V_ref; P[0] = P_ref; T[0] = T_ref; a[0] = a_ref; u[0] = u_star
        vv = V_ref
        for i in range(1, steps+1):
            vv *= mult          # mult>1 ⇒ expansion; mult<1 ⇒ compression
            # print(f"X_ref = {X_ref}")
            # print(f"gas_ref = {gas_ref}, gas_ref.name={gas_ref.name}")
            gas = ct.Solution(mech); gas.X = X_ref
            gas.SVX = S_ref, vv, X_ref
            gas.equilibrate('SV')   # on the same isentrope
            V[i] = vv
            P[i] = gas.P
            T[i] = gas.T
            a[i] = soundspeed_eq(gas)
            # du = ∫ dP / (ρ a) along isentrope  (trapezoid in P)
            inv_rho_a_now = 1.0 / (gas.density * a[i])
            inv_rho_a_prv = 1.0 / ( (1.0/V[i-1]) * a[i-1] )
            u[i] = u[i-1] + 0.5*(P[i] - P[i-1])*(inv_rho_a_now + inv_rho_a_prv)
        return P, T, a, u

    # Expansion leg (down to ~P_min_factor * P_ref)
    mult_exp = np.power(P_min_factor, -1.0/n_each)  # >1 ⇒ V↑ ⇒ P↓ over n_each steps
    P_e, T_e, a_e, u_e = leg(mult_exp, n_each)

    # Compression leg (up to ~P_max_factor * P_ref)
    mult_cmp = np.power(P_max_factor, -1.0/n_each)  # <1 ⇒ V↓ ⇒ P↑
    P_c, T_c, a_c, u_c = leg(mult_cmp, n_each)

    # Stitch (drop one duplicate center) and sort by P
    P_tab = np.concatenate([P_e[::-1], P_c[1:]])
    T_tab = np.concatenate([T_e[::-1], T_c[1:]])
    a_tab = np.concatenate([a_e[::-1], a_c[1:]])
    u_tab = np.concatenate([u_e[::-1], u_c[1:]])

    iso = ProductsIsentrope(P_tab, T_tab, a_tab, u_tab, P_star=P_ref, u_star=u_star)
    return iso, a_ref, P_ref, T_ref


def integrate_isentrope_from_postshock(gas_ps, u2, P4, *,
                                       T4=295.0, q4='HE:100', mech='Burke2012.yaml'):
    """
    Non-detonation counterpart to 'integrate_Riemann_on_isentrope':
    - No Taylor fan in products; the products baseline is a *plateau* between
      the contact and shock.
    - We still build a local products isentrope around the *post-shock* plateau
      so the transmitted reflected C⁺ can be mapped into the driven gas.

    Returns
    -------
    s_tab, P_tab, T_tab, u_tab, a_tab : kept tiny (no baseline fan; we return
                                        a single point so R_fan stays empty)
    P_star, T_star, a_star, u_star     : plateau on the products side
    a4, gamma4, a4_star, T4_star       : He initial & plateau properties
    prod_iso                            : ProductsIsentrope (local, around plateau)
    """
    # Products (driven) plateau equals the post-shock state:
    P_star = float(gas_ps.P)
    T_star = float(gas_ps.T)
    a_star = float(soundspeed_eq(gas_ps))
    u_star = float(u2)

    # Helium properties and their plateau via isentropic match to P_star
    gas4 = ct.Solution(mech); gas4.TPX = T4, P4, q4
    a4 = soundspeed_fr(gas4); rho4 = gas4.density
    gamma4 = float(a4*a4*rho4/P4)

    # He plateau from isentropic relation: P ∝ a^(2γ/(γ−1))
    #   => a4_star = a4 (P*/P4)^((γ−1)/(2γ)),  T4* = T4 (a4*/a4)^2
    a4_star = float(a4) * (P_star/float(P4))**((gamma4-1.0)/(2.0*gamma4))
    T4_star = float(T4) * (a4_star/float(a4))**2

    # Local products isentrope (for transmitted C+ only)
    # print(f"gas_ps = {gas_ps}, gas_ps.name={gas_ps.name}")
    # print(f"gas_ps.X = {gas_ps.X}")
    prod_iso, a_ref, P_ref, T_ref = products_isentrope_around_state(gas_ps, u_star)

    # No baseline products fan: return a one-point "tabulation" at s = u* + a*
    s_tab = np.array([u_star + a_star])
    P_tab = np.array([P_star]); T_tab = np.array([T_star])
    u_tab = np.array([u_star]); a_tab = np.array([a_star])

    return (s_tab, P_tab, T_tab, u_tab, a_tab,
            P_star, T_star, a_star, u_star,
            float(a4), float(gamma4), float(a4_star), float(T4_star), prod_iso)


def integrate_Riemann_on_isentrope(gas_cj, u2, P4, *, T4=295.0, q4='He:100', mech='Mevel2017.cti'):
    """
    March along the products isentrope and match to the He centred fan.
    Returns:
      tables (s,P,T,u,a) over the Taylor fan,
      plateau state (P*,T*,a*,u*),
      He properties (a4,gamma4,a4*,T4*).
    """
    from sdtoolbox.thermo import soundspeed_eq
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
            u_star = u[i-1] + w*(u[i] - u[i-1])
            P_star = P[i-1] + w*(P[i] - P[i-1])
            a_star = a[i-1] + w*(a[i] - a[i-1])
            T_star = T[i-1] + w*(T[i] - T[i-1])
            nfinal = i; break
        P_drv_prev = P_drv
    else:
        raise RuntimeError("Matching to He expansion failed.")

    idx = np.arange(1, nfinal+1)
    s_tab = (u[idx] + a[idx])
    order = np.argsort(s_tab)
    s_tab = s_tab[order];  P_tab = P[idx][order]
    T_tab = T[idx][order]; u_tab = u[idx][order]; a_tab = a[idx][order]

    a4_star = a4 * (P_star/P4)**((gamma4-1.0)/(2.0*gamma4))
    T4_star = T4 * (a4_star/a4)**2

    iso = ProductsIsentrope(P_tab, T_tab, a_tab, u_tab, P_star, u_star)
    return (s_tab, P_tab, T_tab, u_tab, a_tab,
            P_star, T_star, a_star, u_star,
            a4, gamma4, a4_star, T4_star, iso)
