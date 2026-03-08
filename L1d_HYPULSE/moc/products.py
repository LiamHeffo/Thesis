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
