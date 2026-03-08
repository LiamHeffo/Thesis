# demo_CJstate_isentrope.py  (revised to emit driver_profile.csv)
import cantera as ct
import numpy as np
from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import CJspeed, PostShock_eq
import matplotlib.pyplot as plt

# ---------------- User inputs ----------------
P4 = 6.76e6        # driven initial pressure [Pa] (for mapping)
q4 = 'He:100'      # driven mixture (static driver, used only to build the isentrope)
T4 = 295.0         # driven initial temperature [K] (static driver, used only to build the isentrope)
# ---------------------------------------------
P100 = 0.34e6        # driver initial pressure [Pa]
T100 = 300.0         # driver initial temperature [K]
q100 = 'O2:12 H2:23 Ar:65'  # driver mixture (used only to build the isentrope)
mech = 'Mevel2017.cti'
P1   = 20e3          # driven initial pressure [Pa] (for mapping)
T1   = 300.0         # driven initial temperature [K]
L_tube   = 2.       # total tube length used for timing [m] (pick your real tube length)
L_det_driver = 10.177       # length of driver section to export [m]  <-- match cst.lua geometry
L_static_driver = 2.4         # length of static driver section [m] (pick your real static driver length)
L_driver = L_det_driver + L_static_driver  # total driver length for the snapshot
# ---------------------------------------------
nx       = 4574       # number of x-points to write
out_file = "driver_profile.csv"
# ---------------------------------------------
    
def compute_cj_state(T100, P100, q100, mech, filename="cj_state.txt"):
    gas100 = ct.Solution(mech)
    gas100.TPX = T100, P100, q100
    
    a100_fr = soundspeed_fr(gas100)
    cj_speed = CJspeed(P100, T100, q100, mech)
    gas_cj = PostShock_eq(cj_speed, P100, T100, q100, mech)
    u2 = cj_speed - gas100.density * cj_speed / gas_cj.density  # gas vel behind shock

    # Values to save
    P_cj = gas_cj.P
    T_cj = gas_cj.T
    a_eq = soundspeed_eq(gas_cj)
    rho_cj = gas_cj.density

    gamma42_eq = a_eq**2*rho_cj/P_cj

    # Print for immediate feedback
    print(f"Computed CJ state: P_CJ = {P_cj:.6e} Pa, T_CJ = {T_cj:.2f} K")
    print(f"a_eq = {a_eq:.6f} m/s, cj_speed = {cj_speed:.6f} m/s, u2 = {u2:.6f} m/s")

    # Write results to a file
    with open(filename, "w") as f:
        f.write("P_CJ [Pa],T_CJ [K],a_eq [m/s],cj_speed [m/s],u2 [m/s],gamma42 [m/s]\n")
        f.write(f"{P_cj:.6e},{T_cj:.6f},{a_eq:.6f},{cj_speed:.6f},{u2:.6f},{gamma42_eq:.6f}\n")

    return gas_cj, cj_speed, u2, a100_fr

def integrate_Riemann_on_isentrope(gas_cj, u2, P4, T4=295.0, q4='He:100'):
    """
    March down the CJ-products isentrope and stop when it matches the
    unsteady isentropic expansion of the static He driver.
    Returns:
      s_tab, P_tab, T_tab, u_tab, a_tab   (monotone in s = u + a, from tail to head)
      P400, T400, a400, u400              (products plateau at the contact)
      a4, gamma4, a4_star, T4_star        (He initial + He state at the contact)
    """
    # ---- CJ "head" values ----
    P2 = gas_cj.P; T2 = gas_cj.T; D2 = gas_cj.density; V2 = 1.0/D2
    S2 = gas_cj.entropy_mass
    a2_eq = soundspeed_eq(gas_cj)

    # ---- static driver (He) initial state (4) ----
    gas4 = ct.Solution(mech)
    gas4.TPX = T4, P4, q4
    a4 = soundspeed_fr(gas4)
    rho4 = gas4.density
    gamma4 = a4*a4*rho4/P4   # ideal-gas gamma at (P4,T4)

    # ---- march products isentrope and match to He fan p(u) ----
    npoints = 8000
    V = np.zeros(npoints); P = np.zeros(npoints)
    D = np.zeros(npoints); a = np.zeros(npoints)
    u = np.zeros(npoints); T = np.zeros(npoints)

    V[1]=V2; P[1]=P2; D[1]=D2; a[1]=a2_eq; u[1]=u2; T[1]=T2

    vv = V2; i = 1
    # store driver-side p(u) at previous step for bracketing
    P_drv_prev = P4 * (1.0 - 0.5*(gamma4-1.0)*(u[1]/a4))**(2.0*gamma4/(gamma4-1.0))
    while i < npoints-1:
        i += 1
        vv *= 1.001
        xsp = gas_cj.X
        gas_cj.SVX = S2, vv, xsp
        gas_cj.equilibrate('SV')

        P[i] = gas_cj.P; D[i] = gas_cj.density; V[i]=1.0/D[i]
        T[i] = gas_cj.T;  a[i] = soundspeed_eq(gas_cj)
        # Riemann integral for u (C− invariant)
        u[i] = u[i-1] + 0.5*(P[i]-P[i-1])*(1.0/(D[i]*a[i]) + 1.0/(D[i-1]*a[i-1]))

        # He expansion: p as a function of particle velocity u (centered fan)
        P_drv = P4 * (1.0 - 0.5*(gamma4-1.0)*(u[i]/a4))**(2.0*gamma4/(gamma4-1.0))

        # bracket and stop when product-side p crosses driver-side p
        f_prev = P[i-1] - P_drv_prev
        f_curr = P[i]   - P_drv
        if f_prev * f_curr <= 0.0:
            # linear interpolation to the matching velocity u400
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

    # Build monotone tables for the fan (tail -> head) with s = u + a
    idx = np.arange(1, nfinal+1)
    s_tab = (u[idx] + a[idx])
    order = np.argsort(s_tab)
    s_tab = s_tab[order]
    P_tab = P[idx][order]
    T_tab = T[idx][order]
    u_tab = u[idx][order]
    a_tab = a[idx][order]

    # He state at the contact (left star): from isentropic relations
    # a4* = a4 * (P*/P4)^((γ-1)/(2γ)) ;  T4* = T4 * (a4*/a4)^2
    a4_star = a4 * (P400/P4)**((gamma4-1.0)/(2.0*gamma4))
    T4_star = T4 * (a4_star/a4)**2

    return (s_tab, P_tab, T_tab, u_tab, a_tab,
            P400, T400, a400, u400,
            a4, gamma4, a4_star, T4_star)

def helium_state_from_s(s, P4, T4, a4, gamma4, u_star, a4_star, P_star, T4_star):
    """
    Centered expansion in the static He (left of diaphragm, x<0).
    s = x/t (with diaphragm at x=0). Returns (P,T,u) for a single s.
    Regions:
      s < -a4                         : undisturbed He (4)
      -a4 <= s < u* - a4*            : self-similar fan
      u* - a4* <= s <= u*            : left-star (He plateau) at the contact
    """
    s_head = -a4                 # head of He fan
    s_tail = u_star - a4_star    # tail of He fan (adjacent to contact)

    if s < s_head:
        # undisturbed He (region 4)
        print("He state: undisturbed region (s < -a4)")
        return P4, T4, 0.0

    if s_head <= s < s_tail:
        # inside centered He fan
        a = (2.0*a4 - (gamma4 - 1.0)*s) / (gamma4 + 1.0)
        u = 2.0*(s + a4) / (gamma4 + 1.0)
        P = P4 * (a/a4)**(2.0*gamma4/(gamma4-1.0))
        T = T4 * (a/a4)**2
        return P, T, u

    if s_tail <= s <= u_star:
        # left-star (He plateau) at the contact
        return P_star, T4_star, u_star

    # s > u_star: not helium side; the caller won’t query this branch
    return P_star, T4_star, u_star


def snapshot_profile_over_driver(L_det_driver, L_static_driver):
    """
    Spatial snapshot across the whole driver section (static He on the left of the diaphragm,
    detonation driver on the right). Returns x (shifted so x=0 at the left end of the static driver),
    and fields P, T, u at the chosen time t = L_det_driver / U_CJ.
    """
    # ---- CJ + products plateau from matching ----
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)  # your existing helper
    U_CJ = cj_speed

    # choose t so the shock is at the far end of the detonation driver (x = +L_det_driver)
    t = L_det_driver / U_CJ

    (s_tab, P_tab, T_tab, u_tab, a_tab,
     P400, T400, a400, u400,
     a4, gamma4, a4_star, T4_star) = integrate_Riemann_on_isentrope(gas_cj, u2, P4)
    
    print(f"\n\nComputed isentrope: P400 = {P400*1e-6:.2f} MPa, T400 = {T400:.2f} K, u400 = {u400:.6f} m/s")
    print('Helium fan: s_head = -1010.773003, s_tail = -531.554340, u_star = 359.339158 m/s')

    # ---------- diaphragm-centred grid ----------
    # (static He on [-L_static, 0]; detonation driver on (0, +L_det])
    x_centered = np.linspace(-L_static_driver, L_det_driver, nx)
    s = x_centered / t  # similarity variable ONLY in the centred frame
    print(f"s min/max: {s.min():.6f} / {s.max():.6f} (t={t:.3f}s, U_CJ={U_CJ:.3f}m/s)")

    # allocate outputs (in centred x for now)
    Pout = np.empty_like(x_centered)
    Tout = np.empty_like(x_centered)
    Uout = np.empty_like(x_centered)

    # ---------- LEFT: static He driver ----------
    # everything up to and including the contact is He
    left_mask = s <= u400
    print(f"Left mask: {np.sum(left_mask)} points in the static He driver section.")
    left_idx = np.where(left_mask)[0]
    print(f"Left indices: {left_idx}")
    if left_idx.size:
        for j in left_idx:
            # NOTE: use the actual helium initial temperature T4 (e.g., 295 K)
            Pout[j], Tout[j], Uout[j] = helium_state_from_s(
                s[j], P4, T4, a4, gamma4, u400, a4_star, P400, T4_star
            )

    # ---------- RIGHT: detonation products ----------
    right_mask = ~left_mask
    right_idx = np.where(right_mask)[0]
    if right_idx.size:
        sp = s[right_mask]  # s values for the right-hand side

        # Regions in s:  [u400, u400+a400] plateau; (u400+a400, U_CJ] TZ-fan; (U_CJ, +inf) fresh
        Rplat  = (sp >= u400) & (sp <= (u400 + a400))
        Rfan   = (sp >  (u400 + a400)) & (sp <= U_CJ)
        Rfresh = (sp >  U_CJ)

        # plateau: constant products 'star' state at the contact
        if np.any(Rplat):
            Pout[right_idx[Rplat]] = P400
            Tout[right_idx[Rplat]] = T400
            Uout[right_idx[Rplat]] = u400

        # TZ fan: interpolate in s=x/t using your thermochemically consistent table
        if np.any(Rfan):
            sp_f = sp[Rfan]
            Pout[right_idx[Rfan]] = np.interp(sp_f, s_tab, P_tab)
            Tout[right_idx[Rfan]] = np.interp(sp_f, s_tab, T_tab)
            Uout[right_idx[Rfan]] = np.interp(sp_f, s_tab, u_tab)

        # fresh gas ahead of the shock
        if np.any(Rfresh):
            Pout[right_idx[Rfresh]] = P1
            Tout[right_idx[Rfresh]] = T1
            Uout[right_idx[Rfresh]] = 0.0

    # ---------- shift back to your plotting/saving frame ----------
    # (x=0 at the left end of the static driver, like your previous CSVs)
    x = x_centered + L_static_driver
    return x, Pout, Tout, Uout

def plot_pressure_temperature_vs_distance(x, p, T, *, title="Driver snapshot: P & T vs distance",
                                          savepath=None, show=True):
    fig, ax1 = plt.subplots()
    ax1.set_xlabel("Position x (m)")
    ax1.set_ylabel("Pressure (Pa)")
    ax1.plot(x, p, label="Pressure")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.set_ylabel("Temperature (K)")
    ax2.plot(x, T, label="Temperature", linestyle="--")

    fig.tight_layout()
    plt.title(title)

    if savepath:
        plt.savefig(savepath, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)

def print_cj_equilibrium_mass_fractions(tol=1e-6, top=None):
    """
    Prints equilibrium mass fractions (and mole fractions) for the CJ state.
    Parameters
    ----------
    tol : float
        Only print species with mass fraction > tol.
    top : int or None
        If set, print only the top-N species by mass fraction.
    """
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)

    names = gas_cj.species_names
    Y = gas_cj.Y.copy()
    X = gas_cj.X.copy()

    # sort descending by mass fraction
    order = np.argsort(Y)[::-1]
    if top is not None:
        order = order[:top]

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

if __name__ == "__main__":
    x, p, T, u = snapshot_profile_over_driver(L_driver, L_tube)
    data = np.column_stack([x, p, T, u])
    header = "x[m],p[Pa],T[K],u[m/s]"
    np.savetxt(out_file, data, delimiter=",", header=header, comments="", fmt="%.10e")
    print(f"Wrote {out_file} with {data.shape[0]} rows.")

    print_cj_equilibrium_mass_fractions(tol=1e-6, top=None)  

    plot_pressure_temperature_vs_distance(
        x, p, T,
        title="Driver section snapshot: Pressure & Temperature vs distance",
        savepath="driver_PT_vs_distance.png",
        show=True
    )
