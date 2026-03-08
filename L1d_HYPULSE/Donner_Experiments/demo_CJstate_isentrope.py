# demo_CJstate_isentrope.py  (revised to emit driver_profile.csv)
import cantera as ct
import numpy as np
from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import CJspeed, PostShock_eq, PostShock_fr
import matplotlib.pyplot as plt

# ---------------- User inputs ----------------
P100 = 50e3        # driver initial pressure [Pa]
T100 = 300.0         # driver initial temperature [K]
q100 = 'O2:3 C2H4:1'  # driver mixture (used only to build the isentrope)
mech = 'Blanquart2018.cti'
P1   = 5e3          # driven initial pressure [Pa] (for mapping)
T1   = 300.0         # driven initial temperature [K]
L_tube   = 0.5       # total tube length used for timing [m] (pick your real tube length)
L_driver = 0.5       # length of driver section to export [m]  <-- match cst.lua geometry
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

def integrate_Riemann_on_isentrope(gas_cj, u2):
    # Build the isentrope from the CJ state and keep tables for s, P, T, u, a
    P2 = gas_cj.P; T2 = gas_cj.T; D2 = gas_cj.density; V2 = 1.0/D2
    S2 = gas_cj.entropy_mass
    a2_eq = soundspeed_eq(gas_cj)
    
    npoints = 200
    V  = np.zeros(npoints); P  = np.zeros(npoints)
    D  = np.zeros(npoints); a  = np.zeros(npoints)
    u  = np.zeros(npoints); T  = np.zeros(npoints)
    V[1]=V2; P[1]=P2; D[1]=D2; a[1]=a2_eq; u[1]=u2; T[1]=T2

    vv = V2; i = 1
    while u[i] > 0 and i < npoints-1:
        i += 1
        vv *= 1.01
        xsp = gas_cj.X
        gas_cj.SVX = S2, vv, xsp
        gas_cj.equilibrate('SV')
        P[i] = gas_cj.P; D[i] = gas_cj.density; V[i]=1.0/D[i]
        T[i] = gas_cj.T;  a[i] = soundspeed_eq(gas_cj)
        u[i] = u[i-1] + 0.5*(P[i]-P[i-1])*(1.0/(D[i]*a[i]) + 1.0/(D[i-1]*a[i-1]))

    nfinal = i
    # Plateau interpolation
    P400 = P[nfinal] + u[nfinal]*(P[nfinal-1]-P[nfinal])/(u[nfinal-1]-u[nfinal])
    a400 = a[nfinal] + u[nfinal]*(a[nfinal-1]-a[nfinal])/(u[nfinal-1]-u[nfinal])
    V400 = V[nfinal] + u[nfinal]*(V[nfinal-1]-V[nfinal])/(u[nfinal-1]-u[nfinal])
    T400 = T[nfinal] + u[nfinal]*(T[nfinal-1]-T[nfinal])/(u[nfinal-1]-u[nfinal])

    a[nfinal] = a400; V[nfinal]=V400; T[nfinal]=T400; u[nfinal]=0.0

    idx = np.arange(1, nfinal+1)
    s_tab = (u[idx] + a[idx])   # Riemann invariant s = u + a
    order = np.argsort(s_tab)
    return (s_tab[order], P[idx][order], T[idx][order], u[idx][order], a[idx][order],
            P400, T400, a400)

def snapshot_profile_over_driver(L_driver, L_tube):
    gas_cj, cj_speed, u2, a100_fr = compute_cj_state(T100, P100, q100, mech)
    U_CJ = u2 + soundspeed_eq(gas_cj)     # characteristic speed at the shock
    t = L_driver / U_CJ                     # snapshot time
    s_tab, P_tab, T_tab, u_tab, a_tab, P400, T400, a400 = integrate_Riemann_on_isentrope(gas_cj, u2)

    x = np.linspace(0.0, L_driver, nx)
    s = x / t  # self-similar variable
    Pout = np.empty_like(x); Tout = np.empty_like(x); Uout = np.empty_like(x)

    # Regions: R3 plateau (s < a400), R1 pre-shock (s > U_CJ), R2 fan
    R3 = s < a400
    R1 = s > U_CJ
    R2 = ~(R1 | R3)

    Pout[R3] = P400;      Tout[R3] = T400;      Uout[R3] = 0.0
    Pout[R1] = P1;        Tout[R1] = T1;        Uout[R1] = 0.0
    if np.any(R2):
        Pout[R2] = np.interp(s[R2], s_tab, P_tab)
        Tout[R2] = np.interp(s[R2], s_tab, T_tab)
        Uout[R2] = np.interp(s[R2], s_tab, u_tab)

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
