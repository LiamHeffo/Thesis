
"""
shock_mach_calc.py

Function wrapper around the SDToolbox shock tube demo logic to compute the
incident shock Mach number for a nonreactive driver (gas) and frozen driven gas.

Inputs
------
P1 : float
    Initial pressure in the driven section [Pa]
T1 : float
    Initial temperature in the driven section [K]
P_driver : float
    Initial pressure in the driver section (state 4) [Pa]
T_driver : float
    Initial temperature in the driver section (state 4) [K]
q_driver : str
    Driver gas composition string (e.g., 'He:1.0' or 'C2H2:1 O2:2.5')
driver_mech : str
    Cantera mechanism for the driver gas (e.g., 'Mevel2017.cti')

Returns
-------
float
    Shock Mach number M_shock in the driven gas (based on frozen sound speed at state 1).

Notes
-----
- Driven gas is treated as frozen, with default composition 'N2:1.0 O2:3.76'
  and mechanism 'airNASA9noions.cti', matching the SDToolbox demo.
- Driver is treated as a nonreactive gas (frozen expansion).
- This file intentionally avoids printing and plotting; it returns the Mach number only.

Dependencies
------------
- cantera
- sdtoolbox (thermo, postshock)
- numpy
- scipy (interpolate, optimize)

Based on: SDToolbox "demo_ShockTube" example (Caltech EDL),
lightly adapted to a reusable function.
"""
from __future__ import annotations

import numpy as np
import cantera as ct
from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import PostShock_fr, PostShock_eq, CJspeed
from scipy.interpolate import PchipInterpolator as pchip
from scipy.optimize import fminbound, newton
from scipy.optimize import brentq as _root_solve
import math
from typing import Optional, Literal


def compute_shock_mach( 
    P1: float,
    T1: float,
    P_driver: float,
    T_driver: float,
    u_driver: float,
    q_driver: str,
    driver_mech: str,
    /,
    q_driven: str = "N2:1.0 O2:3.76",
    driven_mech: str = "airNASA9noions.cti",
) -> float:
    """
    Compute the incident shock Mach number in a classic shock tube problem.

    Parameters
    ----------
    P1, T1 : float
        Initial state (pressure [Pa], temperature [K]) of the driven section (state 1).
    P_driver, T_driver : float
        Initial state (pressure [Pa], temperature [K]) of the driver section (state 4).
    q_driver : str
        Driver gas composition string, e.g., 'He:1.0'.
    driver_mech : str
        Cantera mechanism for the driver gas, e.g., 'Mevel2017.cti'.
    q_driven : str, optional
        Driven gas composition string. Default 'N2:1.0 O2:3.76'.
    driven_mech : str, optional
        Cantera mechanism for the driven gas. Default 'airNASA9noions.cti'.

    Returns
    -------
    float
        Shock Mach number M_shock.
    """
    # --------------------- Driven (state 1) ---------------------
    driven_gas = ct.Solution(driven_mech)
    driven_gas.TPX = T1, P1, q_driven

    rho1 = driven_gas.density
    a1 = soundspeed_fr(driven_gas)

    print(f"Driven gas: P1 = {P1*1e-3:.2f} kPa, T1 = {T1:.2f} K")
    print(f"Driven gas density: rho1 = {rho1:.2f} kg/m^3")
    print(f"Driven gas sound speed: a1 = {a1:.2f} m/s")

    # Evaluate post-shock (state 2) along P-u curve for a range of shock speeds
    Ustart = a1 * 1.01
    Ustop = 5 * a1
    Ustep = 5.0
    nsteps = int((Ustop - Ustart) / Ustep)

    a2, P2, T2, rho2, u2, Us = [], [], [], [], [], []
    for U in np.linspace(Ustart, Ustop, num=nsteps):
        shocked_gas = PostShock_fr(U, P1, T1, q_driven, driven_mech)
        a2.append(soundspeed_fr(shocked_gas))
        P2.append(shocked_gas.P)
        T2.append(shocked_gas.T)
        rho2.append(shocked_gas.density)
        w2 = rho1 * U / shocked_gas.density
        u2.append(U - w2)
        Us.append(U)

    # ----------------------- Driver (state 4) -------------------
    # Nonreactive driver, frozen expansion
    driver_gas = ct.Solution(driver_mech)
    driver_gas.TPX = T_driver, P_driver, q_driver

    P4 = driver_gas.P
    T4 = driver_gas.T
    rho4 = driver_gas.density
    print(f"Driver gas: P4 = {P4*1e-6:.2f} MPa, T4 = {T4:.2f} K")
    a3 = [soundspeed_eq(driver_gas)]
    a4 = soundspeed_eq(driver_gas)
    gamma4_eq = a4**2 * rho4 / P4
    u4 = u_driver

    print(f"Driver gas sound speed: a4 = {a4:.2f} m/s")
    u3 = [0.0]

    # Calculating cold-driver-equivalent numbers from Lu:
    pe = P4*(1 + (gamma4_eq - 1)/2*(u4/a4))**(2*gamma4_eq/(gamma4_eq - 1))
    ae = a4*(1 + (gamma4_eq - 1)/2*(u4/a4))
    print('\nState 400 Equivalent')
    print(' pe = %.2f (MPa)' % (pe*10**(-6)))
    print(' ae = %.2f (m/s)' % (ae) )

    def calculate_a4_eqn(T4):
        gas = ct.Solution(driver_mech)
        x = gas.X
        gas.TPX = T4, pe, x
        gas.equilibrate('TP')
        a4_guess = soundspeed_eq(gas)
        return a4_guess

    def T4_eqn(T4):
        return ae - calculate_a4_eqn(T4)

    Te = newton(T4_eqn, 300)
    print(f"Final T4 = {Te:.2f} K")

    # Initial state for expansion computation
    # driver_gas_equivalent = ct.Solution(driver_mech)
    # driver_gas_equivalent.TPX = Te, pe, q_driver
    # rho3 = [driver_gas_equivalent.density]
    # P3 = [driver_gas_equivalent.P]
    # T3 = [driver_gas_equivalent.T]
    # S4 = driver_gas_equivalent.entropy_mass

    rho3 = [driver_gas.density]
    P3 = [driver_gas.P]
    T3 = [driver_gas.T]
    S4 = driver_gas.entropy_mass

    # ---------------- Unsteady expansion along isentrope --------
    vv = 1.0 / rho3[0]
    while u3[-1] < u2[-1]:
        vv = vv * 1.01
        driver_gas.SVX = S4, vv, driver_gas.X
        # print(f'vv = {vv}, P3 = {driver_gas.P}')
        # print(f"u3 = {u3[-1]}, u2_max = {u2[-1]}")
        # Frozen expansion for nonreactive driver
        a3.append(soundspeed_fr(driver_gas))
        P3.append(driver_gas.P)
        T3.append(driver_gas.T)
        rho3.append(driver_gas.density)
        u3.append(
            u3[-1]
            - 0.5
            * (P3[-1] - P3[-2])
            * (1.0 / (rho3[-1] * a3[-1]) + 1.0 / (rho3[-2] * a3[-2]))
        )

    # ------------------- Find intersection (contact) ------------
    P2 = np.asarray(P2)
    u2 = np.asarray(u2)
    P3 = np.asarray(P3)
    u3 = np.asarray(u3)
    T2 = np.asarray(T2)
    a2 = np.asarray(a2)
    rho2 = np.asarray(rho2)
    T3 = np.asarray(T3)
    a3 = np.asarray(a3)
    rho3 = np.asarray(rho3)
    Us = np.asarray(Us)

    iP2 = P2.argsort()
    iP3 = P3.argsort()

    P2_u2_fun = pchip(P2[iP2], u2[iP2])
    u_max = P2_u2_fun(P4)  # not used further but mirrors the demo flow

    pmin = 1.01
    pmax = float(np.max(P2) / P1)

    P2P1_u2_fun = pchip(P2[iP2] / P1, u2[iP2])
    P3P1_u3_fun = pchip(P3[iP3] / P1, u3[iP3])

    def objective(x: float) -> float:
        return (P2P1_u2_fun(x) - P3P1_u3_fun(x)) ** 2

    P_contact = fminbound(objective, pmin, pmax)

    # Shock speed and Mach number
    P2P1_Us_fun = pchip(P2[iP2] / P1, Us[iP2])
    U_shock = float(P2P1_Us_fun(P_contact))
    print(f"Shock speed U_shock = {U_shock:.2f} m/s")
    print(f"Contact pressure P_contact = {P_contact * P1 * 1e-6:.2f} MPa")
    M_shock = U_shock / a1
    return float(M_shock)

def compute_shock_mach_theory(
    P42_over_P1: float,
    gamma1: float,
    gamma42: float,
    a1: float,
    a42: float,
    M42: float = 0.0,
    mode: Literal["forward", "reverse"] = "forward",
    ms_bracket: Optional[tuple[float, float]] = None,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """
    Solve for the initial driven shock Mach number Ms from the detonation-driven
    shock-tube relation (perfect gases), using the equation shown in your excerpt.

    Parameters
    ----------
    P42_over_P1 : float
        Pressure ratio P_42 / P_1 (CJ products vs. driven initial state).
    gamma1 : float
        Ratio of specific heats for the driven gas (state 1).
    gamma42 : float
        Ratio of specific heats for the CJ products (state 42).
    a1 : float
        Sound speed of the driven gas at state 1.
    a42 : float
        Sound speed of the CJ products (state 42).
    M42 : float, optional
        Local Mach number of the flow at state 42, u_42 / a_42. Default 0.
    mode : {'forward','reverse'}
        Sign convention in the denominator: + for forward, − for reverse.
    ms_bracket : (float, float), optional
        Optional search bracket for Ms. Defaults to (1.0001, 20.0).
    tol : float
        Convergence tolerance for the root solve.
    max_iter : int
        Maximum iterations (used by fallback secant method).

    Returns
    -------
    float
        Ms, the initial driven shock Mach number (> 1).

    Notes
    -----
    The equation solved is:

        P42/P1 = [ N(Ms) / D(Ms) ]^( 2*gamma42/(gamma42-1) )

    where:
        N(Ms) = 1 + (2*gamma1/(gamma1+1)) * (Ms^2 - 1)
        D(Ms) = 1 - ((gamma42-1)/(gamma1+1)) * (a1/a42) * (Ms^2 - 1)/Ms
                    ± ((gamma42-1)/2) * M42

    Use + for 'forward', − for 'reverse'.
    """

    if P42_over_P1 <= 0.0:
        raise ValueError("P42_over_P1 must be positive.")


    # Precompute constants
    c1 = 2.0 * gamma1 / (gamma1 + 1.0)
    c2 = (gamma42 - 1.0) / (gamma1 + 1.0) * (a1 / a42)
    # c3 = sign * 0.5 * (gamma42 - 1.0)
    c3 = 0.5 * (gamma42 - 1.0)
    expo = 2.0 * gamma42 / (gamma42 - 1.0)

    target = float(P42_over_P1)
    print(f"Target P42/P1 = {target:.6f}")

    def rhs(Ms: float) -> float:
        # Numerator and denominator of the bracketed term
        Ms2m1 = Ms * Ms - 1.0
        N = 1.0 + c1 * Ms2m1
        D = 1.0 - c2 * (Ms2m1 / Ms) + c3 * M42
        if D <= 0.0:  # physically invalid branch for these parameters
            return math.inf
        return N / (D ** expo)

    # Root function: f(Ms) = rhs(Ms) - target
    def f(Ms: float) -> float:
        return rhs(Ms) - target

    # Bracket for Ms (>1); widen if needed
    lo, hi = ms_bracket or (1.0001, 20.0)

    # If SciPy is available, use a robust bracketing solver
    # Ensure bracketing actually straddles the root; expand if necessary
    flo, fhi = f(lo), f(hi)
    expand = 0
    while (flo * fhi > 0.0) and (expand < 20):
        # Expand upper bound if we're on the same side
        hi *= 1.5
        fhi = f(hi)
        expand += 1
    if flo * fhi > 0.0:
        raise RuntimeError("Could not bracket a root for Ms; check inputs.")
    Ms = _root_solve(f, lo, hi, xtol=tol, rtol=tol, maxiter=1000)
    return float(Ms)

    # # Fallback: simple secant method
    # x0, x1 = lo, hi
    # y0, y1 = f(x0), f(x1)
    # for _ in range(max_iter):
    #     if abs(y1 - y0) < 1e-16:
    #         break
    #     x2 = x1 - y1 * (x1 - x0) / (y1 - y0)
    #     if x2 <= 1.0:
    #         x2 = (x1 + 1.0001) * 0.5  # keep Ms > 1
    #     y2 = f(x2)
    #     if abs(y2) < tol:
    #         return float(x2)
    #     x0, y0, x1, y1 = x1, y1, x2, y2
    # raise RuntimeError("Secant solver did not converge; try different ms_bracket.")

if __name__ == "__main__":
    P1_demo = 700e3
    P42 = 16.8237e6
    gamma1 = 1.4
    gamma42 = 1.6667
    a1 = 343
    a42 = 2.79986e3
    u2 = 1.26885e3
    M42 = u2/a42
    print(f"M42 = {M42:.3f} (u2/a42)")  

    M = compute_shock_mach_theory(
        P42_over_P1=P42 / P1_demo,
        gamma1=gamma1,
        gamma42=gamma42,
        a1=a1, 
        a42=a42,
        M42=M42)
    print(f"Shock Mach number: {M:.2f}")
    print(f"Shock speed: {M*a1:.2f} m/s")

    P4 = 34e6
    M = compute_shock_mach(P1_demo,
                           300.0,
                           P4,
                           300.0,
                           0.0,
                           'He:1.0',
                           'mevel2017.yaml')
    print(f"Shock Mach number (SDToolbox): {M:.2f}")
    print(f"Shock speed (SDToolbox): {M*a1:.2f} m/s")

    # P_ratio = P42 / P1_demo
    # a_ratio = a42 / a1
    # beta_pw = 0.840 * (P_ratio ** (-0.341)) * (a_ratio ** 1.75)
    # alpha_pw = (((math.log10(P_ratio) - 15.16)/42.47) ** 2) * math.log10(P_ratio) + (a_ratio - 1.74)/62.9

    # beta_pw = 0.814 * (P_ratio ** (-0.337)) * (a_ratio ** 1.75)
    # alpha_pw = (((math.log10(P_ratio) - 15.2)/42.16) ** 2) * math.log10(P_ratio) + (a_ratio - 2.15)/63.17

    # print("\nAlpha/Beta (from formula):")
    # print(f"  alpha = {alpha_pw:.6g}")
    # print(f"  beta  = {beta_pw:.6g}")

    # from demo_CJstate_isentrope import compute_cj_state
    # compute_cj_state(
    #     T100=300.0,
    #     P100=50e3,
    #     q100='O2:3 C2H4:1',
    #     mech='Blanquart2018.cti',
    #     filename="cj_state.txt"
    # )
