# moc/i_o.py
import numpy as np
from sdtoolbox.thermo import soundspeed_eq

def write_cj_state(path, gas_cj, cj_speed, u2):
    """
    Create 'cj_state.txt' with the same header/field order as your example.
    Header (must match exactly):
      P_CJ [Pa],T_CJ [K],a_eq [m/s],cj_speed [m/s],u2 [m/s],gamma42 [m/s]
    """
    a_eq = soundspeed_eq(gas_cj)                         # equilibrium a at CJ
    gamma_eq = (a_eq * a_eq * gas_cj.density) / gas_cj.P # γ = a^2 ρ / p

    header = "P_CJ [Pa],T_CJ [K],a_eq [m/s],cj_speed [m/s],u2 [m/s],gamma42 [m/s]"
    row = [gas_cj.P, gas_cj.T, a_eq, cj_speed, u2, gamma_eq]

    with open(path, "w") as f:
        f.write(header + "\n")
        f.write(",".join(f"{v:.6e}" for v in row) + "\n")


def write_driver_profile(path, x, p, T, u, *, x_contact):
    """
    Write the driver snapshot in CSV with an extra column for the contact location.
    Header (no leading '#'):
        x[m],p[Pa],T[K],u[m/s],x_contact[m]

    Notes:
    - x_contact is a scalar at this snapshot; we repeat it down the column.
    - Values are written in scientific notation with 10 decimals.
    """
    x = np.asarray(x); p = np.asarray(p); T = np.asarray(T); u = np.asarray(u)
    xc_col = np.full_like(x, float(x_contact), dtype=float)
    data = np.column_stack([x, p, T, u, xc_col])
    header = "x[m],p[Pa],T[K],u[m/s],x_contact[m]"
    np.savetxt(path, data, delimiter=",", header=header, comments="", fmt="%.10e")
