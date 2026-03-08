# main.py
import numpy as np
from snapshot import snapshot_profile_over_driver
from plotting import plot_pressure_velocity, plot_xt_diagram, plot_reflected_cplus_diagnostics
from plotting import plot_front_nonsimple_zoom, plot_trailing_tail_nonsimple_zoom
from products import compute_cj_state
from i_o import write_cj_state, write_driver_profile


# ---- your inputs (adjust as needed) ----
P4, T4, q4 = 6.76e6, 295.0, 'He:100'
P100, T100, q100, mech = 0.34e6, 300.0, 'O2:12 H2:23 Ar:65', 'Mevel2017.cti'
P1, T1 = 20e3, 300.0
L_static_driver, L_det_driver = 2.4, 10.177     
nx, CFL = 4600, 0.8

MODE = "detonation"        # or "shock"
U_SHOCK = 1280.0           # [m/s] only used when MODE == "shock"

x, P, T, u, x_contact, x_cplus_max, xt = snapshot_profile_over_driver(
    L_det_driver=L_det_driver, L_static_driver=L_static_driver, nx=nx,
    P4=P4, T4=T4, q4=q4, P100=P100, T100=T100, q100=q100, mech=mech,
    P1=P1, T1=T1, CFL=CFL,
    mode=MODE, U_shock=U_SHOCK
)

if MODE == "detonation":
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)
    write_cj_state("cj_state.txt", gas_cj, cj_speed, u2)

# driver_profile.csv
write_driver_profile("driver_profile.csv", x, P, T, u, x_contact=x_contact)

# ---- plots ----
plot_front_nonsimple_zoom(
    L_static_driver=L_static_driver,
    lead_diag=xt["lead_diag"],
    point4=xt["point4"],
    a4=xt["a4"],
    savepath="front_non_simple_zoom.png",
    show=True,
)

plot_trailing_tail_nonsimple_zoom(
    L_static_driver=L_static_driver,
    tail_diag=xt["tail_diag"],     # new dict from the marcher
    u_star=xt["u_star"],
    a4_star=xt["a4_star_He"],
    savepath="tail_non_simple_zoom.png",
    show=True,
)

plot_pressure_velocity(x, P, u,
    L_static_driver=L_static_driver,
    x_contact=x_contact, x_cplus_rightmost=x_cplus_max,
    title="Driver section snapshot: Pressure & Velocity vs distance",
    savepath="driver_PT_vs_distance.png", show=True
)

plot_xt_diagram(L_static_driver=L_static_driver, t_end=xt["t_end"],
    a4=xt["a4"], a4_star_He=xt["a4_star_He"], u_star=xt["u_star"],
    t_hist=xt["t_hist"], uC_hist=xt["uC_hist"],
    t_lead=xt["t_lead"], x_lead=xt["x_lead"],
    point4=xt["point4"], catchup=xt["catchup"], tail_diag=xt["tail_diag"],
    savepath="xt_diagram.png", show=True
)

plot_reflected_cplus_diagnostics(xt["lead_diag"], point4=xt["point4"], t_on=xt.get("t_on"))
