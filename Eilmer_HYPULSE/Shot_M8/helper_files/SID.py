# SID.py
from pathlib import Path
import numpy as np
from moc.snapshot import snapshot_profile_over_driver
from moc.plotting import (plot_pressure_velocity, plot_xt_diagram,
                          plot_reflected_cplus_diagnostics,
                          plot_front_nonsimple_zoom, plot_trailing_tail_nonsimple_zoom)
from moc.products import compute_cj_state
from moc.i_o import write_cj_state, write_driver_profile
from moc.plotting import plot_temperature_profile


# ---- INPUTS ----
P4, T4, q4 = 60.6e6, 295.0, 'He:100'
P100, T100, q100, mech = 1.22e6, 295.0, 'O2:13.3 H2:26.7 Ar:60', 'mevel2017.yaml'
P1, T1 = 122e3, 295.0
L_static_driver, L_det_driver = 2.44, 9.804
nx, CFL = 4002, 0.5

# Where to save outputs:
postproc = Path.cwd() / "postproc"             # folder in the CWD
# postproc = Path(__file__).resolve().parent / "postproc"   # <— use this to put it next to SID.py
postproc.mkdir(parents=True, exist_ok=True)

MODE = "detonation"        # or "shock"
U_SHOCK = None           # [m/s] only used when MODE == "shock"

x, P, T, u, x_contact, x_cplus_max, xt = snapshot_profile_over_driver(
    L_det_driver=L_det_driver, L_static_driver=L_static_driver, nx=nx,
    P4=P4, T4=T4, q4=q4, P100=P100, T100=T100, q100=q100, mech=mech,
    P1=P1, T1=T1, CFL=CFL,
    mode=MODE, U_shock=U_SHOCK
)

if MODE == "detonation":
    gas_cj, cj_speed, u2, _ = compute_cj_state(T100, P100, q100, mech)
    write_cj_state("cj_state.txt", gas_cj, cj_speed, u2)

# Driver profile CSV (with contact column)
write_driver_profile((postproc / "driver_profile.csv").as_posix(),
                     x, P, T, u, x_contact=x_contact)


plot_temperature_profile(
    x, T,
    L_static_driver=L_static_driver,
    x_contact=x_contact,
    x_cplus_rightmost=x_cplus_max,
    title="Driver section snapshot: Temperature vs distance",
    savepath=(postproc / "driver_T_vs_distance.png").as_posix(),
    show=True,
)

# ---- plots ----
plot_front_nonsimple_zoom(
    L_static_driver=L_static_driver,
    lead_diag=xt["lead_diag"],
    point4=xt["point4"],
    a4=xt["a4"],
    savepath=(postproc / "front_non_simple_zoom.png").as_posix(),
    show=True
)

plot_trailing_tail_nonsimple_zoom(
    L_static_driver=L_static_driver,
    tail_diag=xt["tail_diag"],
    u_star=xt["u_star"],
    a4_star=xt["a4_star_He"],
    savepath=(postproc / "tail_non_simple_zoom.png").as_posix(),
    show=True
)

plot_pressure_velocity(
    x, P, u,
    L_static_driver=L_static_driver,
    x_contact=x_contact, x_cplus_rightmost=x_cplus_max,
    title="Driver section snapshot: Pressure & Velocity vs distance",
    savepath=(postproc / "driver_PT_vs_distance.png").as_posix(),
    show=True
)

plot_xt_diagram(
    L_static_driver=L_static_driver, t_end=xt["t_end"],
    a4=xt["a4"], a4_star_He=xt["a4_star_He"], u_star=xt["u_star"],
    t_hist=xt["t_hist"], uC_hist=xt["uC_hist"],
    t_lead=xt["t_lead"], x_lead=xt["x_lead"],
    point4=xt["point4"], catchup=xt["catchup"], tail_diag=xt["tail_diag"],
    savepath=(postproc / "xt_diagram.png").as_posix(), show=True
)

plot_reflected_cplus_diagnostics(
    xt["lead_diag"], point4=xt["point4"], t_on=xt.get("t_on"),
    savepath=(postproc / "cplus_diagnostics.png").as_posix()
)
