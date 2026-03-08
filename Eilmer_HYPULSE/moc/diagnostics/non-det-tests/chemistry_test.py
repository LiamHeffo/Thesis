from pathlib import Path
import numpy as np
from moc.products import compute_shock_state



# ---- INPUTS ----
P4, T4, q4 = 34e6, 300.0, 'HE:100'
P100, T100, q100 = 700e3, 300.0, 'O2:21 N2:79'
U_shock = 1060          # [m/s]

mech_list = ['Burke2012.yaml', 'mevel2017.yaml', 'airNASA9ions.yaml']

for mech in mech_list:
    print(f'\nUsing mechanism: {mech}')
    gas_ps, U_wave, u2, _ = compute_shock_state(T100, P100, q100, mech, U_shock)
    print(f'Post-shock state: P2={gas_ps.P/1e6:.6g} MPa, T2={gas_ps.T:.6g} K, u2={u2:.3f} m/s')
    print(f'gas_ps.X = {gas_ps.X}')


