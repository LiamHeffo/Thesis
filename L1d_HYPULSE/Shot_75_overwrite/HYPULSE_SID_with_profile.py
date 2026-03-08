# HYPULSE M8 Condition

from helper_files.utilities import read_third_row_last_col
from pathlib import Path

config.title = 'HYPULSE_Det_Driver_Test'
det_driver_gm = add_gas_model('lut-65-ar.lua')
driven_gm = add_gas_model('cea-lut-air-version-test.lua')
static_driver_gm = add_gas_model('ideal-helium-gas-model.lua')

# ==== Fill Conditions ====
p1 = 20e3
T1 = 298

# ==== Geometry ====
cdrL = 2.44; ddrL = 10.177; stL = 12.068  # driver length, shock tube length

add_break_point(0.0, 0.01) # start of tube
add_break_point(cdrL+ddrL+stL, 0.01) # end of tube

total_cells = 2e4

# Find the profile file in common locations
_csv_candidates = [Path("driver_profile.csv"), Path("postproc/driver_profile.csv")]
_csv_path = next((p for p in _csv_candidates if p.exists()), None)
if _csv_path is None:
    raise FileNotFoundError("driver_profile.csv not found in current dir or ./postproc/")

xc = read_third_row_last_col(_csv_path)
print(f"[info] xc loaded from {_csv_path}: {xc:.6g} m")

# --- 3) Assemble your gas path.
# You’ll add your ends and downstream slugs as usual. For example:
left_wall   = VelocityEnd(x0=0, vel=0.0)

ncells_helium = int(total_cells * (xc / (cdrL + ddrL + stL)))
helium_gas = GasSlug(p=p1, vel=0.0, T=T1, gmodel_id=static_driver_gm, ncells=ncells_helium)
helium_driver_interface = GasInterface(x0=xc) 

ncells_driver = int(total_cells * ((cdrL + ddrL - xc) / (cdrL + ddrL + stL)))
driver_gas = GasSlug(p=p1, vel=0.0, T=T1, gmodel_id=det_driver_gm, ncells=ncells_driver)
det_driven_interface = GasInterface(x0=cdrL + ddrL) 

ncells_driven = int(total_cells * (stL / (cdrL + ddrL + stL)))
driven_gas = GasSlug(p=p1, vel=0.0, T=T1, gmodel_id=driven_gm, ncells=ncells_driven)

right_wall = VelocityEnd(x0=cdrL+ddrL+stL, vel=0.0) 

print(f"[info] ncells: helium={ncells_helium}, driver={ncells_driver}, driven={ncells_driven}, total={ncells_helium+ncells_driver+ncells_driven}")

# Combine components left-to-right. Insert the driver_components where appropriate.
assemble_gas_path(left_wall, helium_gas, helium_driver_interface, driver_gas, det_driven_interface, driven_gas, right_wall)

# Set some time-stepping parameters
config.dt_init = 1.0e-7
config.max_time = 5e-3
config.max_step = 100000

add_dt_plot(0, 5e-5, 5e-5)

# Specify history locations
S26 = 13.177         # 13.177
S27 = S26 + 2.121    # 15.298
S28 = S27 + 2.216    # 17.514
S29 = S28 + 2.286    # 19.800
S30 = S29 + 1.299    # 21.986

add_history_loc(S26) # loc 0000
add_history_loc(S27) # loc 0001
add_history_loc(S28) # loc 0002
add_history_loc(S29) # loc 0003
add_history_loc(S30) # loc 0004

def add_uniform_history_locs(dx=1, start_offset=1, cdrL=2.44, ddrL=10.177, stL=12.068):
    """Place history locations every dx metres, starting at
    x = cdrL + ddrL + start_offset, up to and including the end of the shock tube (cdrL+ddrL+stL).
    """
    x_start = cdrL + ddrL + float(start_offset)
    x_end = cdrL + ddrL + stL
    if x_start > x_end:
        print(f"[warn] add_uniform_history_locs: start {x_start:.3f} > end {x_end:.3f}; nothing added.")
        return
    n = 0
    x = x_start
    while x <= x_end + 1e-9:  # tiny slack for float roundoff
        add_history_loc(x)
        n += 1
        x += float(dx)
    print(f"[info] Added {n} history locations from {x_start:.3f} to {x_end:.3f} m, step {dx:.3f} m")

# Auto-generate uniform history locations
add_uniform_history_locs(dx=1, start_offset=1, cdrL=cdrL, ddrL=ddrL, stL=stL)

