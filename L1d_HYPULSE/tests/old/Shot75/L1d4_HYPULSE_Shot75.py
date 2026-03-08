# sod.py
# HYPULSE Shot 70

from HYPULSE_driver import HYPULSE_driver_equivalentconditions

config.title = 'HYPULSE_Det_Driver_Test'
driver_gm = add_gas_model('lut-65-ar.lua')
driven_gm = add_gas_model('cea-lut-air-version-test.lua')

# conditions from Table 3 in Lu and Marren HYPULSE chapter (except temp whcih we are messing with) M8 condition

		# COLD DRIVER:
q4 = 'HE:100'
p4 = 6.76e6 # Pa,
T4 = 300 # K
p4_p100 = 19.72

		# DETONATION DRIVER:
q100 = 'O2:12 H2:23 Ar:65'
p100 = p4/p4_p100 # Pa, this is the detonation driver pressure
T100 = 300 # K

p400, T400, p4CJ, T4CJ = HYPULSE_driver_equivalentconditions(p4, T4, q4, p100, T100, q100)  # Equivalent Conditions

p100_p1 = 17.14
p1 = p100/p100_p1 # Pa

# Create the gas-path.
# Define the tube walls.
add_break_point(0.0, 0.01)
add_break_point(3.0, 0.01)
left_wall = VelocityEnd(x0=0.0, vel=0.0)
driver_gas = GasSlug(p=p400, vel=0.0, T=T400, gmodel_id=driver_gm, ncells=200)

interface = GasInterface(x0=9.804) # Location of the diaphragm

driven_gas = GasSlug(p=p1, vel=0.0, T=278.7, gmodel_id=driven_gm, ncells=100)

right_wall = VelocityEnd(x0=9.804 + 12.068, vel=0.0) # Details from Tables 2 and 3 in Lu and Marren HYPULSE chapter
assemble_gas_path(left_wall, driver_gas, interface, driven_gas, right_wall)

# Set some time-stepping parameters
config.dt_init = 1.0e-7
config.max_time = 30e-3
config.max_step = 100000

add_dt_plot(0, 1e-4, 5e-5)

# Specify history locations
S26 = 10.804
S27 = S26+2.210
S28 = S27+2.286
S29 = S28 + 2.286
S30 = S29 + 2.286
S31 = S30 + 1.295

add_history_loc(S26) # S26
add_history_loc(S27) # S27
add_history_loc(S28) # S28
add_history_loc(S29) # S29
add_history_loc(S30) # S30
add_history_loc(S31)
