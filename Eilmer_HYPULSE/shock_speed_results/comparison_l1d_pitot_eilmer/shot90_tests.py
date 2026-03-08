from sdtoolbox.thermo import soundspeed_fr, soundspeed_eq
from sdtoolbox.postshock import CJspeed, PostShock_eq
import cantera as ct
from scipy.optimize import newton 

fill_p100 = 59.9
q100 = "H2:30 O2:15 Ar:55"
mech = "mevel2017.yaml"

P100 = 6895*fill_p100
T100 = 295

print(f'P100 = {P100*1e-6:.2f} MPa')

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

gas_cj, cj_speed, u2, a100_fr = compute_cj_state(T100, P100, q100, mech)

PCJ = gas_cj.P
aCJ = soundspeed_eq(gas_cj)
rhoCJ = gas_cj.density
gamma = float(aCJ*aCJ*rhoCJ/PCJ)
uCJ = cj_speed
MCJ = u2 / aCJ

Pe = PCJ * (1 + 0.5*(gamma - 1)*MCJ)**(2*gamma/(gamma - 1))
ae = aCJ * (1 + 0.5*(gamma - 1)*MCJ)

print(f'PCJ = {PCJ*1e-6:.3f} MPa')
print(f'aCJ = {aCJ:.2f} m/s')
print(f'rhoCJ = {rhoCJ:.4f} kg/m3')
print(f'gamma = {gamma}')
print(f'UCJ = {uCJ:.2f} m/s')
print(f'MCJ = {MCJ:.3f}')
print(f'Pe = {Pe*1e-6:.3f} MPa')
print(f'ae = {ae:.2f} m/s')
print(f'Pe/PCJ = {Pe/PCJ:.4f}')

def calculate_a4_eqn(T4):
    x = gas_cj.X
    gas_cj.TPX = T4, Pe, x
    gas_cj.equilibrate('TP')
    a4_guess = soundspeed_eq(gas_cj)
    return a4_guess

def T4_eqn(T4):
    # print('-' * 60)
    # print(f"guessed T4 = {T4} K")
    # print(f"related guessed a4 = {calculate_a4_eqn(T4)} m/s")
    # print(f"actual a4 - guessed a4 = {ae - calculate_a4_eqn(T4)}")
    return ae - calculate_a4_eqn(T4)

Te = newton(T4_eqn, 4000)
print(f"Final T4 = {Te:.2f} K")