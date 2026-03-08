import numpy as np
import matplotlib.pyplot as plt


def calculate_shock_decay(P1, P42, t, M0, a42, a1, exp_array=None):
    """
    Calculate the shock decay based on the given pressures and time.
    
    Parameters:
    P1 (float): Pressure at time t=0
    P42 (float): Pressure at time t=42
    t (float): Time in seconds
    
    Returns:
    float: Decayed pressure at time t
    """

    L = 16 # m

    beta = 0.814*(P42/P1)**(-0.337) * (a42/a1)**1.75
    alpha = ((np.log10(P42/P1) -15.2)/(42.16))**2 * np.log10(P42/P1) + (a42/a1 - 2.15)/63.17
    delta = (1 + beta*t/alpha)**-alpha

    print(f'alpha = {alpha}, beta = {beta}')

    M = M0  * delta

    x_axis = t * a1 / L

    print(f'Maximum x-axis value: {x_axis.max()}')
    print(f'Minimum x-axis value: {x_axis.min()}')

    
    plt.figure(figsize=(10, 6))
    for entry in exp_array:
        x, y = entry
        plt.plot(x, y, '+')
    plt.plot
    plt.plot(x_axis, M, 'o',label='Shock Decay', markersize=1)
    plt.title('Shock Decay Over Time')
    plt.xlabel('t*a1/L')
    plt.ylabel('Shock Mach Number')
    plt.grid()
    plt.legend()
    plt.show()

    plt.figure(figsize=(10, 6))
    plt.plot(x_axis, delta, label='Decay Constant')
    plt.title('Decay Constant Over Time')
    plt.xlabel('t*a1/L')
    plt.ylabel('Decay Constant (delta)')
    plt.grid()
    plt.legend()
    plt.show()

# t=1 and x=0 start at S23. Therefore, whatever the shock attenuation between s23 and the primary diaphragm is unaccounted for.    

# #Shot 68
# t = np.linspace(0, 0.004, 1000)  # Time from 0 to 42 seconds
# print(f'max t = {t.max()}, min t = {t.min()}')
# us1 = 2632
# P42 = 13.65e6
# P1 = 58e3
# a1 = 347
# a42 = 1251
# M0 = us1/a1
# exp_array = ((0.14436, 6.94), (0.14621, 6.73), (0.1491585, 6.36), (0.1518778, 6.08))
# calculate_shock_decay(P1, P42, t, M0, a42, a1, exp_array=exp_array)   

# Shot 93
t = np.linspace(0, 0.3, 1000)  # Time from 0 to 42 seconds
print(f'max t = {t.max()}, min t = {t.min()}')
us1 = 2785 # Predicted using 0D code and CJ state as driving gas.
P42 = 13.65e6
P1 = 9.0e3
print(f'P42/P1 = {P42/P1:.2f}')
a1 = 343
a42 = 1067
print(f'a42/a1 = {a42/a1:.2f}')
M0 = us1/a1 # Theoretical mach number when driven by CJ state
exp_array = ((1.464985, 8.0), (3.044026, 7.6), (4.65686, 7.4), (6.1945, 7.0), (7.8251, 6.8), (9.53169, 6.4), (10.923179, 6.2))
calculate_shock_decay(P1, P42, t, M0, a42, a1, exp_array=exp_array) 

# #Shot 75
# t = np.linspace(0, 42, 1000)  # Time from 0 to 42 seconds
# us1 = 
# P42 = 
# P1 = 
# a1 = 
# a42 = 0.5  # Example value for a42, adjust as needed
# M0 =     

# #Shot 82
# t = np.linspace(0, 42, 1000)  # Time from 0 to 42 seconds
# us1 = 
# P42 = 
# P1 = 
# a1 = 
# a42 = 0.5  # Example value for a42, adjust as needed
# M0 =   

# #Shot 90
# t = np.linspace(0, 42, 1000)  # Time from 0 to 42 seconds
# us1 = 
# P42 = 
# P1 = 
# a1 = 
# a42 = 0.5  # Example value for a42, adjust as needed
# M0 = 

# # Shot 93
# t = np.linspace(0, 42, 1000)  # Time from 0 to 42 seconds
# us1 = 
# P42 = 
# P1 = 
# a1 = 
# a42 = 0.5  # Example value for a42, adjust as needed
# M0 = 