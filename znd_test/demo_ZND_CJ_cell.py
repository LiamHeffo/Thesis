"""
Shock and Detonation Toolbox Demo Program

Computes ZND and CV models of detonation with the shock front
traveling at the CJ speed.  Evaluates various measures of the reaction
zone thickness and exothermic pulse width, effective activation energy
and Ng stability parameter. 
 
################################################################################
Theory, numerical methods and applications are described in the following report:

SDToolbox - Numerical Tools for Shock and Detonation Wave Modeling,
Explosion Dynamics Laboratory, Contributors: S. Browne, J. Ziegler,
N. Bitter, B. Schmidt, J. Lawson and J. E. Shepherd, GALCIT
Technical Report FM2018.001 Revised January 2021.

Please cite this report and the website if you use these routines. 

Please refer to LICENCE.txt or the above report for copyright and disclaimers.

http://shepherd.caltech.edu/EDL/public/sdt/SD_Toolbox/

################################################################################ 
Updated August 2018 - Revised 1/19/2019 to correct Ng Chi parameter definition
Tested with: 
    Python 3.5 and 3.6, Cantera 2.3 and 2.4
Under these operating systems:
    Windows 8.1, Windows 10, Linux (Debian 9)
"""
from sdtoolbox.postshock import CJspeed, PostShock_fr, PostShock_eq
from sdtoolbox.znd import zndsolve
from sdtoolbox.cv import cvsolve

import cantera as ct
import numpy as np
import matplotlib.pyplot as plt
import os  # Add this import for handling file paths

def znd_plot(znd_output, xscale='linear', maxx=None,
             major_species=None, minor_species=None, show=True, save_folder=None):
    """
    Creates four plots from the solution to a ZND detonation (in sdtoolbox.znd.zndsolve):
    Temperature, pressure, Mach number, and thermicity vs. distance.
    Optionally, also creates plots of species mass fraction vs. time, for given lists
    of major or minor species. If major_species='All', all species will be plotted together.
    
    FUNCTION SYNTAX:
        znd_plot(znd_output)
        
    INPUT:
        znd_output: dictionary of outputs produced by sdtoolbox.znd.zndsolve.
        
    OPTIONAL INPUT:
        xscale: 'linear' or 'log' -- how to scale the x-axis
        
        maxt: Maximum distance to plot to on the x-axis. By default, determined internally.
        
        show: Whether to display the figures. Defaults to 'True', but can set to 'False'
              if the user wants to return the figure handles to make further modifications
              before displaying.

        major_species, minor_species: lists of species names defined by the user as
                                      major or minor. Creates additional plots of mass
                                      fraction of each given species. Names need to match
                                      those in the Cantera model being used, and need to be
                                      capitalized (e.g. AR for argon). Unmatched names will
                                      be ignored for plotting, and a message displayed.
                                      major_species='All' gives all species.

        save_folder: Path to the folder where figures will be saved. If None, figures
                     will be saved in the current working directory.
        
    OUTPUT:
        List of figure handles: [temperature, pressure, Mach, 
                                 thermicity, {major species}, {minor species}]
    """

    k = znd_output['T'].argmax()
    
    if maxx is None:
        if znd_output['time'][k] == 0 and 'ind_len_ZND' in znd_output:
            maxx = znd_output['ind_len_ZND']*5
        else:
            maxx = znd_output['distance'][k]
    
    if xscale == 'linear':
        minx = 0
    elif xscale == 'log':
        minx = 1e-6

    # Ensure the save folder exists
    if save_folder:
        os.makedirs(save_folder, exist_ok=True)

    # Temperature as a function of position
    figT = plt.figure()
    plt.plot(znd_output['distance'], znd_output['T'])
    plt.xlabel('Distance (m)')
    plt.ylabel('Temperature (K)')
    plt.xscale(xscale)
    plt.xlim((minx, maxx))
    if xscale == 'linear':
        plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    plt.tight_layout()
    if save_folder:
        plt.savefig(os.path.join(save_folder, 'ZND_T.png'), dpi=800)

    # Pressure as a function of position
    figP = plt.figure()
    plt.plot(znd_output['distance'], znd_output['P'])
    plt.xlabel('Distance (m)')
    plt.ylabel('Pressure (Pa)')
    plt.xscale(xscale)
    plt.xlim((minx, maxx))
    if xscale == 'linear':
        plt.ticklabel_format(style='sci', axis='both', scilimits=(0, 0))
    plt.tight_layout()
    if save_folder:
        plt.savefig(os.path.join(save_folder, 'ZND_P.png'), dpi=800)

    # Mach number as a function of position
    figM = plt.figure()
    plt.plot(znd_output['distance'], znd_output['M'])
    plt.xlabel('Distance (m)')
    plt.ylabel('Mach number')
    plt.xscale(xscale)
    plt.xlim((minx, maxx))
    if xscale == 'linear':
        plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    plt.tight_layout()
    if save_folder:
        plt.savefig(os.path.join(save_folder, 'ZND_M.png'), dpi=800)

    # Thermicity as a function of position
    figS = plt.figure()
    plt.plot(znd_output['distance'], znd_output['thermicity'])
    plt.xlabel('Distance (m)')
    plt.ylabel('Thermicity (1/s)')
    plt.xscale(xscale)
    plt.xlim((minx, maxx))
    if xscale == 'linear':
        plt.ticklabel_format(style='sci', axis='both', scilimits=(0, 0))
    plt.tight_layout()
    if save_folder:
        plt.savefig(os.path.join(save_folder, 'ZND_thermicity.png'), dpi=800)

    figs = [figT, figP, figM, figS]

    if major_species is not None:
        if major_species == 'All':
            major_species = znd_output['gas1'].species_names
        major_k = []
        major_labels = []
        for s in major_species:
            if s in znd_output['gas1'].species_names:
                major_k.append(znd_output['gas1'].species_index(s))
                major_labels.append(s)
            else:
                print(s + ' is not a species in the current gas model.')
        if major_k:
            figMaj = plt.figure()
            plt.semilogy(znd_output['distance'], znd_output['species'].T[:, major_k])
            plt.xscale(xscale)
            plt.xlim((minx, maxx))
            plt.xlabel('Distance (m)')
            plt.ylabel('Species mass fraction')
            plt.legend(major_labels, loc='center left', bbox_to_anchor=(1, 0.5),
                       ncol=max(len(major_labels) // 10, 1))
            if xscale == 'linear':
                plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
            plt.tight_layout()
            if save_folder:
                plt.savefig(os.path.join(save_folder, 'ZND_major_species.png'), dpi=800)
            figs.append(figMaj)

    if minor_species is not None:
        minor_k = []
        minor_labels = []
        for s in minor_species:
            if s in znd_output['gas1'].species_names:
                minor_k.append(znd_output['gas1'].species_index(s))
                minor_labels.append(s)
            else:
                print(s + ' is not a species in the current gas model.')
        if minor_k:
            figMin = plt.figure()
            plt.semilogy(znd_output['distance'], znd_output['species'].T[:, minor_k])
            plt.xscale(xscale)
            plt.xlim((minx, maxx))
            plt.xlabel('Distance (m)')
            plt.ylabel('Species mass fraction')
            plt.legend(minor_labels, loc='center left', bbox_to_anchor=(1, 0.5),
                       ncol=max(len(minor_labels) // 10, 1))
            if xscale == 'linear':
                plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
            plt.tight_layout()
            if save_folder:
                plt.savefig(os.path.join(save_folder, 'ZND_minor_species.png'), dpi=800)
            figs.append(figMin)

    if show:
        plt.show()
    return figs

def znd_fileout(fname,znd_output):
    """
    Creates 2 formatted text files to store the output of the solution to a ZND
    detonation (from sdtoolbox.znd.zndsolve). Includes a timestamp of when the file was created,
    input conditions, and tab-separated columns of output data.
    
    FUNCTION SYNTAX:
        znd_fileout(fname,znd_output)
        
    INPUT:
        fname: filename (appended by detonation velocity and '_znd' or '_znd2') (str)
        znd_output: dictionary of outputs produced by sdtoolbox.znd.zndsolve.
        
    OUTPUT:
        (none, but generates files)
    """
    import datetime
    from cantera import one_atm

    P1 = znd_output['gas1'].P
    T1 = znd_output['gas1'].T
    r1 = znd_output['gas1'].density
    
    U1 = znd_output['U1']

    fid = open(fname+'_'+str(U1)+'_znd.txt','w')
    d = datetime.date.today().strftime("%B %d, %Y")

    P = P1/one_atm

    fid.write('# ZND: DETONATION STRUCTURE CALCULATION\n')
    fid.write('# CALCULATION RUN ON %s\n\n' % d)
	
    fid.write('# INITIAL CONDITIONS\n')
    fid.write('# TEMPERATURE (K) %4.1f\n' % T1)
    fid.write('# PRESSURE (atm) %2.1f\n' % P)
    fid.write('# DENSITY (kg/m^3) %1.4e\n' % r1)
	
    fid.write('# SHOCK SPEED (m/s) %5.2f\n\n' % U1)
	
    fid.write('# Induction Times\n')
    fid.write('# Time to Peak Thermicity =   %1.4e s\n' % znd_output['ind_time_ZND'])
    fid.write('# Distance to Peak Thermicity =   %1.4e m\n' % znd_output['ind_len_ZND'])

    fid.write('\n# Exothermic/Reaction Times\n')
    fid.write('# Exothermic Pulse Time =   %1.4e s\n' % znd_output['exo_time_ZND'])
    fid.write('# Exothermic Pulse Distance =   %1.4e m\n' % znd_output['exo_len_ZND'])
	
    fid.write('# REACTION ZONE STRUCTURE\n\n')
	
    fid.write('# THE OUTPUT DATA COLUMNS ARE:\n')
    fid.write('Variables = "Distance (m)", "Mach Number", "Time (s)", "Pressure (Pa)", "Temperature (K)", "Density (kg/m^3)", "Thermicity (1/s)"\n')
	
   
    for val in zip(znd_output['distance'],znd_output['M'],znd_output['time'],znd_output['P'],
                   znd_output['T'],znd_output['rho'],znd_output['thermicity']):
        fid.write('%14.5e \t %14.5e \t %14.5e \t %14.5e \t %14.5e \t %14.5e \t %14.5e\n' % val)
	
    fid.close()
	
    fid = open(fname+'_'+str(U1)+'_znd2.txt','w')

    fid.write('# ZND: DETONATION STRUCTURE CALCULATION\n')
    fid.write('# CALCULATION RUN ON %s\n\n' % d)

    fid.write('# INITIAL CONDITIONS\n')
    fid.write('# TEMPERATURE (K) %4.1f\n' % T1)
    fid.write('# PRESSURE (atm) %2.1f\n' % P)
    fid.write('# DENSITY (kg/m^3) %1.4e\n' % r1)
	
    fid.write('# SHOCK SPEED (M/S) %5.2f\n\n' % U1)
    fid.write('# REACTION ZONE STRUCTURE\n\n')

    fid.write('# Induction Times\n')
    fid.write('# Time to Peak Thermicity =   %1.4e s\n' % znd_output['ind_time_ZND'])
    fid.write('# Distance to Peak Thermicity =   %1.4e m\n' % znd_output['ind_len_ZND'])

    fid.write('\n# Exothermic/Reaction Times\n')
    fid.write('# Time of Reaction based on Thermicity Pulse Width =   %1.4e s\n' % znd_output['exo_time_ZND'])
    fid.write('# Length of Reaction based on Thermicity Pulse Width =   %1.4e m\n' % znd_output['exo_len_ZND'])
	
    fid.write('# THE OUTPUT DATA COLUMNS ARE:\n')
    fid.write('Variables = "Distance (m)", "Velocity (m/s)", "Sound Speed (m/s)", "Gamma", "Weight (kg/mol)","c^2-U^2 (m/s)"\n')
	
    
    for val in zip(znd_output['distance'],znd_output['U'],znd_output['af'],znd_output['g'],
                   znd_output['wt'],znd_output['sonic']):
        fid.write('%14.5e \t %14.5e \t %14.5e \t %14.5e \t %14.5e \t %14.5e\n'  % val)
	
    fid.close()

def gavrikov(delta,theta,Tvn,T0):
    """
    Correlation function for detonation cell width 
    proposed by Gavrikov et al COMBUSTION AND FLAME 120:19�33 (2000)
    based on using a reaction zone length based on time to 50limiting
    reactant consumption in constant volume explosion approximation using vn
    postshock velocity to convert time to distance.   Tested against a range
    of fuel-oxidizer diluent mixtures

    INPUT:
        delta = reaction zone length based on time to 50consumption of limiting
        reactant from CV computation and delta = time * w_VN
        theta = Ea/RT_VN,  effective reduced activation energy based on CV
        computation
        Tvn = von Neumann (postshock temperature behind CJ shock wave)
        T0 = initial temperature
    """
    # Constants
    a = -0.007843787493
    b = 0.1777662961
    c = 0.02371845901
    d = 1.477047968
    e = 0.1545112957
    f = 0.01547021569
    g = -1.446582357
    h = 8.730494354
    i = 4.599907939
    j = 7.443410379
    k = 0.4058325462
    m = 1.453392165
    # Define nondimensional parameters
    X = theta
    Y = Tvn/T0
    z = Y*(a*Y-b) + X*(c*X-d + (e-f*Y)*Y) + g*np.log(Y) + h*np.log(X) + Y*(i/X - k*Y/X**m) - j
    lam = delta*np.power(10,z)
    return lam

def ng(delta,chi):
    """
    Correlation function for detonation cell size from
    Ng, Hoi Dick, Yiguang Ju, and John H. S. Lee. 2007. Assessment of
    Detonation Hazards in High-Pressure Hydrogen Storage from Chemical
    Sensitivity Analysis. INTERNATIONAL JOURNAL OF HYDROGEN ENERGY 32 (1):
    93-99.
    Tested only against low pressure H2-air data.
    
    INPUT:
        delta = reaction zone length based on peak thermicity in ZND simulation
        chi = theta*Delta_i/Delta_r where 
              theta = reduced effective activation energy from CV computation
              Delta_i = distance to peak thermicity from ZND computation
              Delta_r = w_vN/sigmadot_max from ZND computation
    
    See Ng et al.  Combustion Theory and Modeling 2005 for a discussion of
    the chi parameter. 
    """ 
    # Constants
    A0 = 30.465860763763;
    a1 = 89.55438805808153;
    a2 = -130.792822369483;
    a3 = 42.02450507117405;
    b1 = -0.02929128383850;
    b2 = 1.0263250730647101E-5;
    b3 = -1.031921244571857E-9;
    lam = delta*(A0 + ((a3/chi + a2)/chi + a1)/chi + ((b3*chi + b2)*chi + b1)*chi);
    return lam

P1 = 0.41e6; T1 = 300
q = 'H2:30 O2:15 Ar:55'
mech = 'mevel2017.yaml'
fname = 'shot82'

# Find CJ speed and related data, make CJ diagnostic plots
cj_speed,R2,plot_data = CJspeed(P1,T1,q,mech,fullOutput=True)
# CJspeed_plot(plot_data,cj_speed)

# Set up gas object
gas1 = ct.Solution(mech)
gas1.TPX = T1,P1,q

# Find equilibrium post shock state for given speed
gas = PostShock_eq(cj_speed, P1, T1, q, mech)
u_cj = cj_speed*gas1.density/gas.density

# Find frozen post shock state for given speed
gas = PostShock_fr(cj_speed, P1, T1, q, mech)

# Solve ZND ODEs, make ZND plots
out = zndsolve(gas,gas1,cj_speed,t_end=1e-3,advanced_output=True)

# Find CV parameters including effective activation energy
gas.TPX = T1,P1,q
gas = PostShock_fr(cj_speed, P1, T1, q, mech)
Ts = gas.T; Ps = gas.P
Ta = Ts*1.02
gas.TPX = Ta,Ps,q
CVout1 = cvsolve(gas)
Tb = Ts*0.98
gas.TPX = Tb,Ps,q
CVout2 = cvsolve(gas)
# Approximate effective activation energy for CV explosion
taua = CVout1['ind_time']
taub = CVout2['ind_time']
if taua==0 and taub==0:
    theta_effective_CV = 0
else:
    theta_effective_CV = 1/Ts*((np.log(taua)-np.log(taub))/((1/Ta)-(1/Tb)))

#  Find Gavrikov induction length based on 50% limiting species consumption,
#  fuel for lean mixtures, oxygen for rich mixtures
#  Westbrook time based on 50% temperature rise
limit_species = 'H2'
i_limit = gas.species_index(limit_species)
gas.TPX = Ts,Ps,q
X_initial = gas.X[i_limit]
gas.equilibrate('UV')
X_final = gas.X[i_limit]
T_final = gas.T
X_gav = 0.5*(X_initial - X_final) + X_final
T_west = 0.5*(T_final - Ts) + Ts

for i,X in enumerate(CVout1['speciesX'][i_limit,:]):
    if X > X_gav:
        t_gav = CVout1['time'][i]
        
x_gav = t_gav*out['U'][0]        
for i,T in enumerate(CVout1['T']):
    if T < T_west:
        t_west = CVout1['time'][i]
x_west = t_west*out['U'][0]

max_thermicity_width_ZND = u_cj/out['max_thermicity_ZND']
chi_ng = theta_effective_CV*out['ind_len_ZND']/max_thermicity_width_ZND
cell_gav = gavrikov(x_gav,theta_effective_CV, Ts, T1)
cell_ng = ng(out['ind_len_ZND'], chi_ng)

print('ZND computation results; ')
print('Reaction zone computation end time = {:8.3e} s'.format(out['tfinal']))
print('Reaction zone computation end distance = {:8.3e} m'.format(out['xfinal']))
print(' ')
print('T (K), initial = {:1.5g}, final = {:1.5g}, max = {:1.5g} K'.format(out['T'][0],out['T'][-1],max(out['T'])))
print('P (Pa), initial = {:1.5g}, final = {:1.5g}, max = {:1.5g} K'.format(out['P'][0],out['P'][-1],max(out['P'])))
print('M, initial = {:1.5g}, final = {:1.5g}, max = {:1.5g}'.format(out['M'][0],out['M'][-1],max(out['M'])))
print('u (m/s), initial = {:1.5g}, final = {:1.5g}, u_cj = {:1.5g}'.format(out['U'][0],out['U'][-1],u_cj))
print(' ')
print('Reaction zone thermicity half-width = {:8.3e} m'.format(out['exo_len_ZND']))
print('Reaction zone maximum thermicity distance = {:8.3e} m'.format(out['ind_len_ZND']))
print('Reaction zone thermicity half-time = {:8.3e} s'.format(out['exo_time_ZND']))
print('Reaction zone maximum thermicity time = {:8.3e} s'.format(out['ind_time_ZND']))
print('Reaction zone width (u_cj/sigmadot_max) = {:8.3e} m'.format(max_thermicity_width_ZND))
print(' ')
print('CV computation results; ')
print('Time to dT/dt_max = {:8.3e} s'.format(CVout1['ind_time']))
print('Distance to dT/dt_max = {:8.3e} m'.format(CVout1['ind_time']*out['U'][0]))
print('Reduced activation energy) = {:8.3e}'.format(theta_effective_CV))
print('Time to 50% consumption = {:8.3e} s'.format(t_gav))
print('Distance to 50% consumption = {:8.3e} m'.format(x_gav))
print('Time to 50% temperature rise = {:8.3e} s'.format(t_west))
print('Distance to 50% temperature = {:8.3e} m'.format(x_west))
print(' ')
print('Cell size predictions ')
print('Gavrikov correlation = {:8.3e} m'.format(cell_gav))
print('Ng et al Chi Parameter = {:8.3e} m'.format(chi_ng))
print('Ng et al correlation = {:8.3e} m'.format(cell_ng))
print('Westbrook correlation = {:8.3e} m'.format(29*x_west))

znd_fileout(fname,out)


# znd_plot(out, xscale='log', maxx=0.01, show=False,
#          major_species=['H2', 'O2', 'H2O'],
#          minor_species=['H', 'O', 'OH', 'H2O2', 'HO2'],
#          save_folder='~/HYPULSE/Thesis/ZND_figs/shot75')


