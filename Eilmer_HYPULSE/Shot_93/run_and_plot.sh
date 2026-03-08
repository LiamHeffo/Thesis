# run_and_plot.sh
# Liam Heffernan testing for Thesis -- 19/05/25

# This file needs to be run in the same directory as two other files:
# 1. sod.py -- The l1d4 config file
# 2. plot_pressure_gif.py -- The python file used to generate the GIF.

# Two variables that need to be hard coded are the no_tindx, the no_plots, and the max_time.
# You must make sure that max_time matches with the variable specified in sod.py
# You must also make sur that the max_time matches the variable set in plot_pressure_gif.py
#!/bin/bash


# # # Step 1: Generate configuration
echo "Prepping eilmer sim"
# python3 helper_files/SID.py
e4shared --prep --job=cstv2 --verbosity=1

# Step 2: Run the simulation
echo "Running eilmer simulation..."
e4shared --run --job=cstv2 --verbosity=1 --max-cpus=12

echo "Post-processing"
# e4shared --post  --job=cstv2 --tindx-plot=all --vtk-xml --verbosity=0

bash post.sh

python3 helper_files/determine_shock_arrival_updated.py
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 0 --vars p T vel.x 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 0 --vars rho a u 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 0   --vars "massf[0]-driver" "massf[1]-driven" "massf[2]-ideal"

# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 500 --vars p T vel.x 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 500 --vars rho a u 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 500   --vars "massf[0]-driver" "massf[1]-driven" "massf[2]-ideal"
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 400 --vars p T vel.x 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 300 --vars p T vel.x 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 200 --vars p T vel.x 
# python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 100 --vars p T vel.x 

# echo "Completed post-processing"

# cd ~/HYPULSE/Thesis/Eilmer_HYPULSE/Shot_90/
# bash run_and_plot.sh



# Fluid History point [26] ib=4 i=719 x=13.2413 y=0.075 z=0
# Fluid History point [27] ib=4 i=1104 x=15.4565 y=0.075 z=0
# Fluid History point [28] ib=5 i=890 x=17.7407 y=0.075 z=0
# Fluid History point [29] ib=6 i=676 x=20.025 y=0.075 z=0
# Fluid History point [30] ib=6 i=1073 x=22.3092 y=0.075 z=0
# Fluid History point [31] ib=7 i=689 x=23.6096 y=0.075 z=0
