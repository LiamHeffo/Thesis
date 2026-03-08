# run_and_plot.sh
# Liam Heffernan testing for Thesis -- 19/05/25

# This file needs to be run in the same directory as two other files:
# 1. sod.py -- The l1d4 config file
# 2. plot_pressure_gif.py -- The python file used to generate the GIF.

# Two variables that need to be hard coded are the no_tindx, the no_plots, and the max_time.
# You must make sure that max_time matches with the variable specified in sod.py
# You must also make sur that the max_time matches the variable set in plot_pressure_gif.py
#!/bin/bash


# Step 1: Generate configuration
# echo "Prepping eilmer sim for Shot 90"
# e4shared --prep --job=cstv2 --verbosity=1

# # Step 2: Run the simulation
# echo "Running eilmer simulation..."
# e4shared --run --job=cstv2 --verbosity=1 --max-cpus=1

# echo "Post-processing"
# e4shared --post  --job=cstv2 --tindx-plot=all --vtk-xml --verbosity=0

# bash post.sh

python3 helper_files/determine_shock_arrival_updated.py
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 0 --vars p T vel.x 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 0 --vars rho a u 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 0   --vars "massf[0]-driver" "massf[1]-driven" "massf[2]-ideal"

python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 500 --vars p T vel.x 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 500 --vars rho a u 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 500   --vars "massf[0]-driver" "massf[1]-driven" "massf[2]-ideal"
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 400 --vars p T vel.x 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 300 --vars p T vel.x 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 200 --vars p T vel.x 
python3 helper_files/postprocess_snapshot.py --pvd ./plot/cstv2.pvd --time-index 100 --vars p T vel.x 

echo "Completed post-processing"

