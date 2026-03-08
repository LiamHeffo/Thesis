echo "Running HYPULSE_SID_with_profile simulation and plotting results..."

echo "Step 1: Preparing the job..."
l1d4-prep --job=HYPULSE_SID_with_profile
python3 helper_files/l1d_overwrite_driver_ic.py 
python3 helper_files/l1d_profile_plotter.py --data-dir HYPULSE_SID_with_profile/ --out-dir=postproc/ --tindx 0

echo "Step 2: Running the simulation..."
l1d4 --run-simulation --job=HYPULSE_SID_with_profile

echo "Step 3: Plotting the results..."
python3 helper_files/l1d_profile_plotter.py --data-dir HYPULSE_SID_with_profile/ --out-dir=postproc/ --tindx 10 30 50 70 100 150 200 250 300
python3 helper_files/l1dpp_main.py 
python3 helper_files/plot_history_pressure.py