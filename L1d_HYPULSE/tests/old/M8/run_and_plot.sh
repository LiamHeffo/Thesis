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
echo "Generating configuration from L1d4_HYPULSE_M8.py..."
l1d4-prep --job=L1d4_HYPULSE_M8

# Step 2: Run the simulation
echo "Running l1d4 simulation..."
l1d4 --run-simulation --job=L1d4_HYPULSE_M8

# Step 3: Record 50 time slices between 0 and max_step (6000)
if [ -d "timeslices" ]; then
    echo "Directory 'timeslices' already exists. Using existing directory."
else
    echo "Creating directory 'timeslices'..."
    mkdir timeslices
fi


# Clear any old time slice files from the working dir to avoid stale data
rm slug-0000-tindx-*-cells.data 
rm slug-0001-tindx-*-cells.data
rm slug-0000-tindx-*-faces.data 
rm slug-0001-tindx-*-faces.data

cd timeslices

rm slug-0000-tindx-*-cells.data 
rm slug-0001-tindx-*-cells.data
rm slug-0000-tindx-*-faces.data 
rm slug-0001-tindx-*-faces.data

cd ..

# Run time slices from the current directory
no_plots=150
end=$((no_plots - 1))
no_tindx=600
max_time=0.016

for i in $(seq 0 $end); do
    tindx=$(python3 -c "print(int(round($i * $no_tindx / $no_plots)))")
    echo "Recording time index $tindx..."
    l1d4 --time-slice --job=L1d4_HYPULSE_M8 --tindx=$tindx > /dev/null
done

# Move time slice files into the timeslices directory
mv slug-0000-tindx-*-cells.data timeslices/
mv slug-0001-tindx-*-cells.data timeslices/
mv slug-0000-tindx-*-faces.data timeslices/
mv slug-0001-tindx-*-faces.data timeslices/

# Step 4: Generate GIF from time slices
echo "Generating pressure-vs-x animation..."
python3 plot_pressure_gif.py

echo "Done! Output saved to pressure_evolution.gif"

cd L1d4_HYPULSE_M8

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S23.eps"
set title "L1d4 S23 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:$max_time]
set yrange [0.0:45e6]
plot "history-loc-0000.data" using 1:5 title "S23" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S24.eps"
set title "L1d4 S24 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:$max_time]
set yrange [0.0:45e6]
plot "history-loc-0001.data" using 1:5 title "S24" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S25.eps"
set title "L1d4 S25 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:$max_time]
set yrange [0.0:45e6]
plot "history-loc-0002.data" using 1:5 title "S25" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S27.eps"
set title "L1d4 S27 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:$max_time]
set yrange [0.0:45e6]
plot "history-loc-0003.data" using 1:5 title "S27" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S28.eps"
set title "L1d4 S28 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:$max_time]
set yrange [0.0:45e6]
plot "history-loc-0004.data" using 1:5 title "S28" with points ps 1 pt 1, 
EOF

cd ..

#gnuplot<<EOF
#set term postscript eps 20
#set output "sod_vel.eps"
#set title "One-D Shock Tube at t = 0.6ms"
#set xlabel "x, m"
#set ylabel "Velocity, m/s"
#set key top left
#et xrange [0.0:1.0]
#set yrange [0.0:1500.0]
#plot "slug-0000-tindx-0060-cells.data" using 1:3 title "L1d4 slug 0" with points ps 1 pt 1, \
#     "slug-0001-tindx-0060-cells.data" using 1:3 title "L1d4 slug 1" with points ps 1 pt 1, 

#EOF

#gnuplot<<EOF
#set term postscript eps 20
#set output "sod_p.eps"
#set title "One-D Shock Tube at t = 0.6ms"
#set xlabel "x, m"
#set ylabel "Pressure, Pa"
#set xrange [0.0:24.310]
#set yrange [0.0:45.0e6]
#plot "slug-0000-tindx-0060-cells.data" using 1:6 title "L1d4 slug 0" with points ps 1 pt 1, \
#     "slug-0001-tindx-0060-cells.data" using 1:6 title "L1d4 slug 1" with points ps 1 pt 2, 

#EOF


#gnuplot<<EOF
#set term postscript eps 20
#set output "sod_T.eps"
#set title "One-D Shock Tube at t = 0.6ms"
#set xlabel "x, m"
#set ylabel "Temperature, K"
#set key bottom left
#set xrange [0.0:1.0]
#Set yrange [0.0:4500.0]
#plot "slug-0000-tindx-0060-cells.data" using 1:7 title "L1d4 slug 0" with points ps 1 pt 1, \
#     "slug-0001-tindx-0060-cells.data" using 1:7 title "L1d4 slug 1" with points ps 1 pt 1, 

#EOF
