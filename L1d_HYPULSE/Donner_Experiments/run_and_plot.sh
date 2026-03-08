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
echo "Prepping eilmer sim"
e4shared --prep --job=cst

# Step 2: Run the simulation
echo "Running eilmer simulation..."
e4shared --run --job=cst --verbosity=0

echo "Post-processing"
e4shared --post  --job=cst --tindx-plot=all --vtk-xml

cd ./hist

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S26.eps"
set title "L1d4 S26 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "cst-blk-4-cell-59.dat.0" using 1:10 title "S26" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S27.eps"
set title "L1d4 S27 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "cst-blk-5-cell-23.dat.0" using 1:10 title "S27" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S28.eps"
set title "L1d4 S28 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "cst-blk-5-cell-262.dat.0" using 1:10 title "S28" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S29.eps"
set title "L1d4 S29 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "cst-blk-6-cell-93.dat.0" using 1:10 title "S29" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S30.eps"
set title "L1d4 S30 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "cst-blk-7-cell-60.dat.0" using 1:10 title "S30" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_S31.eps"
set title "L1d4 S31 Pressure Trace"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "cst-blk-7-cell-118.dat.0" using 1:10 title "S31 with points ps 1 pt 1, 
EOF



