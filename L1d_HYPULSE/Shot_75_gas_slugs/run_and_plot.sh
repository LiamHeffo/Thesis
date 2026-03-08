# run_and_plot.sh
# Liam Heffernan testing for Thesis -- 19/05/25

# This file needs to be run in the same directory as two other files:
# 1. sod.py -- The l1d4 config file
# 2. plot_pressure_gif.py -- The python file used to generate the GIF.

# Two variables that need to be hard coded are the no_tindx, the no_plots, and the max_time.
# You must make sure that max_time matches with the variable specified in sod.py
# You must also make sur that the max_time matches the variable set in plot_pressure_gif.py
#!/bin/bash

cd ./HYPULSE_SID_with_profile

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_10_5.eps"
set title "L1d4 Pressure Trace 10.5m Downstream"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "history-loc-0001.data" using 1:5 title "x=10.5m" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_12_6.eps"
set title "L1d4 Pressure Trace x=12.621m Downstream"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "history-loc-0002.data" using 1:5 title "x=12.621" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_14_8.eps"
set title "L1d4 Pressure Trace x=14.837m Downstream"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "history-loc-0002.data" using 1:5 title "x=14.837m" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_17_1.eps"
set title "L1d4 Pressure Trace x=17.123m Downstream"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "history-loc-0003.data" using 1:5 title "x=17.123m" with points ps 1 pt 1, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "hist_loc_18_4.eps"
set title "L1d4 Pressure Trace 18.422m Downstream"
set xlabel "t, s"
set ylabel "Pressure, Pa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "history-loc-0004.data" using 1:5 title "x=18.422m" with points ps 1 pt 1, 
EOF




