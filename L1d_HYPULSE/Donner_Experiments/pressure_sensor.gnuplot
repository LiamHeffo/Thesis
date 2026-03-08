set loadpath "hist"

set term postscript eps 20
set output "hist_loc_S26.eps"
set title "L1d4 S26 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:3.5]
set yrange [0.0:1.5]
plot "Donner_Thesis_Ethylene-S26.dat" using 1:2 title "Just prior to Diaphragm" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S30.eps"
set title "L1d4 S30 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:3.5]
set yrange [0.0:0.8]
plot "Donner_Thesis_Ethylene-S30.dat" using 1:2 title "0.4m Upstream" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S33.eps"
set title "L1d4 S33 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:3.5]
set yrange [0.0:0.8]
plot "Donner_Thesis_Ethylene-S33.dat" using 1:2 title "0.7m Upstream" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S36.eps"
set title "L1d4 S36 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:3.5]
set yrange [0.0:0.8]
plot "Donner_Thesis_Ethylene-S36.dat" using 1:2 title "1m Upstream" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S39.eps"
set title "L1d4 S39 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:3.5]
set yrange [0.0:0.8]
plot "Donner_Thesis_Ethylene-S39.dat" using 1:2 title "1.3m Upstream" with points ps 1 pt 1, 



