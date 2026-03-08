set loadpath "hist"

set term postscript eps 20
set output "hist_loc_S26.eps"
set title "L1d4 S26 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:5]
set yrange [0.0:3.447]
plot "HYPULSE-shot-75-S10.dat" using 1:2 title "S26" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S27.eps"
set title "L1d4 S27 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:5]
set yrange [0.0:3.447]
plot "HYPULSE-shot-75-S32.dat" using 1:2 title "S27" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S28.eps"
set title "L1d4 S28 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:5]
set yrange [0.0:3.447]
plot "HYPULSE-shot-75-S55.dat" using 1:2 title "S28" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S29.eps"
set title "L1d4 S29 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:5]
set yrange [0.0:3.447]
plot "HYPULSE-shot-75-S78.dat" using 1:2 title "S29" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S30.eps"
set title "L1d4 S30 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:5]
set yrange [0.0:3.447]
plot "HYPULSE-shot-75-S101.dat" using 1:2 title "S30" with points ps 1 pt 1, 

set term postscript eps 20
set output "hist_loc_S31.eps"
set title "L1d4 S31 Pressure Trace"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:5]
set yrange [0.0:3.447]
plot "HYPULSE-shot-75-S114.dat" using 1:2 title "S31 with points ps 1 pt 1, 

