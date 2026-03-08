set term postscript eps 20
set output "massf_driver.eps"
set title "Mass Fraction Driver"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "HYPULSE-shot-75-S31.dat" using 1:2 title "S31 with points ps 1 pt 1, 

set term postscript eps 20
set output "massf_driven.eps"
set title "Mass fraction Driven"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:0.005]
set yrange [0.0:3.447e6]
plot "HYPULSE-shot-75-S31.dat" using 1:2 title "S31 with points ps 1 pt 1, 
