# run_and_plot.sh
# Classic 1-D shock tube exercise with a LUT+ideal gas mix.
#
e4shared --prep --job=cst
e4shared --run --job=cst --verbosity=1
e4shared --post --job=cst --tindx-plot=all --vtk-xml
e4shared --post --job=cst --tindx-plot=last \
         --output-file=profile.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=0 \
         --output-file=profile_0.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=50 \
         --output-file=profile_50.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=100 \
         --output-file=profile_100.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=150 \
         --output-file=profile_150.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=200 \
         --output-file=profile_200.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=250 \
         --output-file=profile_250.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=300 \
	--output-file=profile_300.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=350 \
         --output-file=profile_350.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=400 \
	--output-file=profile_400.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=450 \
	--output-file=profile_450.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=125 \
	--output-file=profile_125.data --slice-list="0,:,0,0;1,:,0,0"
e4shared --post --job=cst --tindx-plot=175 \
	--output-file=profile_175.data --slice-list="0,:,0,0;1,:,0,0"
         

awk -f cp.awk ./hist/cst-blk-0-cell-839.dat.4 > RET.dat


gnuplot<<EOF
set term postscript eps
set output "cst-p-0.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_0.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-005.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.05ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_50.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-01.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.1ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_100.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-0125.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.125ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_125.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-0150.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.150ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_150.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-0175.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.175ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_175.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-02.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.2ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_200.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-025.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.25ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_250.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-03.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.3ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_300.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-035.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.35ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_350.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-04.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.4ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_400.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-p-045.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.45ms"
set xlabel "x, m"
set ylabel "Pressure, MPa"
set xrange [0.0:2.0]
set yrange [0.0:6.50]
set key left bottom
plot "profile_450.data" using 1:(\$9/1.0e6) title "Eilmer4" with points ps 1 pt 6,
EOF

gnuplot<<EOF
set term postscript eps
set output "cst-vx-03.eps"
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.3ms"
set xlabel "x, m"
set ylabel "Velocity, m/s"
set xrange [0.0:2.0]
set yrange [0.0:3000.0]
set key left top
plot "profile.data" using 1:6 title "Eilmer4" with points ps 1 pt 6, 
EOF

gnuplot<<EOF
set term postscript eps 20
set output "RET.eps"
set title "Reflected Expansion Test"
set xlabel "t, ms"
set ylabel "Pressure, MPa"
set xrange [0.0:0.5]
set yrange [0.0:6.5]
plot "RET.dat" using 1:2 title "RET" with points ps 1 pt 1, 
EOF

