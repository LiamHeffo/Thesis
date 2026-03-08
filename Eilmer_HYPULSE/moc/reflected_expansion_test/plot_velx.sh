gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0000.eps')  
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_0.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0050.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.05ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_50.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0100.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.1ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_100.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0125.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.125ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_125.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0150.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.150ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_150.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0175.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.175ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_175.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0200.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.2ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_200.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0250.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.25ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_250.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0300.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.3ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_300.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0350.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.35ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_350.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0400.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.4ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_400.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0450.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.45ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_450.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0500.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.50ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_500.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0550.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.55ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_550.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0600.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.60ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_600.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0650.eps')  
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.65ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_650.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output   
EOF

gnuplot<<EOF
output_dir = "velx_plots"
set term postscript eps
set output sprintf('%s/%s', output_dir, 'cst-velx-0700.eps') 
set title "One-D Shock Tube (ideal-He driving eq-air) at t = 0.70ms"
set xlabel "x, m"
set ylabel "Velx, m/s"
set xrange [0.0:2.5]
set yrange [0.0:3000]
set key left bottom
plot "profile_700.data" using 1:6 title "Eilmer4" with points ps 1 pt 6,
unset output   
EOF

