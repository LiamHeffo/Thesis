#!/usr/bin/env bash
set -e
mkdir -p p_plots

# Auto-generate plots for t-indices 1200..1500 every 25 (up to 1.5 ms)
for t in $(seq 0 100 600); do
  # Build human-friendly milliseconds label, trim trailing zeros
  ms="${t%???}.${t: -3}"
  ms="$(printf "%s" "$ms" | sed -E 's/([.][0-9]*?)0+$/\1/; s/[.]$//')"

  gnuplot<<EOF
output_dir = "p_plots"
set term pngcairo size 1920,1080
set style line 1 lc rgb "black" pt 6 ps 1.2 lw 2
set output sprintf('%s/%s', output_dir, sprintf('cst-p-%04d.png', $t))
set title sprintf("One-D Shock Tube (ideal-He driving eq-air) at t = %sms", "${ms}")
set xlabel "x, m"
set ylabel "P, Pa"
set xrange [0.0:2.5]
set yrange [0.0:36e6]
set key left bottom
plot sprintf("profile_%d.data", $t) using 1:9 title "Eilmer4" with points ls 1
unset output
EOF
done

# Auto-generate plots for t-indices 1200..1500 every 25 (up to 1.5 ms)
for t in $(seq 600 25 1700); do
  # Build human-friendly milliseconds label, trim trailing zeros
  ms="${t%???}.${t: -3}"
  ms="$(printf "%s" "$ms" | sed -E 's/([.][0-9]*?)0+$/\1/; s/[.]$//')"

  gnuplot<<EOF
output_dir = "p_plots"
set term pngcairo size 1920,1080
set style line 1 lc rgb "black" pt 6 ps 1.2 lw 2
set output sprintf('%s/%s', output_dir, sprintf('cst-p-%04d.png', $t))
set title sprintf("One-D Shock Tube (ideal-He driving eq-air) at t = %sms", "${ms}")
set xlabel "x, m"
set ylabel "P, Pa"
set xrange [0.0:2.5]
set yrange [0.0:8e6]
set key left bottom
plot sprintf("profile_%d.data", $t) using 1:9 title "Eilmer4" with points ls 1
unset output
EOF
done