#!/usr/bin/env bash
# run_and_plot.sh
# Classic 1-D shock tube exercise with a LUT+ideal gas mix.
#
e4shared --prep --job=cst
e4shared --run --job=cst --verbosity=1
e4shared --post --job=cst --tindx-plot=all --vtk-xml      


# Extended saves for t-indx=1225..1500 every 25 (extended run to 1.5 ms)
for ((t=0; t<=500; t+=100)); do
    e4shared --post --job=cst --tindx-plot=$t \
        --output-file=profile_${t}.data --slice-list="0,:,0,0;1,:,0,0"
done

for ((t=500; t<=1700; t+=25)); do
    e4shared --post --job=cst --tindx-plot=$t \
        --output-file=profile_${t}.data --slice-list="0,:,0,0;1,:,0,0"
done

bash plot_velx.sh
bash plot_p.sh
