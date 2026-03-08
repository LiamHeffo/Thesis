#!/bin/bash
# make-xt-diagram.sh
l1d4 --xt-data --job=HYPULSE_SID_with_profile --var-name=p --tindx-end=9999
gnuplot < ./helper_files/contour.gnuplot
