#!/bin/bash
# make-xt-diagram.sh
l1d4 --xt-data --job=sod --var-name=p --tindx-end=9999
gnuplot < contour.gnuplot
