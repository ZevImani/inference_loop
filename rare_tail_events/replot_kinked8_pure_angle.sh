#!/bin/bash
# Replot the kinked_8 pure angle histogram with a custom x-axis range.
# Usage: ./replot_kinked8_pure_angle.sh <xmin> <xmax>
# Example: ./replot_kinked8_pure_angle.sh 100 180

XMIN=${1:?Usage: $0 <xmin> <xmax>}
XMAX=${2:?Usage: $0 <xmin> <xmax>}

python3 overlay_angles.py \
    plots/kinked_8_renoise_0p50/ \
    --xlim "$XMIN" "$XMAX" \
    --out plots/kinked_8_renoise_0p50/plot_angle.png
