#!/bin/bash

# set -e
# cd "$(dirname "$0")"

# python line_kinked_ldm_gen.py --event_idx 8

# for r in 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
#     python line_kinked_ldm_gen.py --event_idx 8 --renoise "$r" --skip_pure
# done

python3 overlay_angles.py \
    plots/kinked_8_renoise_0p10/ \
    plots/kinked_8_renoise_0p20/ \
    plots/kinked_8_renoise_0p30/ \
    plots/kinked_8_renoise_0p40/ \
    plots/kinked_8_renoise_0p50/ \
    plots/kinked_8_renoise_0p60/ \
    plots/kinked_8_renoise_0p70/ \
    plots/kinked_8_renoise_0p80/ \
    plots/kinked_8_renoise_0p90/ \
    plots/kinked_8_pure/ \
    --labels "T = 0.1" "T = 0.2" "T = 0.3" "T = 0.4" "T = 0.5" \
             "T = 0.6" "T = 0.7" "T = 0.8" "T = 0.9" "T = 1.0" \
    --xlim 20 75 \
    --out plots/kinked_8_angle_overlay.png
