#!/bin/bash
# Run a command inside the edep-sim container, from simpledet/test, with the container env set up.
#   studies/edep_bench/in_container.sh 'edep-sim -g ../../shower_classifier_clue/larblock.gdml -o out.root -e 8 my.mac'
SIF=/n/holystore01/LABS/iaifi_lab/Users/zimani/simpledet_petastorm.sif
REPO=/n/home11/zimani/edep-sim/nutufts_edep_sim
singularity exec --cleanenv \
  -B /n/home11/zimani:/n/home11/zimani \
  -B /n/holystore01/LABS/iaifi_lab/Users/zimani:/n/holystore01/LABS/iaifi_lab/Users/zimani \
  "$SIF" bash -c "cd $REPO && source setenv_py3_container.sh > /dev/null && cd simpledet/test && $1"
