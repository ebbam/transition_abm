#!/bin/sh
# Recalibration of d_u and gamma_u for three benchmark rules (see opt_search_recalibrate.py), run in sequence.
# d_u ~ U(0.001, 0.2) (narrowed from the paper's U(0.0001, 0.7501)); gamma_u ~ U(0.0001, 0.7501) as in the paper.
# The planner uses 4 workers: at high d_u one planner run needs about 3.5 GB.
# To resume an interrupted model: rerun its line with --continue_calibration added.
cd "$(dirname "$0")/../../../../../../../.."   # calibration_remote/
PY=~/.venvs/transition_abm/bin/python
L=output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc/logs
COMMON="--du 0.001 0.2 --gu 0.0001 0.7501 --pop_size 100 --max_pops 10 --max_sims 6000"
$PY opt_search_recalibrate.py --model mccall        $COMMON --n_procs 8 > $L/mccall.log 2>&1
$PY opt_search_recalibrate.py --model sticky        $COMMON --n_procs 8 > $L/sticky.log 2>&1
$PY opt_search_recalibrate.py --model planner_match $COMMON --n_procs 4 > $L/planner_match.log 2>&1
echo "ALL DONE $(date)" >> $L/driver.log
