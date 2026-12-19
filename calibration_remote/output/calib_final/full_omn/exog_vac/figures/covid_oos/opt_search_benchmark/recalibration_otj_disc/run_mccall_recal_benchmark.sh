#!/bin/sh
# McCall at its recalibrated d_u / gamma_u (mccall_estimate.json), kappa held at the calibration value: run the
# 5-run benchmark, then redraw the comparison figures for the supervisor summary. The 5 runs in parallel processes.
#   1. 5 runs in parallel (~4 min)                                    -> overnight_N5_otj_disc/mccall_recal_lm_*_N5.pkl

#   2. combined_core4_recal/  : CPS schedule, sticky, McCall (reference params), McCall (recalibrated), planner
#   3. combined_nofi_recal/   : all rules of combined_nofi + McCall (recalibrated)
#   4. main_text_with_mccall_recal_otj_disc/ : main-text figures with the recalibrated McCall line
# Existing output folders are not rewritten. About 15 min in total.
#
# From calibration_remote/:
#   nohup caffeinate -i sh output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc/run_mccall_recal_benchmark.sh &
set -e
PY=~/.venvs/transition_abm/bin/python
D=output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/overnight_N5_otj_disc
L=$D/logs
export OPT_REF_MODEL=otj_disc OPT_N_SIMS=5 PYTHONUNBUFFERED=1

echo "start $(date)" > $L/mccall_recal_driver.log
OPT_PARALLEL=5 OPT_SCENARIOS=empirical,mccall_recal_lm OPT_OUT_SUBDIR=part_mccall_recal_lm \
    $PY opt_search_benchmark.py > $L/mccall_recal_lm.log 2>&1
echo "benchmark runs done $(date)" >> $L/mccall_recal_driver.log

OPT_SCENARIOS=empirical,sticky,mccall_b0_raw_lm,mccall_recal_lm,planner_match OPT_OUT_SUBDIR=combined_core4_recal \
    $PY opt_search_benchmark.py > $L/post_core4_recal.log 2>&1
OPT_SCENARIOS=empirical,sticky,bayes_month,nb_fixed_lm,nb_rational_full_raw_lm,mccall_b0_raw_lm,mccall_recal_lm,planner_limited,planner_match,planner_surplus \
OPT_OUT_SUBDIR=combined_nofi_recal \
    $PY opt_search_benchmark.py > $L/post_combined_nofi_recal.log 2>&1
echo "combined figures done $(date)" >> $L/mccall_recal_driver.log

MCCALL_REF=otj_disc MCCALL_SCEN=mccall_recal_lm $PY opt_search_main_text_mccall.py > $L/post_main_text_recal.log 2>&1
echo "ALL DONE $(date)" >> $L/mccall_recal_driver.log
