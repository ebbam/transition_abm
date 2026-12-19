#!/bin/sh
# Paper variants with McCall expectations from the open-vacancy stock (mccall_offer_src 'stock', 2026-12-05):
# McCall-30 -> McCall-all -> forward-looking planner. Writes ONLY to recalibration_otj_disc_stock/ (the lognormal
# runs of 2026-12-04/05 in recalibration_otj_disc/ are left untouched).
#   kappa: kappa_data_month/stock/kappa_data_month.json (mccall_all_stock 67.48 approved 2026-12-05; mccall30_stock
#          and planner_fwd_stock the $1 floor)
#   burn-in 25 months (--delay 25, as the paper calibration), 8 generations (as the lognormal runs), 100 particles, same priors as before
# Do not change the model code or kappa between a run and its extension.
#
# From calibration_remote/:
#   sh output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc_stock/run_stock_recalibration.sh STEP
# STEP = smoke | all | extend MODEL N
set -e
PY=~/.venvs/transition_abm/bin/python
SUB=recalibration_otj_disc_stock
L=output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/$SUB/logs
mkdir -p $L
export PYTHONUNBUFFERED=1
N_PROCS=${N_PROCS:-6}   # 6 of 12 cores: leaves 2 performance + 4 efficiency cores free for other use
PRIORS="--du 0.001 0.1 --gu 0.0001 0.75"
COMMON="--out_subdir $SUB --delay 25"

case "$1" in
  smoke)        # one full run each at the paper's otj_disc d_u / gamma_u, in parallel (~3 min)
    for m in mccall30_stock mccall_all_stock planner_fwd_stock; do
      $PY opt_search_recalibrate.py --model $m --smoke $COMMON > $L/smoke_$m.log 2>&1 &
    done
    wait ;;
  all)          # one after another, 8 generations each (~15 h in total)
    nohup caffeinate -i sh -c "for m in mccall30_stock mccall_all_stock planner_fwd_stock; do \
        echo \"start \$m \$(date)\" >> $L/recal_driver.log; \
        $PY opt_search_recalibrate.py --model \$m $PRIORS $COMMON --pop_size 100 --max_pops 8 --n_procs $N_PROCS > $L/recal_\$m.log 2>&1; \
        echo \"done \$m \$(date)\" >> $L/recal_driver.log; done" > /dev/null 2>&1 & ;;
  extend)       # sh run_stock_recalibration.sh extend MODEL N: N more generations from MODEL's .db
    nohup caffeinate -i $PY opt_search_recalibrate.py --model $2 $PRIORS $COMMON --pop_size 100 --max_pops $3 \
        --max_sims 20000 --n_procs $N_PROCS --continue_calibration >> $L/recal_$2.log 2>&1 & ;;
  *) echo "usage: $0 smoke|all|extend MODEL N"; exit 1 ;;
esac
