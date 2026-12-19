#!/bin/sh
# Paper variants (opt_search_variants.py): kappa from the data month, then ABC-SMC for d_u / gamma_u, in priority
# order McCall-30 -> McCall-all -> forward-looking planner. Not started automatically; run each step by hand.
#
# kappa_data_month/kappa_data_month.json must exist (step kappa; done 2026-12-04). Do not change the model code or
# kappa between a run and its extension.
#
# From calibration_remote/:
#   sh output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc/run_variants_recalibration.sh STEP
# STEP = kappa | smoke | mccall30 | mccall_all | planner_fwd | all (the three in priority order, unattended)
#        | extend MODEL N (N more generations of MODEL's ABC from its .db)
set -e
PY=~/.venvs/transition_abm/bin/python
L=output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc/logs
mkdir -p $L
export PYTHONUNBUFFERED=1
# Priors, the same for every rule: d_u ~ U(0.001, 0.1) (at most a 10% monthly separation rate; CPS E-U 2001-2019 averages 1.3%), gamma_u ~ U(0.0001, 0.75)
N_PROCS=${N_PROCS:-6}   # 6 of 12 cores: leaves 2 performance + 4 efficiency cores free for other use
PRIORS="--du 0.001 0.1 --gu 0.0001 0.75"

case "$1" in
  kappa)        # data-month kappa for every rule with inputs (minutes); writes kappa_data_month/
    $PY opt_search_kappa_data.py 2>&1 | tee $L/kappa_data_month.log ;;
  smoke)        # one run each at the paper's otj_disc d_u / gamma_u: time per run and mean UER
    for m in mccall30 mccall_all planner_fwd; do
      $PY opt_search_recalibrate.py --model $m --smoke 2>&1 | tee $L/smoke_$m.log
    done ;;
  mccall30|mccall_all|planner_fwd)   # 100 particles, up to 8 generations, 8 processes (~4-6 h each)
    nohup caffeinate -i $PY opt_search_recalibrate.py --model $1 $PRIORS --pop_size 100 --max_pops 8 \
        --n_procs $N_PROCS > $L/recal_$1.log 2>&1 & ;;
  all)          # McCall-30 -> McCall-all -> planner, one after another (8 generations each)
    nohup caffeinate -i sh -c "for m in mccall30 mccall_all planner_fwd; do \
        echo \"start \$m \$(date)\" >> $L/recal_driver.log; \
        $PY opt_search_recalibrate.py --model \$m $PRIORS --pop_size 100 --max_pops 8 --n_procs $N_PROCS > $L/recal_\$m.log 2>&1; \
        echo \"done \$m \$(date)\" >> $L/recal_driver.log; done" > /dev/null 2>&1 & ;;
  extend)       # sh run_variants_recalibration.sh extend MODEL N: N more generations from MODEL's .db
    nohup caffeinate -i $PY opt_search_recalibrate.py --model $2 $PRIORS --pop_size 100 --max_pops $3 \
        --max_sims 20000 --n_procs $N_PROCS --continue_calibration >> $L/recal_$2.log 2>&1 & ;;
  *) echo "usage: $0 kappa|smoke|mccall30|mccall_all|planner_fwd|all|extend MODEL N"; exit 1 ;;
esac
