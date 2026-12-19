#!/bin/sh
# Adds sticky + Bayesian beliefs (paper d_u / gamma_u, kappa 0.015) to the stock-offer results (2026-12-07).
#   1. benchmark N25 (otj_disc): only sticky, bayes_month are new runs; empirical + *_stock reuse the N25 caches.
#      Figures/fit summary -> overnight_N25_otj_disc/variants_stock_all/ (variants_stock/ untouched)
#   2. policy N10: policy_scenarios_stock_all/ starts as APFS clones (cp -c) of policy_scenarios_stock/'s pkls, so
#      only sticky, bayes_month run; summaries/figures redrawn there for all six rules. policy_scenarios_stock/ untouched.
# From calibration_remote/:
#   sh output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc_stock/run_sticky_bayes_results.sh
PY=~/.venvs/transition_abm/bin/python
B=output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark
L=$B/recalibration_otj_disc_stock/logs
SRC=$B/policy_scenarios_stock; DST=$B/policy_scenarios_stock_all
[ -e $DST ] && { echo "$DST exists, stop"; exit 1; }
mkdir -p $DST/ltu $DST/eloundou_v2_shock
cp -c $SRC/ltu/*.pkl $DST/ltu/ && cp -c $SRC/eloundou_v2_shock/*.pkl $DST/eloundou_v2_shock/ || exit 1
export PYTHONUNBUFFERED=1
ALL=empirical,sticky,bayes_month,mccall30_stock,mccall_all_stock,planner_fwd_stock
PALL=paper,sticky,bayes_month,mccall30_stock,mccall_all_stock,planner_fwd_stock
nohup caffeinate -i sh -c "\
  echo \"start sb benchmark \$(date)\" >> $L/results_driver.log; \
  OPT_REF_MODEL=otj_disc OPT_N_SIMS=25 OPT_PARALLEL=6 OPT_SCENARIOS=$ALL OPT_OUT_SUBDIR=variants_stock_all \
    $PY opt_search_benchmark.py > $L/benchmark_sticky_bayes_N25.log 2>&1; \
  echo \"done sb benchmark (exit \$?) \$(date)\" >> $L/results_driver.log; \
  echo \"start sb policy \$(date)\" >> $L/results_driver.log; \
  POLICY_OUT_SUBDIR=policy_scenarios_stock_all POLICY_RECAL_SUBDIR=recalibration_otj_disc_stock \
  POLICY_RULES=$PALL N_LTU_SIMS=10 N_WS_SIMS=10 N_WORKERS=6 \
    $PY opt_search_policy_scenarios.py > $L/policy_sticky_bayes_N10.log 2>&1; \
  echo \"done sb policy (exit \$?) \$(date)\" >> $L/results_driver.log" > /dev/null 2>&1 &
