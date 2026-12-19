#!/bin/sh
# Overnight results for the stock-offer variants (2026-12-06), at their ABC estimates (opt_search_variants.CALIBRATED):
#   1. benchmark: paper model (empirical) + mccall30_stock, mccall_all_stock, planner_fwd_stock, 25 runs each,
#      otj_disc reference -> opt_search_benchmark/overnight_N25_otj_disc/ (caches) and .../variants_stock/ (figures,
#      fit summary)
#   2. policy exercises (LTU preferential hiring; Eloundou v2 shock vs no shock), same four rules, 10 runs per arm
#      and 10 warm starts (the paper's exercises use 5 / 5+5) -> opt_search_benchmark/policy_scenarios_stock/
# Nothing else is written: recalibration_otj_disc/, overnight_N10_otj_disc/ and policy_scenarios/ are untouched.
# 6 processes at a time.
#
# From calibration_remote/:
#   sh output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/recalibration_otj_disc_stock/run_stock_results.sh
PY=~/.venvs/transition_abm/bin/python
B=output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark
L=$B/recalibration_otj_disc_stock/logs
mkdir -p $L
export PYTHONUNBUFFERED=1
RULES=mccall30_stock,mccall_all_stock,planner_fwd_stock

nohup caffeinate -i sh -c "\
  echo \"start benchmark \$(date)\" >> $L/results_driver.log; \
  OPT_REF_MODEL=otj_disc OPT_N_SIMS=25 OPT_PARALLEL=6 OPT_SCENARIOS=empirical,$RULES OPT_OUT_SUBDIR=variants_stock \
    $PY opt_search_benchmark.py > $L/benchmark_stock_N25.log 2>&1; \
  echo \"done benchmark (exit \$?) \$(date)\" >> $L/results_driver.log; \
  echo \"start policy \$(date)\" >> $L/results_driver.log; \
  POLICY_OUT_SUBDIR=policy_scenarios_stock POLICY_RECAL_SUBDIR=recalibration_otj_disc_stock \
  POLICY_RULES=paper,$RULES N_LTU_SIMS=10 N_WS_SIMS=10 N_WORKERS=6 \
    $PY opt_search_policy_scenarios.py > $L/policy_stock_N10.log 2>&1; \
  echo \"done policy (exit \$?) \$(date)\" >> $L/results_driver.log" > /dev/null 2>&1 &
