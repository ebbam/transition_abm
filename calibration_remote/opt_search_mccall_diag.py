"""
opt_search_mccall_diag.py

Single diagnostic runs of the optimizing-search / McCall rules (no caching, no figures). Each call runs the
reference model (otj_cyclical_e_disc, calibrated parameters, settings of opt_search_benchmark.py) with the given
overrides and saves a compact summary pickle.

WRITES ONLY to opt_search_benchmark/overnight_N10/diagnostics_mccall/<label>.pkl (plus the empty smoke folder that
importing the benchmark settings creates under opt_search_benchmark/).

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_mccall_diag.py <label> '<overrides json>' [n_runs]
e.g.
    ... opt_search_mccall_diag.py beta098 '{"u_search_rule":"mccall","opt_search_params":{"mccall_beta":0.98}}' 1
"""
import os
import sys
import json
import time
import pickle

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

label, ov = sys.argv[1], json.loads(sys.argv[2])
n = int(sys.argv[3]) if len(sys.argv) > 3 else 1
_ref_model = os.environ.get('OPT_REF_MODEL', 'otj_cyclical_e_disc')
OUT_DIR = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/"
                       + ("overnight_N10/diagnostics_mccall/" if _ref_model == 'otj_cyclical_e_disc'
                          else f"overnight_N5_{_ref_model}/diagnostics_mccall/"))
os.makedirs(OUT_DIR, exist_ok=True)

# Benchmark settings (network, calibrated parameters) without running its main loop
os.environ['OPT_N_SIMS'] = '1'
os.environ['OPT_OUT_SUBDIR'] = 'smoke_diag'
src = open(os.path.join(PROJECT_ROOT, 'opt_search_benchmark.py')).read().split('# ── Main loop')[0]
G = {'__file__': os.path.join(PROJECT_ROOT, 'opt_search_benchmark.py'), '__name__': 'bench'}
exec(compile(src, 'opt_search_benchmark.py', 'exec'), G)
from model_fun_opt import run_single_opt

res = []
for i in range(n):
    t0 = time.time()
    p = dict(G['REF_BASE_PARAMS'])
    p.update(ov)
    (_, g, _, data, seekers, _, app_load, _, _, _, ue_stock, trans) = run_single_opt(**p)
    g = g.copy()
    g['DATE'] = G['_monthly_dates'](len(g))
    g['LTUER'] = g['LT Unemployed Persons'] / g['Unemployment']
    abd = data['apps_by_duration']
    al = app_load[app_load['Time Step'] >= G['DELAY']]
    def _top10(d):
        d = d[d['OpenVacs'] > 0]['TotalApplicants'].sort_values(ascending=False)
        return d.iloc[:max(1, int(round(0.1 * len(d))))].sum() / max(d.sum(), 1)
    top10 = al.groupby('Time Step').apply(_top10).mean()
    res.append({'top10_occ_share_of_apps': top10, 'grouped': g[['DATE', 'UER', 'LTUER', 'VACRATE', 'Hires', 'Failed_Hires', 'Vacancies',
                              'UE_Transitions', 'EE_Transitions']],
                'seekers': seekers, 'abd': abd})
    rw = abd['Reservation Wage Ratio'].sum() / max(abd['Reservation Wage Count'].sum(), 1)
    print(f"{label} run {i + 1}/{n} {(time.time() - t0) / 60:.1f} min: UER {g['UER'].mean():.4f} "
          f"LTUER {g['LTUER'].mean():.3f} apps/U {abd['Applications Sent'].sum() / abd['Unemployed Seekers'].sum():.2f} "
          f"R/w {rw:.3f} top10 {top10:.3f} EE share {g['EE_Transitions'].sum() / (g['EE_Transitions'].sum() + g['UE_Transitions'].sum()):.3f}",
          flush=True)
with open(os.path.join(OUT_DIR, f"{label}.pkl"), 'wb') as f:
    pickle.dump(res, f)
