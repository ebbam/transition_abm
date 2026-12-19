"""
opt_search_cps_hazard.py  (2026-12-07)

Observed monthly job-finding hazard by unemployment duration from the CPS, by linking respondents across consecutive
months (IPUMS CPSIDP), for comparison with the models' hazard (opt_search_duration_pooled.py, top panel).

Data: data/occ_macro_vars/CPS_LTUER/cps_00016.dat (IPUMS CPS basic monthly, fixed width; positions from
cps_00016.xml). Read only.

  Unemployed in month t: EMPSTAT 21/22, DURUNEMP (weeks) valid (1-998), months 2001-01..2019-12.
  Duration in months d = ceil(DURUNEMP / 4.33), the model's convention (a worker who became unemployed this month
  has duration 1).
  Job found: the same person (CPSIDP) is employed (EMPSTAT 10/12) in month t+1. People not observed in t+1 (rotating
  out of the sample, non-response) are dropped; people who leave the labour force stay in the denominator (no job).
  Hazard(d) = sum of WTFINL(t) of those found employed in t+1 / sum of WTFINL(t) of those observed in t+1, pooled over
  all months 2001-2019.
Also writes the pooled U->E rate (all durations) as a check against the published CPS flow rate (~0.23).

Known limits of matched CPS flows: misclassification between unemployment and non-participation, and reported
durations that bunch at round numbers (26, 52 weeks).

Writes only opt_search_benchmark/cps_hazard/cps_job_finding_hazard_2001_2019.csv.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_cps_hazard.py
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DAT = os.path.join(HERE, "..", "data/occ_macro_vars/CPS_LTUER/cps_00016.dat")
OUT = os.path.join(HERE, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/cps_hazard/")
os.makedirs(OUT, exist_ok=True)

# (start, end) 1-based inclusive, from cps_00016.xml; WTFINL has 4 implied decimals
COLS = {'YEAR': (1, 4), 'MONTH': (10, 11), 'WTFINL': (39, 52), 'CPSIDP': (53, 66), 'EMPSTAT': (82, 83),
        'DURUNEMP': (110, 112)}
Y0, Y1 = 2001, 2019

yr, mo, wt, pid, emp, dur = [], [], [], [], [], []
n = 0
with open(DAT, 'rb') as f:
    for line in f:
        y = int(line[0:4])
        if y < Y0 or y > Y1 + 1:
            continue
        m = int(line[9:11])
        if y == Y1 + 1 and m > 1:          # January 2020 only, to link December 2019
            continue
        p = int(line[52:66])
        if p == 0:
            continue
        e = int(line[81:83])
        yr.append(y); mo.append(m); pid.append(p); emp.append(e)
        wt.append(int(line[38:52]))
        dur.append(int(line[109:112]))
        n += 1
        if n % 10_000_000 == 0:
            print(f"  {n:,} person-months read", flush=True)
df = pd.DataFrame({'t': (np.array(yr) - Y0) * 12 + np.array(mo) - 1, 'w': np.array(wt) / 1e4,
                   'pid': np.array(pid, dtype=np.int64), 'emp': np.array(emp, dtype=np.int16),
                   'dur': np.array(dur, dtype=np.int16)})
print(f"{len(df):,} person-months, {Y0}-01..{Y1 + 1}-01", flush=True)

u = df[df['emp'].isin([21, 22]) & df['dur'].between(1, 998) & (df['t'] <= (Y1 - Y0) * 12 + 11)].copy()
u['d'] = np.ceil(u['dur'] / 4.33).astype(int)
nxt = df[['t', 'pid', 'emp']].drop_duplicates(['t', 'pid']).rename(columns={'emp': 'emp_next'})
nxt['t'] -= 1
u = u.merge(nxt, on=['t', 'pid'], how='inner')            # observed in t+1
u['found'] = u['emp_next'].isin([10, 12])
print(f"unemployed person-months linked to t+1: {len(u):,}", flush=True)

ue = (u['w'] * u['found']).sum() / u['w'].sum()
g = u[u['d'] <= 24].groupby('d')
out = pd.DataFrame({'months': g.size().index, 'hazard': (g.apply(lambda x: (x['w'] * x['found']).sum() / x['w'].sum(),
                                                                  include_groups=False)).values,
                    'n_obs': g.size().values})
out['pooled_ue_all_durations'] = ue
out.to_csv(os.path.join(OUT, "cps_job_finding_hazard_2001_2019.csv"), index=False)
print(f"pooled U->E (all durations): {ue:.3f}")
print(out[['months', 'hazard', 'n_obs']].round(3).to_string(index=False))
