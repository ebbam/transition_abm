"""
opt_search_duration_pooled.py  (2026-12-07; revised the same day)

Unemployment by duration, two rows.

Top: monthly job-finding hazard by duration, pooled over 2001-2019. Models: the benchmark's own
job_finding_hazard_pooled.csv (exits / stock at each duration, summed over all months). CPS: from respondents linked
across consecutive months (opt_search_cps_hazard.py -> cps_hazard/cps_job_finding_hazard_2001_2019.csv): share of
the unemployed at duration d in month t who are employed in t+1. (The stock curve below cannot give a hazard.)

Bottom: the duration distribution of the unemployed STOCK, the object the CPS measures, model and CPS alike: share of
the unemployed whose current spell exceeds d months.
  CPS: data/survival_curves_by_phase_economy_wide.csv, built in data/occ_macro_vars/CPS_LTUER/ipums_cps.R (lines
       620-645): everyone unemployed (EMPSTAT 21/22) in the monthly CPS, reported duration DURUNEMP/4.33 months,
       weighted share with duration > d, by phase. The data start in 2004 (YEAR > 2003), so the phases are
       2004-07, 2008-09, 2010-19.
  Model: the benchmark caches' ue_stock (UEDuration of every unemployed worker at the end of each month), share with
       UEDuration > d over the same months (Time Steps 61-108, 109-132, 133-252), per run.
  Both pooled across the three phases with the same weights, each phase's number of months (48, 24, 120).
Model: mean across runs with 95% bands (N25; sticky and Bayesian N5, as elsewhere in the summary).
Writes only overnight_N25_otj_disc/variants_stock_all/figures/job_finding_by_duration_pooled.png and
unemployed_stock_duration_vs_cps.csv next to the figures folder.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_duration_pooled.py
"""
import glob
import os
import pickle

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import plot_style as ps

HERE = os.path.dirname(os.path.abspath(__file__))
B = os.path.join(HERE, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/")
D = os.path.join(B, "overnight_N25_otj_disc/variants_stock_all/")
MODELS = {   # labels and colours as in opt_search_benchmark (SCENARIO_LABELS / SCENARIO_COLORS); cache
    'empirical': ('CPS Schedule (Current ABM)', '#4D4D4D', 'overnight_N25_otj_disc/empirical_*_N25.pkl'),
    'sticky': ('Optimizing: Sticky Beliefs (5 runs)', '#08306B', 'overnight_N5_otj_disc/sticky_b862bdaf_N5.pkl'),
    'bayes_month': ('Optimizing: Bayesian Beliefs (per Month) (5 runs)', '#4292C6',
                    'overnight_N5_otj_disc/bayes_month_b8f4ec6e_N5.pkl'),
    'mccall30_stock': ('McCall (30 Vacancies), Stock Offers', '#C2A5CF', 'overnight_N25_otj_disc/mccall30_stock_*_N25.pkl'),
    'mccall_all_stock': ('McCall (All Vacancies), Stock Offers', '#F1B6DA',
                         'overnight_N25_otj_disc/mccall_all_stock_*_N25.pkl'),
    'planner_fwd_stock': ('Forward-Looking Planner, Stock Offers', '#FDAE6B',
                          'overnight_N25_otj_disc/planner_fwd_stock_*_N25.pkl'),
}
PHASES = {'Pre-GFC (2001-2007)': (61, 108), 'GFC recession (2008-09)': (109, 132), 'Post-GFC (2010-2019)': (133, 252)}
W = {p: t1 - t0 + 1 for p, (t0, t1) in PHASES.items()}          # months per phase: 48, 24, 120
DUR = np.arange(1, 25)

# CPS: pooled with the phase weights
cps = pd.read_csv(os.path.join(HERE, "data/survival_curves_by_phase_economy_wide.csv"))
cps_pooled = sum(W[p] * cps[cps['PHASE'] == p].set_index('months')['survival'].reindex(DUR) for p in PHASES) \
    / sum(W.values())


def _stock_ccdf(st):
    """Per-run pooled share of the unemployed stock with UEDuration > d (d = 1..24)."""
    out = []
    for sid, s in st.groupby('sim_id'):
        acc = 0
        for p, (t0, t1) in PHASES.items():
            dur = s.loc[s['Time Step'].between(t0, t1), 'UEDuration'].to_numpy()
            acc = acc + W[p] * np.array([(dur > d).mean() for d in DUR])
        out.append(acc / sum(W.values()))
    return np.array(out)


hz = pd.read_csv(os.path.join(D, "job_finding_hazard_pooled.csv"))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(ps.TEXTWIDTH, ps.TEXTWIDTH * 0.85))
rows = []
for n, (lab, col, pat) in MODELS.items():
    d = hz[hz['scenario'] == n].sort_values('months')
    assert len(d), n
    a1.plot(d['months'], d['mean'], color=col, lw=1.1)
    a1.fill_between(d['months'], d['mean'] - d['ci_half_width'], d['mean'] + d['ci_half_width'],
                    color=col, alpha=0.15, lw=0)
    f = sorted(glob.glob(os.path.join(B, pat)))
    assert len(f) == 1, (n, f)
    with open(f[0], 'rb') as fh:
        cc = _stock_ccdf(pickle.load(fh)['ue_stock'])
    m = cc.mean(axis=0)
    h = 1.96 * cc.std(axis=0, ddof=1) / np.sqrt(cc.shape[0]) if cc.shape[0] > 1 else 0 * m
    a2.plot(DUR, m, color=col, lw=1.1)
    a2.fill_between(DUR, m - h, m + h, color=col, alpha=0.15, lw=0)
    rows.append(pd.DataFrame({'scenario': n, 'months': DUR, 'share_longer': m, 'ci_half_width': h}))
a2.plot(DUR, cps_pooled.to_numpy(), color='black', lw=1.2, ls='--')
_cps_h = pd.read_csv(os.path.join(B, "cps_hazard/cps_job_finding_hazard_2001_2019.csv"))
a1.plot(_cps_h['months'], _cps_h['hazard'], color='black', lw=1.2, ls='--')
rows.append(pd.DataFrame({'scenario': 'CPS', 'months': DUR, 'share_longer': cps_pooled.to_numpy(),
                          'ci_half_width': np.nan}))
a1.set_ylabel("Job-Finding Hazard")
a1.set_xlabel("Months Unemployed")
a1.set_title("Monthly Job-Finding Hazard by Duration, 2001-2019", fontweight='bold', fontsize=9)
a2.set_ylabel("Share of Unemployed")
a2.set_xlabel("Months Unemployed")
a2.set_title("Unemployed Whose Spell Exceeds d Months, 2004-2019", fontweight='bold', fontsize=9)
plt.tight_layout()
ps.add_shared_legend(fig, {lab: col for lab, col, _ in MODELS.values()}, ncol=2,
                     extra_handles=[Line2D([0], [0], color='black', ls='--', label='CPS (Observed)')])
ps.save_plot_standard(fig, os.path.join(D, "figures/job_finding_by_duration_pooled.png"), aspect_ratio=0.85)
out = pd.concat(rows)
out.to_csv(os.path.join(D, "unemployed_stock_duration_vs_cps.csv"), index=False)
print(out[out['months'].isin([1, 3, 6, 12, 24])].pivot(index='months', columns='scenario', values='share_longer')
      .round(3).to_string())
