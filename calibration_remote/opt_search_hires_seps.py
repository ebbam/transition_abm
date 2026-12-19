"""
opt_search_hires_seps.py  (2026-12-07)

Monthly worker-flow rates of the six search rules against JOLTS (total nonfarm, seasonally adjusted;
data/macro_vars/collated_jolts.csv, the series plot_funs.hires_seps_rate compares against). Model rates, all per
employed worker:
  hires rate       = Hires / Employment                         (all hires, out of unemployment and job-to-job) vs JOLTS hires
  separations rate = (Separations + EE_Transitions) / Employment (Separations include retirements)  vs JOLTS separations
  layoff rate      = (Separations - Retirees) / Employment      (separations into unemployment: d_u, gamma_u)
                                                                  vs JOLTS layoffs and discharges (excludes retirements)
  job-to-job rate  = EE_Transitions / Employment                 vs JOLTS quits (which also include quits to non-employment)
Mean across runs with 95% bands, from the benchmark caches: N25 (overnight_N25_otj_disc/) for the paper model and the
stock-offer variants, N5 (overnight_N5_otj_disc/) for sticky and Bayesian, as in the summary's other benchmark figures.
Writes only overnight_N25_otj_disc/variants_stock_all/figures/hires_seps_rate_vs_jolts.png and the CSV of means
next to it (hires_seps_rate_vs_jolts.csv).

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_hires_seps.py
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
OUT = os.path.join(B, "overnight_N25_otj_disc/variants_stock_all/")
CALIB_END = pd.Timestamp('2019-05-01')
MODELS = {   # label, colour, cache
    'empirical': ('CPS Schedule (Current ABM)', '#4D4D4D', 'overnight_N25_otj_disc/empirical_*_N25.pkl'),
    'sticky': ('Optimizing: Sticky Beliefs (5 runs)', '#08306B', 'overnight_N5_otj_disc/sticky_b862bdaf_N5.pkl'),
    'bayes_month': ('Optimizing: Bayesian Beliefs (5 runs)', '#4292C6',
                    'overnight_N5_otj_disc/bayes_month_b8f4ec6e_N5.pkl'),
    'mccall30_stock': ('McCall (30 Vacancies), Stock Offers', '#C2A5CF', 'overnight_N25_otj_disc/mccall30_stock_*_N25.pkl'),
    'mccall_all_stock': ('McCall (All Vacancies), Stock Offers', '#F1B6DA',
                         'overnight_N25_otj_disc/mccall_all_stock_*_N25.pkl'),
    'planner_fwd_stock': ('Forward-Looking Planner, Stock Offers', '#FDAE6B',
                          'overnight_N25_otj_disc/planner_fwd_stock_*_N25.pkl'),
}
RATES = [('Hires Rate', 'HIRESRATE', 'Hires Rate', 'JOLTS Hires'),
         ('Separations Rate', 'SEPSRATE', 'Separations Rate', 'JOLTS Separations'),
         ('Layoff Rate', 'LAYOFFRATE', 'Layoffs (into Unemployment)', 'JOLTS Layoffs'),
         ('Job-to-Job Rate', 'QUITSRATE', 'Job-to-Job Moves', 'JOLTS Quits')]


def _rates(g):
    g = g.copy()
    g['Layoff Rate'] = (g['Separations'] - g['Retirees']) / g['Employment']
    g['Job-to-Job Rate'] = g['EE_Transitions'] / g['Employment']
    return g

jolts = pd.read_csv(os.path.join(HERE, "data/macro_vars/collated_jolts.csv"), parse_dates=['DATE'])
fig, axes = plt.subplots(2, 2, sharex=True, figsize=(ps.TEXTWIDTH, ps.TEXTWIDTH * 0.8))
axes = list(axes.flat)
rows = []
for k, (lab, col, pat) in MODELS.items():
    f = sorted(glob.glob(os.path.join(B, pat)))
    assert len(f) == 1, (k, f)
    with open(f[0], 'rb') as fh:
        res = pickle.load(fh)
    for ax, (mcol, jcol, title, _) in zip(axes, RATES):
        w = pd.concat([_rates(g).set_index('DATE')[mcol] for g in res['grouped']], axis=1)
        w = w[w.index.notna()]
        m, h = w.mean(axis=1), 1.96 * w.std(axis=1) / np.sqrt(w.shape[1])
        ax.plot(m.index, 100 * m, color=col, lw=1.0)
        ax.fill_between(m.index, 100 * (m - h), 100 * (m + h), color=col, alpha=0.15, lw=0)
        j = jolts.set_index('DATE')[jcol]
        both = pd.concat([m.rename('model'), j.rename('jolts')], axis=1).dropna()
        both = both[(both.index >= '2001-01-01') & (both.index <= CALIB_END)]
        rows.append({'scenario': k, 'rate': title, 'runs': w.shape[1], 'model_mean_pct': 100 * both['model'].mean(),
                     'jolts_mean_pct': 100 * both['jolts'].mean(),
                     'sd_ratio': both['model'].std() / both['jolts'].std(), 'corr': both['model'].corr(both['jolts'])})
for i, (ax, (mcol, jcol, title, jlab)) in enumerate(zip(axes, RATES)):
    ax.plot(jolts['DATE'], 100 * jolts[jcol], color='black', ls='--', lw=1.0)
    ax.set_title(f"{title}\nvs {jlab}", fontweight='bold', fontsize=9)
    if i % 2 == 0:
        ax.set_ylabel("% of Employment per Month")
    ps.shade_out_of_sample(ax, CALIB_END)
    ax.set_xlim(pd.Timestamp('2001-01-01'), pd.Timestamp('2024-05-01'))
plt.tight_layout()
ps.add_shared_legend(fig, {lab: col for lab, col, _ in MODELS.values()}, ncol=2,
                     extra_handles=[Line2D([0], [0], color='black', ls='--', label='JOLTS (Observed)')])
ps.save_plot_standard(fig, os.path.join(OUT, "figures/hires_seps_rate_vs_jolts.png"), aspect_ratio=0.8)
ps.save_plot_standard(fig, os.path.join(OUT, "figures/hires_seps_rate_vs_jolts.pdf"), aspect_ratio=0.8)
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUT, "hires_seps_rate_vs_jolts.csv"), index=False)
print(out.round(3).to_string(index=False))
