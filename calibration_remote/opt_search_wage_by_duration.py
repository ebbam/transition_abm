"""
opt_search_wage_by_duration.py  (2026-12-07; rebinned the same day to the paper's bins)

Re-employment wage by months unemployed: accepted wage / previous wage of hires out of unemployment (the benchmark's
per-hire record ue_hires: new entrants' first jobs excluded), after the burn-in (Time Step >= 25), for the six search
rules, against the DWS schedule. Bins as in the paper's figure (plot_funs.plot_wage_ratio_by_duration):
0-3, 3-6, 6-12, 12-24, 24-48, 48+ months (left-closed).

Model: per-run bin means, then mean and 95% CI across runs, from the benchmark caches (N25 in overnight_N25_otj_disc/;
sticky and Bayesian from their N5 caches in overnight_N5_otj_disc/, as in the other benchmark figures).
Data: data/res_wage_dists.csv, the paper's DWS estimate of the average accepted wage relative to the pre-displacement
wage by months unemployed (lm_preds_fit; the same series the paper model uses as its reservation wage), averaged over
the months of each bin that it covers: it stops at 36 months, so 24-48 uses months 24-36 and there is no 48+ value.
Band +-1.96 x the bin's mean standard error (lm_se). Displaced workers only.

Writes only overnight_N25_otj_disc/variants_stock_all/figures/reemployment_wage_by_duration.png and
reemployment_wage_by_duration.csv next to the figures folder.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_wage_by_duration.py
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
DELAY = 25
MODELS = {   # labels and colours as in opt_search_benchmark; cache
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
EDGES = [0, 3, 6, 12, 24, 48, np.inf]
LABELS = ['0–3m', '3–6m', '6–12m', '12–24m', '24–48m', '48+m']
DWS_MONTHS = {'0–3m': (0, 2), '3–6m': (3, 5), '6–12m': (6, 11), '12–24m': (12, 23), '24–48m': (24, 36)}

_d = pd.read_csv(os.path.join(HERE, "data/res_wage_dists.csv")).set_index('dur_unemp')
dws = pd.Series({b: _d['lm_preds_fit'].loc[lo:hi].mean() for b, (lo, hi) in DWS_MONTHS.items()})
dws_half = pd.Series({b: 1.96 * _d['lm_se'].loc[lo:hi].mean() for b, (lo, hi) in DWS_MONTHS.items()})

x = np.arange(len(LABELS))
fig, ax = plt.subplots(figsize=(ps.TEXTWIDTH, ps.TEXTWIDTH * 0.5))
rows = []
for n, (lab, col, pat) in MODELS.items():
    f = sorted(glob.glob(os.path.join(B, pat)))
    assert len(f) == 1, (n, f)
    with open(f[0], 'rb') as fh:
        h = pickle.load(fh)['ue_hires']
    h = h[h['Time Step'] >= DELAY].copy()
    h['bin'] = pd.cut(h['UEDuration'], bins=EDGES, labels=LABELS, right=False)
    per = h.groupby(['sim_id', 'bin'], observed=False)['ratio'].mean().unstack('bin').reindex(columns=LABELS)
    mean = per.mean(axis=0)
    half = 1.96 * per.std(axis=0, ddof=1) / np.sqrt(per.notna().sum(axis=0))
    n_hires = h.groupby('bin', observed=False).size().reindex(LABELS)
    ax.plot(x, mean.values, color=col, marker='o', markersize=3, lw=1.2)
    ax.fill_between(x, (mean - half).values, (mean + half).values, color=col, alpha=0.2, lw=0)
    rows.append(pd.DataFrame({'scenario': n, 'bin': LABELS, 'mean': mean.values, 'ci_half_width': half.values,
                              'n_hires': n_hires.values, 'runs': per.shape[0]}))
xd = x[:len(dws)]
ax.plot(xd, dws.values, color='black', ls='--', marker='s', markersize=3, lw=1.2)
ax.fill_between(xd, (dws - dws_half).values, (dws + dws_half).values, color='black', alpha=0.1, lw=0)
ax.axhline(1.0, color='grey', ls=':', lw=0.8)
ax.set_xticks(x, LABELS)
ax.set_xlabel("Months Unemployed at Hire")
ax.set_ylabel("Accepted / Previous Wage")
ax.set_title("Re-Employment Wage by Months Unemployed", fontweight='bold', fontsize=9)
plt.tight_layout()
ps.add_shared_legend(fig, {lab: col for lab, col, _ in MODELS.values()}, ncol=2,
                     extra_handles=[Line2D([0], [0], color='black', ls='--', marker='s', markersize=3,
                                           label='DWS (Observed, Displaced Workers)')])
ps.save_plot_standard(fig, os.path.join(D, "figures/reemployment_wage_by_duration.png"), aspect_ratio=0.5)
out = pd.concat(rows)
out.to_csv(os.path.join(D, "reemployment_wage_by_duration.csv"), index=False)
print("DWS by bin:", dws.round(3).to_dict())
print(out.pivot(index='bin', columns='scenario', values='mean').reindex(LABELS).round(3).to_string())
print(out.pivot(index='bin', columns='scenario', values='n_hires').reindex(LABELS).to_string())
