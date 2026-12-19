"""
opt_search_ladder.py

Summary table and figure for the optimizing-search benchmark (referee response): the paper's data-driven
rule against optimizing rules with and without behavioural content, and the central planner.
Reads only the cached 10-run scenarios written by opt_search_benchmark.py; runs no simulations.

  rung 1  data-driven            empirical_wg   CPS schedule (the paper's model)
  rung 2  behavioural optimizing sticky_wg, bayes_month
  rung 3  non-behavioural opt.   nb_fixed_lm, nb_rational_lm   (mean applications level-matched to rung 1)
  rung 4  frictionless           planner_match, planner_surplus

Fit metrics come from the fit summaries opt_search_benchmark.py wrote (planner/ and core/); the
unemployment-duration Wasserstein distance is recomputed here from the cached ue_stock, with the same
helper and CPS file as figure B1.

WRITES ONLY to overnight_N10/ladder/ (ladder_table.csv, figures/ladder_fit.png).

LADDER_TAG=ws: version with the 2026-11-09 overnight runs (cache tag "ws": wage-scarring reruns, the McCall
rational-expectations benchmark and the limited planner). Tagged caches and the fit summary in
overnight_N10/combined/ are used where they exist, the earlier ones otherwise; writes to overnight_N10/ladder_ws/.

Run from calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_ladder.py
    LADDER_TAG=ws ~/.venvs/transition_abm/bin/python opt_search_ladder.py
"""
import os
import sys
import glob
import re
import pickle
from unittest import mock

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# plot_funs is imported with writes disabled, as in opt_search_benchmark.py
_NO_WRITES = [mock.patch('pandas.DataFrame.to_csv'), mock.patch('matplotlib.pyplot.savefig'),
              mock.patch('matplotlib.figure.Figure.savefig')]
for _p in _NO_WRITES:
    _p.start()
from plot_style import TEXTWIDTH, ROW_HEIGHT, save_plot_standard
from plot_funs import _compute_duration_wasserstein_by_year
for _p in _NO_WRITES:
    _p.stop()

# Same settings as opt_search_benchmark.py
CALIB_DATE = ["2001-01-01", "2024-05-01"]
CALIB_END_YEAR = 2019
DELAY = 25
# LADDER_REF=otj_disc: the 5-run rerun on the otj_disc reference model (opt_search_run_otj_disc.py); every scenario's
# fit summary is read from overnight_N5_otj_disc/combined/
REF = os.environ.get('LADDER_REF', '')
N_RUNS = 5 if REF == 'otj_disc' else 10
RUN_DIR = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/"
                       + (f"overnight_N5_{REF}/" if REF else "overnight_N10/"))
TAG = os.environ.get('LADDER_TAG', '')
# LADDER_ONLY=a,b,c keeps only those scenarios, written to ladder[_TAG]_<LADDER_SUFFIX>/ (default suffix "subset")
ONLY = [x for x in os.environ.get('LADDER_ONLY', '').split(',') if x]
_sfx = f"_{os.environ.get('LADDER_SUFFIX', 'subset')}" if ONLY else ""
OUT_DIR = os.path.join(RUN_DIR, (f"ladder_{TAG}" if TAG else "ladder") + _sfx + "/")
FIG_DIR = os.path.join(OUT_DIR, "figures/")

# (scenario, label, rung, fit summary folder, colour as in opt_search_benchmark.SCENARIO_COLORS)
LADDER = [
    ('empirical_wg',    'CPS Schedule (Paper Model)',          'Data-Driven',             'planner', '#4D4D4D'),
    ('sticky_wg',       'Optimizing: Sticky Beliefs',          'Behavioural Optimizing',  'planner', '#08306B'),
    ('bayes_month',     'Optimizing: Bayesian Beliefs',        'Behavioural Optimizing',  'core',    '#4292C6'),
    ('nb_fixed_lm',     'Non-Behavioural: Fixed Beliefs',      'Non-Behavioural Optimizing', 'core', '#00441B'),
    ('nb_rational_lm',  'Non-Behavioural: Full Information',   'Non-Behavioural Optimizing', 'core', '#238B45'),
    ('nb_rational_full_lm', 'Full Information (All Vacancies)', 'Non-Behavioural Optimizing', 'combined', '#74C476'),
    ('mccall_lm',       'Rational Expectations: McCall',       'Rational Expectations',   'combined', '#7B3294'),
    ('planner_limited', 'Limited Planner (Random Hiring)',     'Frictionless Planner',    'combined', '#FD8D3C'),
    ('planner_match',   'Planner: Max Matches',                'Frictionless Planner',    'planner', '#7F2704'),
    ('planner_surplus', 'Planner: Max Surplus',                'Frictionless Planner',    'planner', '#D94801'),
]
FIT_COLS = ['UER_rmse_in', 'LTUER_rmse_in', 'mean_UER', 'mean_apps_per_u',
            'ue_wage_ratio', 'ue_share_at_or_below_prev_wage', 'ee_wage_ratio']


def _cache(name, tag=''):
    pat = re.compile(rf"^{re.escape(name)}_[0-9a-f]{{8}}_N{N_RUNS}{'_' + tag if tag else ''}\.pkl$")
    hits = [p for p in glob.glob(os.path.join(RUN_DIR, f"{name}_*.pkl")) if pat.match(os.path.basename(p))]
    assert len(hits) <= 1, f"expected one cache for {name}, found {hits}"
    return hits[0] if hits else None


if ONLY:
    LADDER = [s for s in LADDER if s[0] in ONLY]
if REF == 'otj_disc':
    LADDER = [
        ('empirical',               'CPS Schedule (Paper Model)',          'Data-Driven',                'combined', '#4D4D4D'),
        ('sticky',                  'Optimizing: Sticky Beliefs',          'Behavioural Optimizing',     'combined', '#08306B'),
        ('bayes_month',             'Optimizing: Bayesian Beliefs',        'Behavioural Optimizing',     'combined', '#4292C6'),
        ('nb_fixed_lm',             'Non-Behavioural: Fixed Beliefs',      'Non-Behavioural Optimizing', 'combined', '#00441B'),
        ('nb_rational_lm',          'Non-Behavioural: Full Information',   'Non-Behavioural Optimizing', 'combined', '#238B45'),
        ('nb_rational_full_raw_lm', 'Full Information (All Vacancies)',    'Non-Behavioural Optimizing', 'combined', '#74C476'),
        ('mccall_b0_raw_lm',        'Rational Expectations: McCall',       'Rational Expectations',      'combined', '#7B3294'),
        # McCall with its own recalibrated d_u/gamma_u; fit summary from the subset run that includes it
        ('mccall_recal_lm',         'McCall (Recalibrated)',               'Rational Expectations',      os.environ.get('LADDER_RECAL_SUB', 'core5_recal'), '#C51B7D'),
        ('planner_limited',        'Limited Planner (Random Hiring)',     'Frictionless Planner',       'combined', '#FD8D3C'),
        ('planner_match',           'Planner: Max Matches',                'Frictionless Planner',       'combined', '#7F2704'),
        ('planner_surplus',         'Planner: Max Surplus',                'Frictionless Planner',       'combined', '#D94801'),
    ]
    if ONLY:
        LADDER = [s for s in LADDER if s[0] in ONLY]
# Untagged ladder: the new benchmarks only exist as tagged runs
if not TAG and not REF:
    LADDER = [s for s in LADDER if s[3] != 'combined']
# Tagged ladder: tagged caches and the combined fit summary where they exist
use_tag = {name: bool(TAG and _cache(name, TAG)) for name, *_ in LADDER}
LADDER = [(n, l, r, 'combined' if use_tag[n] else sub, c) for n, l, r, sub, c in LADDER]
missing = [n for n, *_ in LADDER if not (_cache(n, TAG) if use_tag[n] else _cache(n))]
if missing:
    print(f"no cache for {missing}; left out")
    LADDER = [s for s in LADDER if s[0] not in missing]

# Fit metrics from the existing fit summaries
fits = {sub: pd.read_csv(os.path.join(RUN_DIR, sub, "fit_summary.csv"), index_col='scenario')
        for sub in {s[3] for s in LADDER}}
rows = []
for name, label, rung, sub, _ in LADDER:
    r = fits[sub].loc[name].reindex(FIT_COLS)
    rows.append({'scenario': name, 'label': label, 'rung': rung, **r.to_dict()})
table = pd.DataFrame(rows).set_index('scenario')

# Duration Wasserstein (months), mean over years, in-sample (<= 2019) and out-of-sample (> 2019)
survey = pd.read_csv(os.path.join(PROJECT_ROOT, "data/ltuer_cps_data_new.csv"))
stock = {}
for name, *_ in LADDER:
    with open(_cache(name, TAG) if use_tag[name] else _cache(name), 'rb') as f:
        stock[name] = pickle.load(f)['ue_stock']
ws = _compute_duration_wasserstein_by_year(stock, survey, CALIB_DATE, delay=DELAY)
ws_in = ws[ws['Year'] <= CALIB_END_YEAR].groupby('Model')['Wasserstein'].mean()
ws_out = ws[ws['Year'] > CALIB_END_YEAR].groupby('Model')['Wasserstein'].mean()
table['duration_wasserstein_in'] = ws_in.reindex(table.index)
table['duration_wasserstein_out'] = ws_out.reindex(table.index)

os.makedirs(FIG_DIR, exist_ok=True)
table.to_csv(os.path.join(OUT_DIR, "ladder_table.csv"))
print(table.drop(columns=['label']).round(4).to_string())

# Figure: three fit metrics, one bar per rule, coloured by rule, grouped by rung
panels = [('UER_rmse_in', 'UER RMSE\n(In-Sample)'),
          ('LTUER_rmse_in', 'LTUER RMSE\n(In-Sample)'),
          ('duration_wasserstein_in', 'Duration Wasserstein\n(Months, In-Sample)')]
_h = ROW_HEIGHT * 1.2 * max(1.0, len(LADDER) / 7)
fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, _h), sharey=True)
y = np.arange(len(table))[::-1]
for ax, (col, title) in zip(axes, panels):
    ax.barh(y, table[col], color=[s[4] for s in LADDER], height=0.7)
    ax.set_title(title, fontweight='bold', fontsize=8)
    ax.tick_params(axis='x', labelsize=7)
    ax.tick_params(axis='y', which='both', length=0)
    ax.grid(axis='x', alpha=0.3)
    ax.set_axisbelow(True)
    # light separators between rungs
    for b in [i for i in range(1, len(LADDER)) if LADDER[i][2] != LADDER[i - 1][2]]:
        ax.axhline(y[b] + 0.5, color='grey', linewidth=0.5, linestyle=':')
axes[0].set_yticks(y)
axes[0].set_yticklabels(table['label'], fontsize=7)
plt.tight_layout()
save_plot_standard(fig, os.path.join(FIG_DIR, "ladder_fit.png"), aspect_ratio=_h / TEXTWIDTH,
                   apply_grid=False)   # x grid only; the default minor grid adds y ticks between bars
print(f"Wrote {OUT_DIR}ladder_table.csv and {FIG_DIR}ladder_fit.png")
