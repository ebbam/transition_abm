"""
opt_search_main_text_mccall.py

Main-text figures (long-term unemployment rate; unemployment-duration Wasserstein distance) with the McCall
rational-expectations benchmark added as one more line, to show what a main-text comparison would look like.
No new simulations:
  - main text: the six model variants in the N25 cache behind the paper figures
               (cached_results/model_results_N25.pkl), as plotted by auto_run_model_modified.py
  - McCall:    the 10 strict McCall runs (mccall_lm, cache tag "ws") from opt_search_benchmark.py
McCall runs inside the main-text reference model (otj_cyclical_e_disc) with its calibrated parameters; only the
unemployed search rule differs.

The first run loads the 9.6 GB N25 cache once and saves a small extract (main_text_all_models_extract.pkl) in
the output folder; later runs read only the extract.

WRITES ONLY INSIDE OUT_DIR (opt_search_benchmark/main_text_with_mccall/).

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_main_text_mccall.py
"""

import os
import sys
import glob
import pickle
from unittest import mock

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# collate_macro_vars re-saves its collated CSVs on import; block that write.
with mock.patch('pandas.DataFrame.to_csv'):
    from collate_macro_vars import macro_observations
import plot_funs
from plot_funs import (plot_ltuer, plot_uer_vac, plot_duration_wasserstein_over_time,
                       plot_duration_wasserstein_rank_heatmap, plot_applications_and_composition,
                       plot_wage_ratio_by_duration)
from plot_style import add_shared_legend
from model_colors import MODEL_COLORS

CALIB_DATE = ["2001-01-01", "2024-05-01"]
CALIB_V_LINE = ["2000-12-01", "2019-05-01"]
DELAY = 25
CONFIDENCE_LEVEL = 0.95

BASE = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/figures/covid_oos/")
N25_PKL = os.path.join(BASE, "cached_results/model_results_N25.pkl")
# MCCALL_REF=otj_disc: McCall from the 5-run otj_disc rerun (b = 0, raw network weights), figures to
# main_text_with_mccall_otj_disc/; the main-text extract is read from the original folder (not rewritten)
MCCALL_REF = os.environ.get('MCCALL_REF', '')
# MCCALL_SCEN=mccall_recal_lm (with MCCALL_REF=otj_disc): McCall with its own recalibrated d_u/gamma_u, figures to
# main_text_with_mccall_recal_otj_disc/ (the earlier folders are not rewritten)
MCCALL_SCEN = os.environ.get('MCCALL_SCEN', 'mccall_b0_raw_lm')
assert not (MCCALL_SCEN != 'mccall_b0_raw_lm' and not MCCALL_REF), "MCCALL_SCEN needs MCCALL_REF=otj_disc"
_RECAL = MCCALL_SCEN == 'mccall_recal_lm'
OPT_RUN_DIR = os.path.join(BASE, "opt_search_benchmark/" + ("overnight_N5_otj_disc/" if MCCALL_REF else "overnight_N10/"))
OUT_DIR = os.path.join(BASE, "opt_search_benchmark/main_text_with_mccall" + ("_recal" if _RECAL else "")
                       + ("_otj_disc/" if MCCALL_REF else "/"))
FIG_DIR = os.path.join(OUT_DIR, "figures/")
EXTRACT_PKL = os.path.join(BASE, "opt_search_benchmark/main_text_with_mccall/main_text_all_models_extract.pkl")

MCCALL_LABEL = "Rational Expectations: McCall" + (" (Recalibrated)" if _RECAL else "")
MCCALL_COLOR = "#E31A1C"   # red: the paper's palette already uses blues, purples and oranges


def _out(*parts):
    """Path inside OUT_DIR; refuses anything else."""
    p = os.path.abspath(os.path.join(*parts))
    assert p.startswith(os.path.abspath(OUT_DIR)), f"refusing to write outside {OUT_DIR}: {p}"
    return p


os.makedirs(_out(FIG_DIR), exist_ok=True)


def aggregate_runs(run_list):
    """Mean / std / CI across runs (as aggregate_runs in opt_search_benchmark.py)."""
    from scipy.stats import norm
    n_min = min(len(d) for d in run_list)
    template = run_list[0].iloc[:n_min]
    cols = [c for c in template.select_dtypes(include=[np.number]).columns if c not in ('Time Step', 'sim_id')]
    stacked = np.stack([d[cols].iloc[:n_min].to_numpy(dtype=float) for d in run_list], axis=0)
    mean, std = np.nanmean(stacked, axis=0), np.nanstd(stacked, axis=0)
    margin = norm.ppf((1 + CONFIDENCE_LEVEL) / 2) * std / np.sqrt(len(run_list))
    out = {'DATE': template['DATE'].to_numpy()}
    if 'Time Step' in template:
        out['Time Step'] = template['Time Step'].to_numpy()
    for k, c in enumerate(cols):
        out[c] = mean[:, k]
        out[f'{c}_std'] = std[:, k]
        out[f'{c}_ci_lower'] = mean[:, k] - margin[:, k]
        out[f'{c}_ci_upper'] = mean[:, k] + margin[:, k]
    return pd.DataFrame(out)


# ── Main-text models (extract from the N25 cache once) ────────────────────────
if os.path.exists(EXTRACT_PKL):
    print(f"Loading main-text extract from {EXTRACT_PKL}")
    with open(EXTRACT_PKL, 'rb') as f:
        main = pickle.load(f)
else:
    print(f"Loading the N25 cache (9.6 GB, several minutes): {N25_PKL}", flush=True)
    with open(N25_PKL, 'rb') as f:
        cached = pickle.load(f)
    main = {'results': cached['filtered_model_results'],
            'ue_stock': {k: v[['Time Step', 'UEDuration', 'sim_id']].copy()
                         for k, v in cached['filtered_ue_stock_dfs'].items()}}
    del cached
    with open(_out(EXTRACT_PKL), 'wb') as f:
        pickle.dump(main, f)
    print(f"  saved extract to {EXTRACT_PKL}", flush=True)
print(f"  main-text models: {list(main['results'])}")

# ── McCall (10 strict runs) ───────────────────────────────────────────────────
pk = glob.glob(os.path.join(OPT_RUN_DIR, f"{MCCALL_SCEN}_*_N5.pkl" if MCCALL_REF else "mccall_lm_*_N10_ws.pkl"))
assert len(pk) == 1, f"expected one McCall cache, found {pk}"
with open(pk[0], 'rb') as f:
    mc = pickle.load(f)
mc_runs = []
for g in mc['grouped']:
    g = g.copy()
    if 'LTUER' not in g:
        g['LTUER'] = g['LT Unemployed Persons'] / g['Unemployment']
    mc_runs.append(g)
print(f"  McCall: {len(mc_runs)} runs from {os.path.basename(pk[0])}")

res = dict(main['results'])
res[MCCALL_LABEL] = aggregate_runs(mc_runs)
stock = dict(main['ue_stock'])
stock[MCCALL_LABEL] = mc['ue_stock']
colors = {k: v for k, v in MODEL_COLORS.items() if k in main['results']}
colors[MCCALL_LABEL] = MCCALL_COLOR

obs = macro_observations.loc[(macro_observations['DATE'] >= CALIB_DATE[0]) &
                             (macro_observations['DATE'] <= CALIB_DATE[1])].dropna(subset=['VACRATE'])
obs = obs.reset_index(drop=True).copy()
obs['DATE'] = pd.to_datetime(obs['DATE'])
survey = pd.read_csv(os.path.join(PROJECT_ROOT, "data/ltuer_cps_data_new.csv"))

fd = _out(FIG_DIR) + os.sep
plot_uer_vac(res, obs, sep=False, save=True, path=fd, calib_date=CALIB_V_LINE, plot_colors=colors)   # main text: uer_vac_single_panel
plot_ltuer(res, obs, sep=False, save=True, path=fd, colors=colors, calib_date=CALIB_V_LINE)
plot_duration_wasserstein_over_time(ue_stock_dfs=stock, survey_df=survey, calib_date=CALIB_DATE, delay=DELAY,
                                    colors=colors, save=True, path=fd, calib_v_line=CALIB_V_LINE)
plot_duration_wasserstein_rank_heatmap(ue_stock_dfs=stock, survey_df=survey, calib_date=CALIB_DATE, delay=DELAY,
                                       colors=colors, save=True, path=fd)
# ── Applications and seeker composition; re-employment wage ratio by duration ──
# A second extract from the N25 cache (seekers records and UE hires of the six variants), saved in OUT_DIR
EXTRACT2_PKL = os.path.join(OUT_DIR, "main_text_seekers_ue_hires_extract.pkl")
_EXTRACT2_OTJ = os.path.join(BASE, "opt_search_benchmark/main_text_with_mccall_otj_disc/"
                                   "main_text_seekers_ue_hires_extract.pkl")
if _RECAL and os.path.exists(_EXTRACT2_OTJ):
    EXTRACT2_PKL = _EXTRACT2_OTJ   # read the existing extract (same six models), no new copy
if os.path.exists(EXTRACT2_PKL):
    with open(EXTRACT2_PKL, 'rb') as f:
        ext2 = pickle.load(f)
else:
    print(f"Loading the N25 cache for seekers and hires (9.6 GB, several minutes): {N25_PKL}", flush=True)
    with open(N25_PKL, 'rb') as f:
        cached = pickle.load(f)
    keep = ['Time Step', 'TransitionType', 'UEDuration', 'PreSepWage', 'AcceptedWage', 'NewEntrant', 'sim_id']
    ext2 = {'seekers': cached['seekers_recs'],
            'ue_hires': {k: v.loc[v['TransitionType'] == 'UE', [c for c in keep if c in v.columns]].copy()
                         for k, v in cached['filtered_transition_dfs'].items()}}
    del cached
    with open(_out(EXTRACT2_PKL), 'wb') as f:
        pickle.dump(ext2, f)
    print(f"  saved extract to {EXTRACT2_PKL}", flush=True)

# Applications per unemployed seeker (top) and employed share of seekers (bottom), as in the main text
seek = dict(ext2['seekers'])
mc_seek = []
for s_ in mc['seekers']:
    s_ = s_.copy()
    if 'Application Effort (U)' not in s_:
        s_['Application Effort (U)'] = s_['Applications Sent (Unemployed)'] / s_['Unemployed Seekers']
    mc_seek.append(s_)
seek[MCCALL_LABEL] = aggregate_runs(mc_seek)
comp = pd.read_csv(os.path.join(PROJECT_ROOT, '../data/behav_params/Eeckhout_Replication/'
                                'comp_searchers_s_series_abm_validation.csv'))
qmap = {"Q1": "-01-01", "Q2": "-04-01", "Q3": "-07-01", "Q4": "-10-01"}
comp['DATE'] = comp['date'].replace(qmap, regex=True).pipe(pd.to_datetime)
comp = comp.set_index('DATE').resample('MS').asfreq()
comp['comp_searchers_s'] = comp['comp_searchers_s'].interpolate(method='linear')
comp = comp.reset_index().rename(columns={"comp_searchers_s": "Seeker Composition"})
comp = comp[(comp['DATE'] >= CALIB_DATE[0]) & (comp['DATE'] <= CALIB_DATE[1])]
plot_applications_and_composition(seek, res, comp, save=True, path=fd, colors=colors, calib_v_line=CALIB_V_LINE)

# Re-employment wage ratio by unemployment duration. McCall's per-hire record excludes new entrants' first
# jobs, so they are excluded from the paper variants too (the paper's own figure includes them).
trans = {k: v[~v['NewEntrant'].astype(bool)] if 'NewEntrant' in v else v for k, v in ext2['ue_hires'].items()}
h = mc['ue_hires']
trans[MCCALL_LABEL] = pd.DataFrame({'Time Step': h['Time Step'], 'TransitionType': 'UE',
                                    'UEDuration': h['UEDuration'], 'PreSepWage': 1.0,
                                    'AcceptedWage': h['ratio'].astype(float), 'sim_id': h['sim_id']})
_orig_save = plot_funs.save_plot_standard


def _save_with_legend(fig, path, *a, **k):
    add_shared_legend(fig, {n: colors[n] for n in trans}, ncol=3)
    _orig_save(fig, path, *a, **k)


plot_funs.save_plot_standard = _save_with_legend
try:
    plot_wage_ratio_by_duration(trans, delay=DELAY, colors=colors, save=True, path=fd)
finally:
    plot_funs.save_plot_standard = _orig_save

print(f"\nDone. Figures in {FIG_DIR}")
