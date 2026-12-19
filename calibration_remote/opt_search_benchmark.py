"""
opt_search_benchmark.py

Diagnostic runs for the optimizing-search benchmark (referee response).

Runs the reference model (otj_cyclical_e_disc, calibrated params held fixed) with
alternative rules for unemployed application effort:
  - "empirical":   the CPS schedule draw (current ABM)
  - "sticky":      marginal-benefit rule, sticky beliefs (eq. 10, h = 0), reservation wage
  - "sticky_cps":  the same rule with (p_bar, r, omega, kappa) calibrated jointly to the CPS applications profile
                   (job_search_notebook.ipynb, "Calibration to the CPS applications profile"); its outputs go to
                   overnight_N<N>/cps_calibration/ unless OPT_OUT_SUBDIR is set, so earlier outputs are untouched
  - "bayes_month": marginal-benefit rule, Bayesian beliefs (one failure per month), reservation wage
  - "fixed":       non-behavioural benchmark: beliefs never erode, no reservation wage
  - "rational":    non-behavioural benchmark: full information on last period's competition,
                   no reservation wage
  - "planner_match" / "planner_surplus": central planner assigns every seeker's application one-to-one each
                   month (unemployed and the employed who search; OTJ search at the fixed 7% share), maximising
                   matches, or matches and then surplus over each worker's previous wage; no reservation wages
                   (planner_assign in opt_search_funs.py)
  - "empirical_wg" / "sticky_wg": fresh runs of "empirical" / "sticky" that also record the wage outcomes of hires
The planner and *_wg scenarios run only when named in OPT_SCENARIOS; their outputs go to overnight_N<N>/planner/
unless OPT_OUT_SUBDIR is set:
    OPT_SCENARIOS=empirical_wg,sticky_wg,planner_match,planner_surplus
The two non-behavioural benchmarks run at the behavioural cost (kappa = 0.015) and level-matched
("_lm": kappa set so mean applications match the empirical scenario: offline guess, then
refined with single-run ABM probes; probe log saved to level_match_<scenario>.json).
See OPT_SEARCH_DEFAULTS / optimal_application_set in opt_search_funs.py and the
"Optimizing benchmark for the ABM" section of job_search_notebook.ipynb.

Outputs (figures A1-A8, B1 duration Wasserstein, B3 applications by duration, B5 wage outcomes of hires,
fit summary) are regenerated after every finished scenario, so partial results are usable if the run stops.
B5 and the wage columns of the fit summary need runs made after the wage-outcome record was added
(2026-11-09); older caches are left out of B5 and get NaN there.
Each scenario is cached under a hash of its overrides.

WRITES ONLY INSIDE OUTPUT_PATH (see _out below).

Run interactively in VS Code "Run in Interactive Window", or from calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_benchmark.py
"""

import os
import sys
import json
import time
import pickle
import random
import hashlib
import traceback
from copy import deepcopy
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# This script writes ONLY to OUTPUT_PATH below. Two shared modules have side-effect writes:
# collate_macro_vars re-saves its collated CSVs on import, and network_input_builder("full_omn")
# saves occupational_va_shocks.png to the Overleaf Dropbox folder. Both are disabled here.
_NO_WRITES = [mock.patch('pandas.DataFrame.to_csv'), mock.patch('matplotlib.pyplot.savefig'),
              mock.patch('matplotlib.figure.Figure.savefig')]
for _p in _NO_WRITES:
    _p.start()
from network_input_builder import network_input_builder
from model_fun_opt import run_single_opt
from collate_macro_vars import gdp_dat, macro_observations, tightness
from abm_funs import duration_to_prob_dict, applications_sent, reservation_wage, res_wage_dat
from opt_search_funs import OPT_SEARCH_DEFAULTS, optimal_application_set, rho_tilde_row
from plot_style import TEXTWIDTH, ROW_HEIGHT, save_plot_standard, add_shared_legend, shade_out_of_sample
from plot_funs import (plot_uer_vac, plot_ltuer, plot_bev_curve_color, plot_cd_vs_td, plot_trans_rates,
                       plot_seeker_comp_line, plot_applications_and_composition, plot_market_tightness,
                       plot_gender_pay_gap_ts, plot_duration_wasserstein_rank_heatmap,
                       plot_duration_wasserstein_over_time, plot_duration_wasserstein_rank_heatmap_monthly,
                       plot_duration_wasserstein_over_time_monthly)

# ── Settings ──────────────────────────────────────────────────────────────────
NW          = "full_omn"
CALIB_DATE  = ["2001-01-01", "2024-05-01"]
CALIB_END   = "2019-05-01"   # in-sample window used for the fit summary
CALIB_V_LINE = ["2000-12-01", "2019-05-01"]
DELAY       = 25
N_SIMS      = int(os.environ.get('OPT_N_SIMS', 10))   # OPT_N_SIMS=1 for a quick smoke test
FORCE_RERUN = False
N_PARALLEL  = int(os.environ.get('OPT_PARALLEL', 1))   # OPT_PARALLEL=5: the runs of a scenario in parallel processes
CONFIDENCE_LEVEL = 0.95
KAPPA_BEHAV = 0.015          # cost used by the behavioural rules (notebook round 3)

OUTPUT_PATH = os.path.join(
    PROJECT_ROOT,
    f"output/calib_final/{NW}/exog_vac/figures/covid_oos/opt_search_benchmark/"
)
# Reference model: OPT_REF_MODEL=otj_disc runs every scenario on Behavioural w.o. Cyc. OTJ w. RW (fixed 7% on-the-job
# search, its own calibrated parameters) in a separate folder; caches are keyed on the scenario overrides only, so the
# two reference models must never share a RUN_DIR
REF_MODEL = os.environ.get('OPT_REF_MODEL', 'otj_cyclical_e_disc')
assert REF_MODEL in ('otj_cyclical_e_disc', 'otj_disc'), f"unknown OPT_REF_MODEL {REF_MODEL}"
RUN_DIR = os.path.join(OUTPUT_PATH, f"overnight_N{N_SIMS}" + ("" if REF_MODEL == 'otj_cyclical_e_disc'
                                                               else f"_{REF_MODEL}") + "/")
# Outputs (figures, fit summary) can go to a subfolder of RUN_DIR, e.g. OPT_OUT_SUBDIR=core for a re-plot of a
# scenario subset from the cached runs; caches and level-match logs are always read from RUN_DIR
_only = [x for x in os.environ.get('OPT_SCENARIOS', '').split(',') if x]   # e.g. OPT_SCENARIOS=empirical,sticky
_out_subdir = os.environ.get("OPT_OUT_SUBDIR") or (
    "planner" if any(n.startswith('planner') or n.endswith('_wg') for n in _only)
    else "cps_calibration" if (not _only or "sticky_cps" in _only) else "")
OUT_DIR = os.path.join(RUN_DIR, _out_subdir + "/") if _out_subdir else RUN_DIR
FIG_DIR = os.path.join(OUT_DIR, "figures/")


def _out(*parts):
    """Path inside OUTPUT_PATH; refuses anything else."""
    p = os.path.abspath(os.path.join(*parts))
    assert p.startswith(os.path.abspath(OUTPUT_PATH)), f"refusing to write outside OUTPUT_PATH: {p}"
    return p


os.makedirs(_out(FIG_DIR), exist_ok=True)

# Scenarios in run order (most important first). "kappa": "level_match" is resolved after the
# empirical scenario has run (mean applications per seeker of the empirical scenario).
SCENARIOS = {
    'empirical': {},
    'sticky': {'u_search_rule': 'sticky',
               'opt_search_params': {'p_bar': 0.20, 'kappa': KAPPA_BEHAV,
                                     'beta0': 1.0, 'omega': 0.10, 'r': 0.10}},
    'bayes_month': {'u_search_rule': 'bayes_month',
                    'opt_search_params': {'p_bar': 0.30, 'kappa': KAPPA_BEHAV, 'N0': 2.0}},
    'nb_fixed_lm': {'u_search_rule': 'fixed',
                    'opt_search_params': {'p_bar': 0.20, 'beta0': 1.0, 'kappa': 'level_match',
                                          'use_res_wage': False}},
    'nb_rational_lm': {'u_search_rule': 'rational',
                       'opt_search_params': {'p_bar': 0.20, 'kappa': 'level_match',
                                             'use_res_wage': False}},
    'nb_fixed': {'u_search_rule': 'fixed',
                 'opt_search_params': {'p_bar': 0.20, 'beta0': 1.0, 'kappa': KAPPA_BEHAV,
                                       'use_res_wage': False}},
    'nb_rational': {'u_search_rule': 'rational',
                    'opt_search_params': {'p_bar': 0.20, 'kappa': KAPPA_BEHAV,
                                          'use_res_wage': False}},
    'sticky_r105': {'u_search_rule': 'sticky',
                    'opt_search_params': {'p_bar': 0.30, 'kappa': KAPPA_BEHAV,
                                          'beta0': 1.0, 'omega': 0.10, 'r': 0.105}},
    'sticky_cps': {'u_search_rule': 'sticky',
                   'opt_search_params': {'p_bar': 0.20, 'kappa': 0.0169,
                                         'beta0': 1.0, 'omega': 0.10, 'r': 0.10}},
    # Central planner (planner_assign in opt_search_funs.py)
    'planner_match':   {'u_search_rule': 'planner', 'opt_search_params': {'planner_objective': 'matches'}},
    'planner_surplus': {'u_search_rule': 'planner', 'opt_search_params': {'planner_objective': 'surplus'}},
    # Full-information rule with full information on offers too (every vacancy in the connected occupations,
    # as mccall_lm), so it differs from mccall_lm only by the reservation wage
    'nb_rational_full_lm': {'u_search_rule': 'rational',
                            'opt_search_params': {'p_bar': 0.20, 'kappa': 'level_match', 'use_res_wage': False,
                                                  'full_offer_set': True}},
    # Rational-expectations (McCall) benchmark: true pick probabilities (as "rational") and the McCall
    # reservation wage (b = 0.4 x previous wage, beta = 0.996, last month's job-finding rate in the worker's
    # occupation, last month's separation rate); full information on offers: every vacancy in the connected
    # occupations, weighted by the network (full_offer_set); applications level-matched to the paper model
    'mccall_lm': {'u_search_rule': 'mccall',
                  'opt_search_params': {'p_bar': 0.20, 'kappa': 'level_match', 'use_res_wage': True,
                                        'mccall_b': 0.4, 'mccall_beta': 0.996, 'full_offer_set': True}},
    # McCall baseline without any benefit from unemployment (b = 0), consistent with the main-text model, which
    # has no unemployment income; mccall_lm (b = 0.4) is kept as a robustness check
    'mccall_b0_lm': {'u_search_rule': 'mccall',
                     'opt_search_params': {'p_bar': 0.20, 'kappa': 'level_match', 'use_res_wage': True,
                                           'mccall_b': 0.0, 'mccall_beta': 0.996, 'full_offer_set': True}},
    # Raw-network-weight ranking (rank_weight='raw'): vacancies valued with the raw network weights, as in the
    # paper model, instead of the percentile rank rho_tilde. kappa0 = starting point for level matching, from
    # single-run diagnostics (diagnostics_mccall/rawrank_*)
    'mccall_b0_raw_lm': {'u_search_rule': 'mccall',
                         'opt_search_params': {'p_bar': 0.20, 'kappa': 'level_match', 'kappa0': 0.00012,
                                               'use_res_wage': True, 'mccall_b': 0.0, 'mccall_beta': 0.996,
                                               'full_offer_set': True, 'rank_weight': 'raw'}},
    'nb_rational_full_raw_lm': {'u_search_rule': 'rational',
                                'opt_search_params': {'p_bar': 0.20, 'kappa': 'level_match', 'kappa0': 0.0009,
                                                      'use_res_wage': False, 'full_offer_set': True,
                                                      'rank_weight': 'raw'}},
    # Limited planner: sets application counts and target occupations, hiring stays random
    # (planner_limited_assign in opt_search_funs.py)
    'planner_limited': {'u_search_rule': 'planner_limited',
                        'opt_search_params': {'planner_apps_per_u': 5.34, 'planner_apps_per_e': 1.0}},
}
# Fresh runs of 'empirical' and 'sticky' (same settings) that also record the wage outcomes of hires; their
# cached runs predate that record. Separate names, so the caches behind the earlier outputs stay untouched.
SCENARIOS['empirical_wg'] = deepcopy(SCENARIOS['empirical'])
SCENARIOS['sticky_wg'] = deepcopy(SCENARIOS['sticky'])
# McCall with its own separation parameters: d_u and gamma_u re-estimated by ABC-SMC with the McCall rule in place
# (opt_search_recalibrate.py, posterior-weighted means in recalibration_otj_disc/mccall_estimate.json, 2026-11-25).
# Top-level d_u/gamma_u override the reference model's values in run_scenario. kappa is held at the value used in
# the ABC calibration (level_match_mccall_b0_raw_lm.json), so these runs are the model that was calibrated; mean
# applications are reported in fit_summary.csv to check they stay near the CPS-schedule target.
SCENARIOS['mccall_recal_lm'] = deepcopy(SCENARIOS['mccall_b0_raw_lm'])
SCENARIOS['mccall_recal_lm']['opt_search_params']['kappa'] = 0.0001846
SCENARIOS['mccall_recal_lm']['opt_search_params'].pop('kappa0')
SCENARIOS['mccall_recal_lm'].update({'d_u': 0.011234836625878932, 'gamma_u': 0.04603193396154345})
# Variants kept for the paper (opt_search_variants.py): McCall-30, McCall-all, forward-looking planner; kappa from the
# data month (None until opt_search_kappa_data.py has run; such a scenario is skipped when named)
import opt_search_variants as _ov
for _n in _ov.VARIANTS:
    SCENARIOS[_n] = _ov.variant(_n, required=False)
# Run only when named in OPT_SCENARIOS
OPT_IN_SCENARIOS = ['planner_match', 'planner_surplus', 'planner_limited', 'mccall_lm', 'mccall_b0_lm', 'mccall_b0_raw_lm', 'nb_rational_full_raw_lm', 'nb_rational_full_lm', 'empirical_wg', 'sticky_wg', 'mccall_recal_lm',
                    *_ov.VARIANTS]
SCENARIO_LABELS = {
    'empirical':      'CPS Schedule (Current ABM)',
    'sticky':         'Optimizing: Sticky Beliefs',
    'bayes_month':    'Optimizing: Bayesian Beliefs (per Month)',
    'nb_fixed_lm':    'Non-Behavioural Optimizing: Fixed Beliefs',
    'nb_rational_lm': 'Non-Behavioural Optimizing: Full Information',
    'nb_fixed':       'Non-Behavioural Optimizing: Fixed Beliefs (kappa = 0.015)',
    'nb_rational':    'Non-Behavioural Optimizing: Full Information (kappa = 0.015)',
    'sticky_r105':    'Optimizing: Sticky Beliefs (r = 0.105)',
    'sticky_cps':     'Optimizing: Sticky Beliefs (CPS-Calibrated)',
    'planner_match':   'Planner: Max Matches',
    'planner_surplus': 'Planner: Max Surplus (Over Previous Wage)',
    'planner_limited': 'Limited Planner: Directs Applications, Random Hiring',
    'mccall_lm':       'Rational Expectations: McCall',
    'mccall_b0_lm':    'Rational Expectations: McCall (b = 0)',
    'mccall_b0_raw_lm': 'Rational Expectations: McCall',
    'mccall_recal_lm': 'Rational Expectations: McCall (Recalibrated)',
    'nb_rational_full_raw_lm': 'Non-Behavioural Optimizing: Full Information (All Vacancies)',
    'nb_rational_full_lm': 'Non-Behavioural Optimizing: Full Information (All Vacancies)',
    'empirical_wg':    'CPS Schedule (Current ABM)',
    'sticky_wg':       'Optimizing: Sticky Beliefs',
    **_ov.LABELS,
}
SCENARIO_COLORS = {
    # grouped by rung: data-driven grey; behavioural optimizing blues; non-behavioural greens; planners oranges;
    # McCall (rational expectations) purple
    'empirical': '#4D4D4D', 'empirical_wg': '#4D4D4D',
    'sticky': '#08306B', 'sticky_wg': '#08306B', 'bayes_month': '#4292C6',
    'sticky_r105': '#6BAED6', 'sticky_cps': '#2171B5',
    'nb_fixed_lm': '#00441B', 'nb_rational_lm': '#238B45', 'nb_rational_full_lm': '#74C476',
    'nb_fixed': '#41AB5D', 'nb_rational': '#A1D99B',
    'planner_match': '#7F2704', 'planner_surplus': '#D94801', 'planner_limited': '#FD8D3C',
    'mccall_lm': '#7B3294', 'mccall_b0_lm': '#7B3294', 'mccall_b0_raw_lm': '#7B3294', 'nb_rational_full_raw_lm': '#74C476',
    'mccall_recal_lm': '#C51B7D',   # magenta: next to the purple of McCall at the reference parameters
    **_ov.COLORS,
}
# Wage outcomes of hires (_wage_outcomes) reported in fit_summary.csv: column -> summary name
WAGE_SUMMARY_COLS = {
    'UE Wage Ratio': 'ue_wage_ratio',
    'UE Share At Or Below Previous Wage': 'ue_share_at_or_below_prev_wage',
    'UE Share Below Reservation Wage': 'ue_share_below_res_wage',
    'UE Surplus Over Reservation Wage': 'ue_surplus_over_res_wage',
    'EE Wage Ratio': 'ee_wage_ratio',
}

# ── Reference model inputs (mirrors entry_policy_exercise.py) ────────────────
print("Building network...")
_mod_data, _net_temp, _vacs, _, _occ_shocks_dat = network_input_builder(NW, False, CALIB_DATE, delay=DELAY)
for _p in _NO_WRITES:
    _p.stop()   # writes re-enabled: everything below saves only into OUTPUT_PATH (via _out)
plt.close('all')

CALIB_CSV = os.path.join(
    PROJECT_ROOT,
    "output/calib_final/full_omn/exog_vac/"
    "calibrated_params_all_theta_signal_exog_wage_update_True.csv"
)
if REF_MODEL == 'otj_disc':
    # non-cyclical models are calibrated in the file without the theta signal
    CALIB_CSV = CALIB_CSV.replace("calibrated_params_all_theta_signal_", "calibrated_params_all_")
_param_df = pd.read_csv(CALIB_CSV)
_ref = (_param_df[_param_df['model_cat'] == REF_MODEL]
        .sort_values('Timestamp', ascending=False))
assert len(_ref), f"no calibrated parameters for {REF_MODEL} in {CALIB_CSV}"

_obs = macro_observations.loc[
    (macro_observations['DATE'] >= CALIB_DATE[0]) &
    (macro_observations['DATE'] <= CALIB_DATE[1])
].dropna(subset=['VACRATE'])
_vac_dat = _obs['VACRATE'].to_numpy()

REF_BASE_PARAMS = {
    'mod_data':           _mod_data,
    'net_temp':           _net_temp,
    'vacs':               _vacs,
    'time_steps':         int(_occ_shocks_dat.shape[1]),
    'occ_shocks_data':    _occ_shocks_dat,
    'app_effort_dat':     duration_to_prob_dict,
    'gdp_data':           gdp_dat,
    'bus_confidence_dat': gdp_dat,
    'vac_data':           _vac_dat,
    'delay':              DELAY,
    'simple_res':         False,
    'dumb_hire':          False,
    'mistake_rate':       0.1,
    'vac_method':         'exog',
    'vac_wage_update':    True,
    'steady_state':       False,
    # model spec: Behavioural w. Cyc. OTJ w. RW (otj_cyclical_e_disc) or w.o. Cyc. OTJ (otj_disc)
    'otj':                True,
    'cyc_otj':            REF_MODEL == 'otj_cyclical_e_disc',
    'cyc_ue':             False,
    'disc':               True,
    'wage_prefs':         True,
    'emp_apps':           1,
    'strict_rw':          False,
    'd_v':                None,
    'gamma_v':            None,
    # calibrated params, held fixed across scenarios
    'gamma_u': float(_ref.loc[_ref['Parameter'] == 'gamma_u', 'Value'].iloc[0]),
    'd_u':     float(_ref.loc[_ref['Parameter'] == 'd_u',     'Value'].iloc[0]),
    # theta only enters cyclical on-the-job search; None for otj_disc, as in auto_run_model_modified.py
    'theta':   (float(_ref.loc[_ref['Parameter'] == 'theta', 'Value'].iloc[0])
                if REF_MODEL == 'otj_cyclical_e_disc' else None),
}
print(f"  Reference model {REF_MODEL}: gamma_u={REF_BASE_PARAMS['gamma_u']:.4f}, "
      f"d_u={REF_BASE_PARAMS['d_u']:.5f}, theta={REF_BASE_PARAMS['theta']}", flush=True)


# ── Run / load scenarios ──────────────────────────────────────────────────────
def _monthly_dates(n):
    # One model period per month from CALIB_DATE[0], aligned with vac_data (month-start dates)
    return pd.date_range(start=CALIB_DATE[0], periods=n, freq='MS')


# OPT_CACHE_TAG=ws gives fresh caches ({name}_{key}_N<N>_ws.pkl) for scenarios that already have one, e.g. to
# add the per-hire UE record (ue_hires) without overwriting the caches behind earlier outputs
CACHE_TAG = os.environ.get('OPT_CACHE_TAG', '')


def _cache_path(name, overrides):
    key = hashlib.md5(json.dumps(overrides, sort_keys=True).encode()).hexdigest()[:8]
    tag = f"_{CACHE_TAG}" if CACHE_TAG else ""
    return _out(RUN_DIR, f"{name}_{key}_N{N_SIMS}{tag}.pkl")


def _wage_outcomes(trans, g):
    """Monthly wage outcomes of hires, from the per-hire transition log (recorded months only).
    UE excludes new entrants' first job: their 'previous wage' is the entry draw, not a job they held.
    Reservation wage = previous wage x the expected reservation-wage multiplier at the spell's duration
    (the draw each seeker actually used is not logged)."""
    t = trans[trans['Time Step'].isin(g['Time Step'])]
    ue = t[(t['TransitionType'] == 'UE') & ~t['NewEntrant'].astype(bool)].copy()
    ee = t[t['TransitionType'] == 'EE'].copy()
    mult = {d: reservation_wage(d, res_wage_dat, expectation=True) for d in ue['UEDuration'].unique()}
    ue['ratio'] = ue['AcceptedWage'] / ue['PreSepWage']
    ue['res'] = ue['PreSepWage'] * ue['UEDuration'].map(mult)
    ue['at_or_below_prev'] = ue['ratio'] <= 1.0
    ue['below_res'] = ue['AcceptedWage'] < ue['res']
    ue['surplus_rel'] = (ue['AcceptedWage'] - ue['res']) / ue['PreSepWage']
    ee['ratio'] = ee['AcceptedWage'] / ee['PreSepWage']
    gu, ge = ue.groupby('Time Step'), ee.groupby('Time Step')
    out = pd.DataFrame({
        'UE Hires (Excl. Entrants)': gu.size(),
        'UE Wage Ratio': gu['ratio'].mean(),
        'UE Share At Or Below Previous Wage': gu['at_or_below_prev'].mean(),
        'UE Share Below Reservation Wage': gu['below_res'].mean(),
        'UE Surplus Over Reservation Wage': gu['surplus_rel'].mean(),
        'EE Hires': ge.size(),
        'EE Wage Ratio': ge['ratio'].mean(),
    }).reindex(g['Time Step'].to_numpy())
    out[['UE Hires (Excl. Entrants)', 'EE Hires']] = out[['UE Hires (Excl. Entrants)', 'EE Hires']].fillna(0)
    out = out.rename_axis('Time Step').reset_index()
    out['DATE'] = g['DATE'].to_numpy()
    return out


def run_scenario(name, overrides, n_sims=N_SIMS):
    """n_sims runs of the reference model with overrides. Returns a dict of per-run lists /
    concatenated frames (each tagged with 'sim_id')."""
    grouped_runs, seekers_runs, stock_runs, abd_runs, wage_runs, hire_runs = [], [], [], [], [], []
    if N_PARALLEL > 1 and n_sims > 1:
        # forked worker processes, one run each; each reseeds from the OS (forked children would otherwise share
        # the parent's random state and produce identical runs)
        import multiprocessing as mp
        with mp.get_context('fork').Pool(min(N_PARALLEL, n_sims)) as pool:
            outs = pool.map(_run_one_reseeded, [(name, overrides, n_sims, i) for i in range(n_sims)])
    else:
        outs = [_run_one(name, overrides, n_sims, i) for i in range(n_sims)]
    for g, s, st, abd, w, h in outs:
        grouped_runs.append(g)
        seekers_runs.append(s)
        stock_runs.append(st)
        abd_runs.append(abd)
        wage_runs.append(w)
        hire_runs.append(h)
    return {'grouped': grouped_runs, 'seekers': seekers_runs,
            'ue_stock': pd.concat(stock_runs, ignore_index=True),
            'apps_by_duration': pd.concat(abd_runs, ignore_index=True),
            'wage_outcomes': wage_runs,
            'ue_hires': pd.concat(hire_runs, ignore_index=True)}


def _run_one_reseeded(args):
    seed = int.from_bytes(os.urandom(4), 'little')
    random.seed(seed)
    np.random.seed(seed)
    return _run_one(*args)


def _run_one(name, overrides, n_sims, i):
    """One run of the reference model with overrides; returns its per-run records (tagged with sim_id = i)."""
    t0 = time.time()
    params = deepcopy(REF_BASE_PARAMS)
    params.update(overrides)
    (_, sim_grouped, _, data, seekers_rec, _, _, _, _, _, ue_stock_df, trans_df) = run_single_opt(**params)
    g = sim_grouped.copy()
    g['DATE'] = _monthly_dates(len(g))
    g['LTUER'] = g['LT Unemployed Persons'] / g['Unemployment']
    g['AVGWAGE'] = g['Total_Wages'] / g['Employment']
    g['Seeker Composition'] = g['Employed Seekers'] / (g['Employed Seekers'] + g['Unemployed Seekers'])
    s = seekers_rec.copy()
    s['DATE'] = _monthly_dates(len(s))
    s['Application Effort (U)'] = s['Applications Sent (Unemployed)'] / s['Unemployed Seekers']
    s['Application Effort (E)'] = s['Applications Sent (Employed)'] / s['Employed Seekers']
    st = ue_stock_df[['Time Step', 'UEDuration']].astype('int32')
    st['sim_id'] = np.int16(i)
    abd = data['apps_by_duration'].copy()
    abd['sim_id'] = i
    # Compact per-hire UE record (for wage scarring by duration, B6); entrants' first jobs dropped
    h = trans_df[(trans_df['TransitionType'] == 'UE') & ~trans_df['NewEntrant'].astype(bool)]
    h = pd.DataFrame({'Time Step': h['Time Step'].astype('int16'),
                      'UEDuration': h['UEDuration'].astype('int16'),
                      'ratio': (h['AcceptedWage'] / h['PreSepWage']).astype('float32')})
    h['sim_id'] = np.int16(i)
    print(f"    [{name}] {i + 1}/{n_sims} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return g, s, st, abd, _wage_outcomes(trans_df, g), h


# ── Level matching for the non-behavioural benchmarks (before their ABM runs) ─
def _offline_searchers(n_agents=600, n_draws=3, seed=2026):
    """Unemployed workers from the initial network, each with n_draws monthly vacancy samples
    drawn exactly as search_and_apply does (30 draws, weighted by similarity, deduplicated)."""
    rng = random.Random(seed)
    vac_by_occ = {}
    for v in _vacs:
        vac_by_occ.setdefault(v.occupation_id, []).append(v)
    workers = [w for occ in _net_temp for w in occ.list_of_unemployed]
    out = []
    for w in rng.sample(workers, min(n_agents, len(workers))):
        occ = _net_temp[w.occupation_id]
        pool, wts = [], []
        for oid, wt in occ.neigh_nonzero:
            vs = vac_by_occ.get(oid, [])
            pool.extend(vs)
            wts.extend([wt] * len(vs))
        if not pool:
            continue
        rho = rho_tilde_row(occ.list_of_neigh_weights, occ.occupation_id)
        for _ in range(n_draws):
            draw = rng.choices(pool, weights=wts, k=min(30, len(pool)))
            seen = set()
            cands = [v for v in draw if not (id(v) in seen or seen.add(id(v)))]
            out.append((SimpleNamespace(wage=w.wage, time_unemployed=1, n_fail=0), cands, rho))
    return out


def level_match_kappa(rule, opt_params, target_apps, p_typical):
    """kappa such that mean A* over offline searchers equals target_apps (bisection in log kappa).
    For "rational", every occupation is given the typical pick probability p_typical."""
    searchers = _offline_searchers()
    fake_net = [SimpleNamespace(competition_last=p_typical) for _ in _net_temp]

    def mean_apps(kappa):
        prm = {**OPT_SEARCH_DEFAULTS, **opt_params, 'kappa': kappa}
        return np.mean([optimal_application_set(w, c, rho, None, rule, prm, net=fake_net)[1]
                        for w, c, rho in searchers])

    lo, hi = 1e-5, 1.0
    for _ in range(40):
        mid = np.sqrt(lo * hi)
        if mean_apps(mid) > target_apps:
            lo = mid
        else:
            hi = mid
    kappa = float(f"{np.sqrt(lo * hi):.4g}")
    print(f"  level-matched kappa for '{rule}': {kappa} (offline mean A* = {mean_apps(kappa):.2f}, "
          f"target {target_apps:.2f})")
    return kappa


def _mean_apps(res):
    abd = res['apps_by_duration']
    return abd['Applications Sent'].sum() / abd['Unemployed Seekers'].sum()


def abm_level_match_kappa(name, overrides, kappa0, target_apps, tol=0.03, max_probes=6):
    """Refine kappa inside the ABM (single-run probes) so mean applications per unemployed seeker
    match target_apps. The offline guess misses because vacancy stocks, wages and (for "rational")
    competition evolve in the model. Secant steps in log-log space; bracketing keeps them safe."""
    log = []
    k = kappa0
    lo, hi = None, None          # kappa giving too many / too few applications
    for i in range(max_probes):
        ov = deepcopy(overrides)
        ov['opt_search_params'] = {**ov['opt_search_params'], 'kappa': k}
        apps = _mean_apps(run_scenario(f"{name} probe {i + 1}", ov, n_sims=1))
        log.append((k, apps))
        print(f"  [{name}] probe {i + 1}: kappa = {k:.5g} -> {apps:.2f} applications (target {target_apps:.2f})",
              flush=True)
        if abs(apps / target_apps - 1) <= tol:
            break
        if apps > target_apps:
            lo = k
        else:
            hi = k
        if len(log) >= 2 and log[-1][1] != log[-2][1] and log[-1][0] != log[-2][0]:
            (k1, a1), (k2, a2) = log[-2], log[-1]
            slope = (np.log(a2) - np.log(a1)) / (np.log(k2) - np.log(k1))
            k_new = np.exp(np.log(k2) + (np.log(target_apps) - np.log(a2)) / slope) if slope < 0 else np.nan
        else:
            # first step: elasticity guess of -0.5 (offline A*(kappa) is roughly this steep)
            k_new = np.exp(np.log(k) + (np.log(target_apps) - np.log(apps)) / -0.5)
        if not np.isfinite(k_new) or (lo is not None and k_new <= lo) or (hi is not None and k_new >= hi):
            k_new = np.sqrt(lo * hi) if (lo is not None and hi is not None) else (k * 0.5 if hi is not None and lo is None else k * 2.0)
        k = float(k_new)
    best_k, best_apps = min(log, key=lambda x: abs(np.log(x[1] / target_apps)))
    best_k = float(f"{best_k:.4g}")
    print(f"  level-matched kappa for '{name}' (in ABM): {best_k} -> {best_apps:.2f} applications", flush=True)
    with open(_out(RUN_DIR, f"level_match_{name}.json"), 'w') as f:
        json.dump({'target_apps': target_apps, 'probes': log, 'kappa': best_k}, f, indent=1)
    return best_k


def _empirical_targets(res):
    abd = res['apps_by_duration']
    target = abd['Applications Sent'].sum() / abd['Unemployed Seekers'].sum()
    # Typical chance of being picked at a vacancy: vacancies per application, averaged over months
    vac = np.array([g['Vacancies'].to_numpy() for g in res['grouped']]).mean(axis=0)
    s = res['seekers']
    apps = np.array([(x['Applications Sent (Unemployed)'] + x['Applications Sent (Employed)']).to_numpy()
                     for x in s]).mean(axis=0)
    n = min(len(vac), len(apps))
    p_typ = float(np.clip(np.nanmean(vac[:n] / np.maximum(apps[:n], 1)), 0.01, 1.0))
    return target, p_typ


# ── Outputs (regenerated after every finished scenario) ──────────────────────
def aggregate_runs(run_list):
    """Mean / std / CI across runs (mirrors aggregate_simulation_results in auto_run_model_modified.py)."""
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


def _observed_inputs():
    obs = _obs.reset_index(drop=True).copy()
    obs['DATE'] = pd.to_datetime(obs['DATE'])
    rates = pd.read_csv(os.path.join(PROJECT_ROOT, 'data/transition_rates_96_24.csv'))
    rates = rates[(rates['date'] >= CALIB_DATE[0]) & (rates['date'] <= CALIB_DATE[1])].copy()
    rates['DATE'] = pd.to_datetime(rates['date'])
    comp = pd.read_csv(os.path.join(PROJECT_ROOT, '../data/behav_params/Eeckhout_Replication/'
                                    'comp_searchers_s_series_abm_validation.csv'))
    qmap = {"Q1": "-01-01", "Q2": "-04-01", "Q3": "-07-01", "Q4": "-10-01"}
    comp['DATE'] = comp['date'].replace(qmap, regex=True).pipe(pd.to_datetime)
    comp = comp.set_index('DATE').resample('MS').asfreq()
    comp['comp_searchers_s'] = comp['comp_searchers_s'].interpolate(method='linear')
    comp = comp.reset_index().rename(columns={"comp_searchers_s": "Seeker Composition"})
    comp = comp[(comp['DATE'] >= CALIB_DATE[0]) & (comp['DATE'] <= CALIB_DATE[1])]
    return obs, rates, comp


def _try(label, fn):
    try:
        fn()
        print(f"    ✓ {label}")
    except Exception:
        print(f"    ✗ {label} failed:\n{traceback.format_exc()}")
    finally:
        plt.close('all')


def make_outputs(results):
    names = list(results.keys())
    colors = {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in names}
    res = {SCENARIO_LABELS[n]: aggregate_runs(results[n]['grouped']) for n in names}
    seek = {SCENARIO_LABELS[n]: aggregate_runs(results[n]['seekers']) for n in names}
    stock = {SCENARIO_LABELS[n]: results[n]['ue_stock'] for n in names}
    obs, rates, comp = _observed_inputs()
    fd = _out(FIG_DIR) + os.sep
    print(f"  Writing outputs for {len(names)} scenario(s) to {fd}")

    # Fit summary with run-to-run spread (RMSE per run vs observed, then mean and sd across runs)
    def _rmse_per_run(g, window_end=None):
        m = g[['DATE', 'UER', 'VACRATE', 'LTUER']].merge(obs[['DATE', 'UER', 'VACRATE', 'LTUER']],
                                                          on='DATE', suffixes=('', '_obs'))
        assert len(m) > 0.95 * len(g), "simulated and observed dates do not line up"
        if window_end is not None:
            m = m[m['DATE'] <= window_end]
        return {k: np.sqrt(np.nanmean((m[k] - m[k + '_obs']) ** 2)) for k in ['UER', 'VACRATE', 'LTUER']}

    def _wage_summary(wruns):
        """Hire-weighted means over all recorded months, per run, then averaged across runs.
        NaN for caches made before the wage-outcome record existed."""
        if not wruns:
            return {k: np.nan for k in WAGE_SUMMARY_COLS}
        out = {}
        for col, key in WAGE_SUMMARY_COLS.items():
            w = 'EE Hires' if col.startswith('EE') else 'UE Hires (Excl. Entrants)'
            out[key] = np.mean([np.nansum(r[col] * r[w]) / r[w].sum() for r in wruns])
        return out

    rows = []
    for n in names:
        runs = results[n]['grouped']
        r_in = pd.DataFrame([_rmse_per_run(g, CALIB_END) for g in runs]).add_suffix('_rmse_in')
        r_all = pd.DataFrame([_rmse_per_run(g) for g in runs]).add_suffix('_rmse_all')
        abd = results[n]['apps_by_duration']
        rows.append({'scenario': n, 'n_runs': len(runs),
                     **{c: r_in[c].mean() for c in r_in}, **{c + '_sd': r_in[c].std() for c in r_in},
                     **{c: r_all[c].mean() for c in r_all},
                     'mean_UER': np.mean([g['UER'].mean() for g in runs]),
                     'mean_apps_per_u': abd['Applications Sent'].sum() / abd['Unemployed Seekers'].sum(),
                     **_wage_summary(results[n].get('wage_outcomes')),
                     'opt_search_params': json.dumps(SCENARIOS_RESOLVED[n].get('opt_search_params', {}))})
    summary = pd.DataFrame(rows).set_index('scenario')
    summary.to_csv(_out(OUT_DIR, "fit_summary.csv"))
    print(summary.drop(columns='opt_search_params').round(4).to_string())

    # A1-A8 (existing plot_funs figures)
    _try("A1 UER and vacancy rate", lambda: plot_uer_vac(res, obs, calib_date=CALIB_V_LINE, sep=False,
                                                         save=True, path=fd, plot_colors=colors))
    _try("A2 LTUER", lambda: plot_ltuer(res, obs, sep=False, save=True, path=fd, colors=colors,
                                        calib_date=CALIB_V_LINE))
    _try("A3 Beveridge curve", lambda: plot_bev_curve_color(res, obs, sep=False, smooth=3, save=True,
                                                            path=fd, colors=colors))
    _try("A4 Transition rates", lambda: plot_trans_rates(res, observation=rates, save=True, path=fd,
                                                         colors=colors, calib_v_line=CALIB_V_LINE))
    _try("A5 Seeker composition", lambda: plot_seeker_comp_line(res, comp, save=True, path=fd, colors=colors,
                                                                calib_v_line=CALIB_V_LINE))
    _try("A5 Applications and composition", lambda: plot_applications_and_composition(
        seek, res, comp, save=True, path=fd, colors=colors, calib_v_line=CALIB_V_LINE))
    _try("A6 Market tightness", lambda: plot_market_tightness(res, tightness, save=True, path=fd, colors=colors,
                                                              adjusted=False, calib_v_line=CALIB_V_LINE))
    _try("A6 Market tightness (adjusted)", lambda: plot_market_tightness(
        res, tightness, save=True, path=fd, colors=colors, adjusted=True, calib_v_line=CALIB_V_LINE))
    _try("A7 Current vs target demand", lambda: plot_cd_vs_td(res, save=True, path=fd, colors=colors,
                                                              calib_v_line=CALIB_V_LINE))
    _try("A8 Gender pay gap", lambda: plot_gender_pay_gap_ts(res, save=True, path=fd, colors=colors))

    # B1 unemployment-duration distribution vs CPS (no dropbox_path: nothing leaves FIG_DIR)
    survey = pd.read_csv(os.path.join(PROJECT_ROOT, "data/ltuer_cps_data_new.csv"))
    _try("B1 Duration Wasserstein ranking", lambda: plot_duration_wasserstein_rank_heatmap(
        ue_stock_dfs=stock, survey_df=survey, calib_date=CALIB_DATE, delay=DELAY, colors=colors,
        save=True, path=fd))
    _try("B1 Duration Wasserstein over time", lambda: plot_duration_wasserstein_over_time(
        ue_stock_dfs=stock, survey_df=survey, calib_date=CALIB_DATE, delay=DELAY, colors=colors,
        save=True, path=fd, calib_v_line=CALIB_V_LINE))
    monthly_path = os.path.join(PROJECT_ROOT, "data/ltuer_cps_data_monthly.csv")
    if os.path.exists(monthly_path):
        survey_m = pd.read_csv(monthly_path)
        _try("B1 Duration Wasserstein ranking (monthly)", lambda: plot_duration_wasserstein_rank_heatmap_monthly(
            ue_stock_dfs=stock, survey_df=survey_m, calib_date=CALIB_DATE, delay=DELAY, colors=colors,
            save=True, path=fd))
        _try("B1 Duration Wasserstein over time (monthly)", lambda: plot_duration_wasserstein_over_time_monthly(
            ue_stock_dfs=stock, survey_df=survey_m, calib_date=CALIB_DATE, delay=DELAY, colors=colors,
            save=True, path=fd, calib_v_line=CALIB_V_LINE))

    # B3 applications by unemployment duration vs CPS schedule (untargeted validation)
    def _b3():
        max_dur = 36
        cps = pd.Series({d: applications_sent(d, duration_to_prob_dict, expectation=True)
                         for d in range(1, max_dur + 1)})
        fig, (ax, ax2) = plt.subplots(2, 1, figsize=(TEXTWIDTH, ROW_HEIGHT * 2.2), sharex=True)
        rows_b3 = []
        top = []   # (scenario, mean, half) for the applications-only version
        for n in names:
            abd = results[n]['apps_by_duration']
            abd = abd[(abd['Duration'] >= 1) & (abd['Duration'] <= max_dur)]

            def _ratio(col):
                per = abd.assign(r=abd[col] / abd['Unemployed Seekers']).pivot_table(
                    index='Duration', columns='sim_id', values='r')
                return per.mean(axis=1), 1.96 * per.std(axis=1) / np.sqrt(per.shape[1])
            mean, half = _ratio('Applications Sent')
            ax.plot(mean.index, mean.values, color=SCENARIO_COLORS[n])
            ax.fill_between(mean.index, mean - half, mean + half, color=SCENARIO_COLORS[n], alpha=0.2, lw=0)
            top.append((n, mean, half))
            row = pd.DataFrame({'scenario': n, 'Duration': mean.index, 'mean_apps': mean.values,
                                'ci_half_width': half.values})
            if 'Zero-Application Seekers' in abd:      # caches from before the diagnostic lack it
                z, _ = _ratio('Zero-Application Seekers')
                na, _ = _ratio('No-Acceptable-Vacancy Seekers')
                acc, _ = _ratio('Acceptable Vacancies')
                ax2.plot(z.index, z.values, color=SCENARIO_COLORS[n])
                ax2.plot(na.index, na.values, color=SCENARIO_COLORS[n], linestyle=':')
                row['share_zero_apps'] = z.values
                row['share_no_acceptable'] = na.values
                row['mean_acceptable_vacancies'] = acc.values
            rows_b3.append(row)
        ax.plot(cps.index, cps.values, color='black', linestyle='--')
        ax.set_ylabel("Applications per Seeker")
        ax.set_title("Applications by Unemployment Duration: Model vs CPS", fontweight='bold')
        ax2.set_ylabel("Share of Seekers")
        ax2.set_xlabel("Months Unemployed")
        ax2.set_title("Seekers Sending No Applications (Solid) and Finding No Acceptable Vacancy (Dotted)",
                      fontweight='bold', fontsize=9)
        plt.tight_layout()
        add_shared_legend(fig, colors, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='CPS Schedule')])
        save_plot_standard(fig, _out(FIG_DIR, "applications_by_duration_vs_cps.png"),
                           aspect_ratio=ROW_HEIGHT * 2.2 / TEXTWIDTH)
        pd.concat(rows_b3).to_csv(_out(OUT_DIR, "applications_by_duration.csv"), index=False)
        # Applications-only version (top panel alone)
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, ROW_HEIGHT * 1.2))
        for n, mean, half in top:
            ax.plot(mean.index, mean.values, color=SCENARIO_COLORS[n])
            ax.fill_between(mean.index, mean - half, mean + half, color=SCENARIO_COLORS[n], alpha=0.2, lw=0)
        ax.plot(cps.index, cps.values, color='black', linestyle='--')
        ax.set_ylabel("Applications per Seeker")
        ax.set_xlabel("Months Unemployed")
        ax.set_title("Applications by Unemployment Duration: Model vs CPS", fontweight='bold')
        plt.tight_layout()
        add_shared_legend(fig, colors, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='CPS Schedule')])
        save_plot_standard(fig, _out(FIG_DIR, "applications_by_duration_vs_cps_apps_only.png"),
                           aspect_ratio=ROW_HEIGHT * 1.2 / TEXTWIDTH)
    _try("B3 Applications by duration", _b3)

    # B4 perceived 3-month job finding vs Mueller, Spinnewijn & Topa (2021) Figure 3 (untargeted; optimizing
    # rules only). Per run: mean perceived monthly failure by duration F_tau, P3_tau = 1 - F_tau F_tau+1 F_tau+2
    # (from duration means, so an approximation to following each seeker), averaged within MST's duration bins
    # with their weights over months of unemployment.
    def _b4():
        mst_dir = os.path.join(PROJECT_ROOT, "../data/behav_params/Mueller_Replication/")
        targets = pd.read_csv(mst_dir + "mueller_fig3_targets.csv")
        weights = pd.read_csv(mst_dir + "mueller_fig3_duration_weights.csv")
        opt = [n for n in names if 'Perceived Monthly Failure' in results[n]['apps_by_duration']
               and results[n]['apps_by_duration']['Perceived Monthly Failure'].notna().any()]
        if not opt:
            return
        x = np.arange(1, len(targets) + 1)
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, ROW_HEIGHT))
        ax.errorbar(x, targets['pjob_find'], yerr=1.96 * targets['se_pjob_find'], color='black', marker='x',
                    capsize=3, linewidth=1)
        ax.plot(x, targets['rjob_find'], color='grey', marker='x', linestyle='--', linewidth=1)
        rows_b4 = []
        for n in opt:
            abd = results[n]['apps_by_duration']
            F = (abd.assign(f=abd['Perceived Monthly Failure'] / abd['Unemployed Seekers'])
                 .pivot_table(index='Duration', columns='sim_id', values='f'))
            F = F.reindex(range(1, int(weights['tau'].max()) + 3))
            P3 = 1 - F * F.shift(-1) * F.shift(-2)
            bins = np.array([[np.nansum(g['share'].values * P3.loc[g['tau'].values, sim].values)
                              for _, g in weights.groupby('udur_bin')] for sim in P3.columns])
            mean, half = bins.mean(axis=0), 1.96 * bins.std(axis=0) / np.sqrt(bins.shape[0])
            ax.errorbar(x, mean, yerr=half, color=SCENARIO_COLORS[n], marker='s', markersize=3, capsize=2,
                        linewidth=1)
            rows_b4.append(pd.DataFrame({'scenario': n, 'udur_bin': x, 'perceived_p3': mean, 'ci_half_width': half,
                                         'mst_elicited': targets['pjob_find'], 'mst_realized': targets['rjob_find']}))
        ax.set_xticks(x, ["0-3", "4-6", "7-12", "13+"])
        ax.set_xlabel("Months Unemployed")
        ax.set_ylabel("3-Month Job Finding")
        ax.set_title("Perceived 3-Month Job Finding: Model vs MST (2021)", fontweight='bold')
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in opt}, ncol=1, extra_handles=[
            Line2D([0], [0], color='black', marker='x', label='MST Elicited'),
            Line2D([0], [0], color='grey', marker='x', linestyle='--', label='MST Realized')])
        save_plot_standard(fig, _out(FIG_DIR, "perceived_job_finding_vs_mst.png"), aspect_ratio=ROW_HEIGHT / TEXTWIDTH)
        pd.concat(rows_b4).to_csv(_out(OUT_DIR, "perceived_job_finding_vs_mst.csv"), index=False)
    _try("B4 Perceived job finding vs MST", _b4)

    # Overview: UER, vacancy rate, applications per seeker on a common date axis
    def _overview():
        fig, axes = plt.subplots(3, 1, figsize=(TEXTWIDTH, ROW_HEIGHT * 3), sharex=True)
        for lbl, df in res.items():
            axes[0].plot(df['DATE'], df['UER'], color=colors[lbl])
            axes[1].plot(df['DATE'], df['VACRATE'], color=colors[lbl])
            sd = seek[lbl]
            axes[2].plot(sd['DATE'], sd['Application Effort (U)'], color=colors[lbl])
        axes[0].plot(obs['DATE'], obs['UER'], color='black', linestyle=':')
        axes[1].plot(obs['DATE'], obs['VACRATE'], color='black', linestyle=':')
        for ax, t, y in zip(axes, ["Unemployment Rate", "Vacancy Rate", "Applications per Unemployed Seeker"],
                            ["UER", "Vacancy Rate", "Applications"]):
            ax.set_title(t, fontweight='bold')
            ax.set_ylabel(y)
        plt.tight_layout()
        add_shared_legend(fig, colors, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle=':', label='Observed')])
        save_plot_standard(fig, _out(FIG_DIR, "opt_search_benchmark_fit.png"),
                           aspect_ratio=ROW_HEIGHT * 3 / TEXTWIDTH)
    _try("Overview figure", _overview)

    # B5 wage outcomes of hires: annual hire-weighted means, mean and 95% CI across runs
    # (scenarios cached before the wage-outcome record existed are left out)
    def _b5():
        have = [n for n in names if results[n].get('wage_outcomes')]
        if not have:
            return
        panels = [('UE Wage Ratio', 'UE Hires (Excl. Entrants)', "UE: Accepted / Previous Wage", "Ratio", 1.0),
                  ('UE Share At Or Below Previous Wage', 'UE Hires (Excl. Entrants)',
                   "UE: Share Hired At or Below Previous Wage", "Share", None),
                  ('EE Wage Ratio', 'EE Hires', "EE: Accepted / Previous Wage", "Ratio", 1.0)]
        # 'UE Share Below Reservation Wage' is still computed (fit_summary) but not plotted: the planner
        # scenarios have no reservation wage, so the panel only applied an outside yardstick to them
        fig, axes = plt.subplots(3, 1, figsize=(TEXTWIDTH, ROW_HEIGHT * 3), sharex=True)
        rows_b5 = []
        for n in have:
            for ax, (col, w, title, ylab, ref) in zip(axes.flat, panels):
                per = pd.DataFrame({
                    i: (r.assign(y=r['DATE'].dt.year, num=r[col].fillna(0) * r[w])
                        .groupby('y')[['num', w]].sum().pipe(lambda d: d['num'] / d[w].replace(0, np.nan)))
                    for i, r in enumerate(results[n]['wage_outcomes'])})
                mean = per.mean(axis=1)
                half = 1.96 * per.std(axis=1) / np.sqrt(per.shape[1]) if per.shape[1] > 1 else 0 * mean
                ax.plot(mean.index, mean.values, color=SCENARIO_COLORS[n])
                ax.fill_between(mean.index, mean - half, mean + half, color=SCENARIO_COLORS[n], alpha=0.2, lw=0)
                ax.set_title(title, fontweight='bold', fontsize=9)
                ax.set_ylabel(ylab)
                if ref is not None:
                    ax.axhline(ref, color='black', linestyle=':', linewidth=0.8)
                rows_b5.append(pd.DataFrame({'scenario': n, 'measure': col, 'year': mean.index,
                                             'mean': mean.values, 'ci_half_width': np.asarray(half)}))
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in have}, ncol=2)
        save_plot_standard(fig, _out(FIG_DIR, "hire_wage_outcomes.png"), aspect_ratio=ROW_HEIGHT * 3 / TEXTWIDTH)
        pd.concat(rows_b5).to_csv(_out(OUT_DIR, "hire_wage_outcomes.csv"), index=False)
    _try("B5 Wage outcomes of hires", _b5)

    # B6 wage scarring by unemployment duration: UE hires (excl. entrants' first jobs) after the burn-in,
    # accepted / previous wage by completed spell length; mean across runs of per-run bin means, 95% CI
    # (scenarios cached before the per-hire record existed are left out)
    def _b6():
        have = [n for n in names if 'ue_hires' in results[n]]
        if not have:
            return
        bins, labels = [1, 3, 6, 12, 24, np.inf], ['1-2', '3-5', '6-11', '12-23', '24+']
        fig, axes = plt.subplots(2, 1, figsize=(TEXTWIDTH, ROW_HEIGHT * 2), sharex=True)
        x = np.arange(len(labels))
        rows_b6 = []
        for n in have:
            h = results[n]['ue_hires']
            h = h[h['Time Step'] >= DELAY].assign(
                bin=lambda d: pd.cut(d['UEDuration'], bins=bins, labels=labels, right=False),
                below=lambda d: d['ratio'] <= 1.0)
            per = h.groupby(['sim_id', 'bin'], observed=False).agg(
                ratio=('ratio', 'mean'), below=('below', 'mean'), n=('ratio', 'size')).reset_index()
            per['share'] = per['n'] / per.groupby('sim_id')['n'].transform('sum')
            for ax, col in zip(axes, ['ratio', 'below']):
                piv = per.pivot(index='bin', columns='sim_id', values=col).reindex(labels)
                mean = piv.mean(axis=1)
                half = 1.96 * piv.std(axis=1) / np.sqrt(piv.shape[1]) if piv.shape[1] > 1 else 0 * mean
                ax.errorbar(x, mean.values, yerr=np.asarray(half), color=SCENARIO_COLORS[n], marker='o',
                            markersize=3, capsize=2, linewidth=1.2)
                rows_b6.append(pd.DataFrame({'scenario': n, 'measure': col, 'duration_bin': labels,
                                             'mean': mean.values, 'ci_half_width': np.asarray(half)}))
        for ax, t, yl in zip(axes, ["UE: Accepted / Previous Wage by Months Unemployed",
                                    "UE: Share Hired At or Below Previous Wage"], ["Ratio", "Share"]):
            ax.set_title(t, fontweight='bold', fontsize=9)
            ax.set_ylabel(yl)
        axes[0].axhline(1.0, color='black', linestyle=':', linewidth=0.8)
        axes[-1].set_xticks(x, labels)
        axes[-1].set_xlabel("Months Unemployed at Hire")
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in have}, ncol=2)
        save_plot_standard(fig, _out(FIG_DIR, "wage_scarring_by_duration.png"),
                           aspect_ratio=ROW_HEIGHT * 2 / TEXTWIDTH)
        pd.concat(rows_b6).to_csv(_out(OUT_DIR, "wage_scarring_by_duration.csv"), index=False)
    _try("B6 Wage scarring by duration", _b6)

    # B7 reservation wage / previous wage by unemployment duration (runs made after the record was added,
    # 2026-11-09): data-driven draw (DWS) for the CPS-schedule and behavioural rules, McCall R for "mccall";
    # the planners have none
    def _b7():
        # rules without a reservation wage are left out (runs before 2026-11-10 recorded the unused DWS draw)
        have = [n for n in names if 'Reservation Wage Count' in results[n]['apps_by_duration']
                and results[n]['apps_by_duration']['Reservation Wage Count'].sum() > 0
                and SCENARIOS_RESOLVED[n].get('opt_search_params', {}).get('use_res_wage', True)]
        if not have:
            return
        max_dur = 24
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, ROW_HEIGHT))
        rows_b7 = []
        for n in have:
            abd = results[n]['apps_by_duration']
            abd = abd[(abd['Duration'] >= 1) & (abd['Duration'] <= max_dur)]
            per = abd.assign(r=abd['Reservation Wage Ratio'] / abd['Reservation Wage Count'].replace(0, np.nan)).pivot_table(
                index='Duration', columns='sim_id', values='r')
            mean, half = per.mean(axis=1), 1.96 * per.std(axis=1) / np.sqrt(per.shape[1])
            ax.plot(mean.index, mean.values, color=SCENARIO_COLORS[n])
            ax.fill_between(mean.index, mean - half, mean + half, color=SCENARIO_COLORS[n], alpha=0.2, lw=0)
            rows_b7.append(pd.DataFrame({'scenario': n, 'Duration': mean.index, 'mean_res_ratio': mean.values,
                                         'ci_half_width': half.values}))
        d = np.arange(1, max_dur + 1)
        ax.plot(d, [reservation_wage(x, res_wage_dat, expectation=True) for x in d], color='black', linestyle='--')
        ax.set_xlabel("Months Unemployed")
        ax.set_ylabel("Reservation / Previous Wage")
        ax.set_title("Reservation Wage by Unemployment Duration", fontweight='bold')
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in have}, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='DWS Schedule')])
        save_plot_standard(fig, _out(FIG_DIR, "reservation_wage_by_duration.png"), aspect_ratio=ROW_HEIGHT / TEXTWIDTH)
        pd.concat(rows_b7).to_csv(_out(OUT_DIR, "reservation_wage_by_duration.csv"), index=False)
    _try("B7 Reservation wage by duration", _b7)

    # B8 job-finding rate of the unemployed over time: UE hires in month t / unemployed at the end of month t-1
    # (all unemployed, entrants included, as in the CPS flow rate 'ue' = UE flows / unemployed), mean across runs
    # with 95% CI, 3-month centred moving average for model and CPS alike
    def _b8():
        jfr = {}
        for n in names:
            runs = []
            for g in results[n]['grouped']:
                g = g[['DATE', 'Time Step', 'UE_Transitions', 'Unemployment']].copy()
                g['JFR'] = g['UE_Transitions'] / g['Unemployment'].shift(1)
                runs.append(g[['DATE', 'Time Step', 'JFR']])
            jfr[n] = aggregate_runs(runs)
        cps = rates[['DATE', 'ue']].rename(columns={'ue': 'JFR'}).sort_values('DATE')
        fig, ax = plt.subplots(figsize=(TEXTWIDTH, ROW_HEIGHT))
        sm = lambda s: s.rolling(3, center=True, min_periods=1).mean()
        rows_b8 = []
        for n in names:
            a = jfr[n]
            ax.plot(a['DATE'], sm(a['JFR']), color=SCENARIO_COLORS[n], linewidth=1.1)
            ax.fill_between(a['DATE'], sm(a['JFR_ci_lower']), sm(a['JFR_ci_upper']),
                            color=SCENARIO_COLORS[n], alpha=0.15, linewidth=0)
            m = a[['DATE', 'JFR']].merge(cps, on='DATE', suffixes=('', '_cps'))
            for win, mm in [('in_sample', m[m['DATE'] <= CALIB_END]), ('all', m)]:
                rows_b8.append({'scenario': n, 'window': win, 'mean_model': mm['JFR'].mean(),
                                'mean_cps': mm['JFR_cps'].mean(),
                                'rmse': np.sqrt(np.nanmean((mm['JFR'] - mm['JFR_cps']) ** 2))})
        ax.plot(cps['DATE'], sm(cps['JFR']), color='black', linewidth=1.2, linestyle='--')
        shade_out_of_sample(ax, CALIB_V_LINE[1])
        ax.set_ylabel("UE Hires / Unemployed")
        ax.set_title("Monthly Job-Finding Rate of the Unemployed", fontweight='bold')
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in names}, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='CPS (Observed)')])
        save_plot_standard(fig, _out(FIG_DIR, "job_finding_rate_over_time.png"), aspect_ratio=ROW_HEIGHT / TEXTWIDTH)
        pd.DataFrame(rows_b8).to_csv(_out(OUT_DIR, "job_finding_rate_over_time.csv"), index=False)
    _try("B8 Job-finding rate over time", _b8)

    # B9 job-finding hazard and survival by unemployment duration, by business-cycle phase, against the CPS
    # survival curves. Model hazard at duration d = (unemployed at duration d at the end of month t that are no
    # longer unemployed at d+1 at the end of t+1) / (unemployed at d at the end of t), pooled over the phase's
    # months; survival = cumulative product of (1 - hazard). Exits include the few retirements of the unemployed.
    # CPS hazard = 1 - S(m)/S(m-1), S(0) = 1.
    def _b9():
        phases = {'Pre-GFC (2001-2007)': (25, 108), 'GFC recession (2008-09)': (109, 132),
                  'Post-GFC (2010-2019)': (133, 244)}
        max_d, max_h = 24, 12
        emp = pd.read_csv(os.path.join(PROJECT_ROOT, 'data/survival_curves_by_phase_economy_wide.csv'))
        fig, axes = plt.subplots(2, 3, figsize=(TEXTWIDTH, ROW_HEIGHT * 2), sharey='row', sharex='row')
        rows_b9 = []
        for n in names:
            st = results[n]['ue_stock']
            S = st.groupby(['sim_id', 'Time Step', 'UEDuration']).size()
            nxt = S.copy()
            nxt.index = pd.MultiIndex.from_arrays([nxt.index.get_level_values(0),
                                                   nxt.index.get_level_values(1) - 1,
                                                   nxt.index.get_level_values(2) - 1])
            df = pd.DataFrame({'S': S, 'S_next': nxt.reindex(S.index).fillna(0)}).reset_index()
            df = df[(df['UEDuration'] >= 1) & (df['UEDuration'] <= max_d)]
            df['exit'] = df['S'] - df['S_next']
            for j, (ph, (t0, t1)) in enumerate(phases.items()):
                sub = df[(df['Time Step'] >= t0) & (df['Time Step'] <= t1)]
                agg = sub.groupby(['sim_id', 'UEDuration'])[['exit', 'S']].sum()
                h = (agg['exit'] / agg['S']).unstack('sim_id').reindex(range(1, max_d + 1))
                surv = (1 - h).cumprod()
                for k, (ax, mat, dmax) in enumerate([(axes[0, j], h, max_h), (axes[1, j], surv, max_d)]):
                    mat = mat.loc[:dmax]
                    mean = mat.mean(axis=1)
                    half = 1.96 * mat.std(axis=1) / np.sqrt(mat.shape[1]) if mat.shape[1] > 1 else 0 * mean
                    ax.plot(mean.index, mean.values, color=SCENARIO_COLORS[n], linewidth=1.1)
                    ax.fill_between(mean.index, mean - half, mean + half, color=SCENARIO_COLORS[n],
                                    alpha=0.15, linewidth=0)
                    rows_b9.append(pd.DataFrame({'scenario': n, 'phase': ph,
                                                 'measure': ['hazard', 'survival'][k], 'months': mean.index,
                                                 'mean': mean.values, 'ci_half_width': np.asarray(half)}))
        for j, ph in enumerate(phases):
            e = emp[emp['PHASE'].str.replace('–', '-') == ph].sort_values('months')
            e = e[e['months'] <= max_d]
            s_prev = np.concatenate([[1.0], e['survival'].values[:-1]])
            e_h = 1 - e['survival'].values / s_prev
            mh = e['months'] <= max_h
            axes[0, j].plot(e['months'][mh], e_h[mh], color='black', linewidth=1.2, linestyle='--')
            axes[1, j].plot(e['months'], e['survival'], color='black', linewidth=1.2, linestyle='--')
            rows_b9.append(pd.DataFrame({'scenario': 'CPS', 'phase': ph, 'measure': 'hazard',
                                         'months': e['months'], 'mean': e_h, 'ci_half_width': np.nan}))
            rows_b9.append(pd.DataFrame({'scenario': 'CPS', 'phase': ph, 'measure': 'survival',
                                         'months': e['months'], 'mean': e['survival'], 'ci_half_width': np.nan}))
            axes[0, j].set_title(ph, fontweight='bold', fontsize=9)
            axes[1, j].set_xlabel("Months Unemployed")
        axes[0, 0].set_ylabel("Job-Finding Hazard")
        axes[1, 0].set_ylabel("Share Still Unemployed")
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in names}, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='CPS (Observed)')])
        save_plot_standard(fig, _out(FIG_DIR, "job_finding_by_duration.png"), aspect_ratio=ROW_HEIGHT * 2 / TEXTWIDTH)
        pd.concat(rows_b9).to_csv(_out(OUT_DIR, "job_finding_by_duration.csv"), index=False)
        # Hazard only (top row of the figure above), one panel per phase
        hz = pd.concat(rows_b9)
        hz = hz[(hz['measure'] == 'hazard') & (hz['months'] <= max_h)]
        fig, axes = plt.subplots(1, 3, figsize=(TEXTWIDTH, ROW_HEIGHT * 1.2), sharey=True)
        for j, ph in enumerate(phases):
            ax = axes[j]
            for n in names:
                d = hz[(hz['scenario'] == n) & (hz['phase'] == ph)]
                ax.plot(d['months'], d['mean'], color=SCENARIO_COLORS[n], linewidth=1.1)
                ax.fill_between(d['months'], d['mean'] - d['ci_half_width'], d['mean'] + d['ci_half_width'],
                                color=SCENARIO_COLORS[n], alpha=0.15, linewidth=0)
            d = hz[(hz['scenario'] == 'CPS') & (hz['phase'] == ph)]
            ax.plot(d['months'], d['mean'], color='black', linewidth=1.2, linestyle='--')
            ax.set_title(ph, fontweight='bold', fontsize=9)
            ax.set_xlabel("Months Unemployed")
        axes[0].set_ylabel("Job-Finding Hazard")
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in names}, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='CPS (Observed)')])
        save_plot_standard(fig, _out(FIG_DIR, "job_finding_hazard_by_duration.png"),
                           aspect_ratio=ROW_HEIGHT * 1.2 / TEXTWIDTH)

        # Pooled over 2001-2019 (all three phases): model = exits / stock summed over every month; CPS = the phase
        # curves pooled the same way, each phase weighted by its months x survivors at d-1 (steady inflow within a
        # phase), i.e. h(d) = sum_p m_p (S_p(d-1) - S_p(d)) / sum_p m_p S_p(d-1)
        t_lo, t_hi = min(v[0] for v in phases.values()), max(v[1] for v in phases.values())
        fig, ax = plt.subplots(figsize=(TEXTWIDTH * 0.75, ROW_HEIGHT * 1.3))
        rows_pool = []
        for n in names:
            st = results[n]['ue_stock']
            S = st.groupby(['sim_id', 'Time Step', 'UEDuration']).size()
            nxt = S.copy()
            nxt.index = pd.MultiIndex.from_arrays([nxt.index.get_level_values(0),
                                                   nxt.index.get_level_values(1) - 1,
                                                   nxt.index.get_level_values(2) - 1])
            df = pd.DataFrame({'S': S, 'S_next': nxt.reindex(S.index).fillna(0)}).reset_index()
            df = df[(df['UEDuration'] >= 1) & (df['UEDuration'] <= max_d)
                    & (df['Time Step'] >= t_lo) & (df['Time Step'] <= t_hi)]
            df['exit'] = df['S'] - df['S_next']
            agg = df.groupby(['sim_id', 'UEDuration'])[['exit', 'S']].sum()
            h = (agg['exit'] / agg['S']).unstack('sim_id').reindex(range(1, max_d + 1))
            mean = h.mean(axis=1)
            half = 1.96 * h.std(axis=1) / np.sqrt(h.shape[1]) if h.shape[1] > 1 else 0 * mean
            ax.plot(mean.index, mean.values, color=SCENARIO_COLORS[n], linewidth=1.1)
            ax.fill_between(mean.index, mean - half, mean + half, color=SCENARIO_COLORS[n], alpha=0.15, linewidth=0)
            rows_pool.append(pd.DataFrame({'scenario': n, 'months': mean.index, 'mean': mean.values,
                                           'ci_half_width': np.asarray(half)}))
        num, den = np.zeros(max_d), np.zeros(max_d)
        for ph, (t0, t1) in phases.items():
            e = emp[emp['PHASE'].str.replace('–', '-') == ph].sort_values('months')
            sv = e.set_index('months')['survival'].reindex(range(1, max_d + 1)).to_numpy()
            s_prev = np.concatenate([[1.0], sv[:-1]])
            m_p = t1 - t0 + 1
            num += m_p * (s_prev - sv)
            den += m_p * s_prev
        cps_h = num / den
        ax.plot(range(1, max_d + 1), cps_h, color='black', linewidth=1.2, linestyle='--')
        rows_pool.append(pd.DataFrame({'scenario': 'CPS', 'months': range(1, max_d + 1), 'mean': cps_h,
                                       'ci_half_width': np.nan}))
        ax.set_xlabel("Months Unemployed")
        ax.set_ylabel("Job-Finding Hazard")
        ax.set_title("Job-Finding Hazard by Duration, 2001-2019", fontweight='bold', fontsize=9)
        plt.tight_layout()
        add_shared_legend(fig, {SCENARIO_LABELS[n]: SCENARIO_COLORS[n] for n in names}, ncol=2,
                          extra_handles=[Line2D([0], [0], color='black', linestyle='--', label='CPS (Observed, Phases Pooled)')])
        save_plot_standard(fig, _out(FIG_DIR, "job_finding_hazard_pooled.png"),
                           aspect_ratio=ROW_HEIGHT * 1.3 / (TEXTWIDTH * 0.75))
        pd.concat(rows_pool).to_csv(_out(OUT_DIR, "job_finding_hazard_pooled.csv"), index=False)
    _try("B9 Job-finding by duration", _b9)


# ── Main loop ─────────────────────────────────────────────────────────────────
results = {}
SCENARIOS_RESOLVED = {}
for name, overrides in SCENARIOS.items():
    if (_only and name not in _only) or (not _only and name in OPT_IN_SCENARIOS):
        continue
    overrides = deepcopy(overrides)
    prm = overrides.get('opt_search_params', {})
    if name in _ov.VARIANTS and prm.get('kappa') is None:
        print(f"Skipping '{name}': no data-month kappa yet (run opt_search_kappa_data.py)")
        continue
    if prm.get('kappa') == 'level_match':
        emp_res = results.get('empirical')
        if emp_res is None and CACHE_TAG:
            # tagged run: take the target from the untagged empirical cache (same settings) instead of rerunning it
            _p = _cache_path('empirical', SCENARIOS['empirical']).replace(f"_{CACHE_TAG}.pkl", ".pkl")
            if os.path.exists(_p):
                with open(_p, 'rb') as f:
                    emp_res = pickle.load(f)
        if emp_res is None:
            print(f"Skipping '{name}': level matching needs the empirical scenario first")
            continue
        try:
            target, p_typ = _empirical_targets(emp_res)
            lm_json = _out(RUN_DIR, f"level_match_{name}.json")
            if os.path.exists(lm_json) and not FORCE_RERUN:
                with open(lm_json) as f:
                    prm['kappa'] = json.load(f)['kappa']
                print(f"  using cached level-matched kappa for '{name}': {prm['kappa']}")
            else:
                if prm.get('kappa0') is not None:
                    kappa0 = prm['kappa0']   # starting point given in the scenario (from diagnostic runs)
                elif overrides['u_search_rule'] == 'mccall' or prm.get('full_offer_set'):
                    # no offline guess (the McCall reservation wage needs the running model, and the offline
                    # searchers use the 30-draw sample): start from the full-information rule's level-matched
                    # kappa, halved for McCall since surplus over R is smaller
                    with open(_out(RUN_DIR, "level_match_nb_rational_lm.json")) as f:
                        kappa0 = json.load(f)['kappa'] / (2 if overrides['u_search_rule'] == 'mccall' else 1)
                else:
                    kappa0 = level_match_kappa(overrides['u_search_rule'], prm, target, p_typ)   # offline guess
                prm['kappa'] = abm_level_match_kappa(name, overrides, kappa0, target)
        except Exception:
            print(f"✗ Level matching for '{name}' failed:\n{traceback.format_exc()}")
            continue
    SCENARIOS_RESOLVED[name] = overrides
    pkl = _cache_path(name, overrides)
    try:
        if os.path.exists(pkl) and not FORCE_RERUN:
            print(f"Loading '{name}' from {pkl}")
            with open(pkl, 'rb') as f:
                results[name] = pickle.load(f)
        else:
            print(f"Running '{name}': {overrides}", flush=True)
            results[name] = run_scenario(name, overrides)
            with open(pkl, 'wb') as f:
                pickle.dump(results[name], f)
    except Exception:
        print(f"✗ Scenario '{name}' failed:\n{traceback.format_exc()}")
        continue
    make_outputs(results)

print(f"\nDone. Outputs in {RUN_DIR}")
