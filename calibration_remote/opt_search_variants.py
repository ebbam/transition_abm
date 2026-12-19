"""
opt_search_variants.py

The search-rule variants kept for the paper (supervisor meeting, 2026-12-04), defined once and imported by
opt_search_benchmark.py (SCENARIOS), opt_search_recalibrate.py (RULES) and opt_search_kappa_data.py, so the
three stay in sync.

  mccall30     McCall with the 30-vacancy sample (Stefi's set-up)
  mccall_all   McCall seeing every reachable vacancy
  planner_fwd  forward-looking limited planner (unemployed only; McCall's values, applications directed centrally)

Both McCall variants: R in pounds for each occupation of origin, from the wage distribution vacancies are drawn
from (OEWS lognormals of the reachable occupations, weighted by network weight x open vacancies) and the job-finding
rate out of unemployment by occupation of origin (3 months pooled, shrunk to the economy's with 5 pseudo-
observations), b = 0 (mccall_offer_R). Applications are ranked by chance of being picked x (wage - R) x raw
network weight. No applications below R (2026-12-04): R is a floor for a McCall searcher, so the paper model's
15% below-R applications (which there spread accepted wages around the DWS schedule, an average accepted ratio)
would contradict the rule; the planner has the same values and none either. (mccall_soft / planner_below_prob
switch them back on: 15% for each below-R vacancy in a random 30-draw sample.) Their cost is in pounds (cost_unit 'pounds'): their gains are in pounds and do not
depend on the previous wage.

kappa (cost per application, as a share of the previous wage) is set for each variant by the same method, in a
data month before any ABM run (opt_search_kappa_data.py), and held fixed afterwards; it is read from
KAPPA_JSON. d_u / gamma_u are then calibrated by ABC (opt_search_recalibrate.py) and, once estimated, added to
CALIBRATED below.
"""
import os
import json
from copy import deepcopy

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
BENCH_DIR = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/")
KAPPA_DIR = os.path.join(BENCH_DIR, "kappa_data_month/")
KAPPA_JSON = os.path.join(KAPPA_DIR, "kappa_data_month.json")
KAPPA_JSON_STOCK = os.path.join(KAPPA_DIR, "stock", "kappa_data_month.json")

_MCCALL_BASE = {'p_bar': 0.20, 'use_res_wage': True, 'mccall_b': 0.0, 'mccall_beta': 0.996, 'rank_weight': 'raw',
                'mccall_r_source': 'offer_dist', 'mccall_window': 3, 'mccall_m': 5.0, 'mccall_soft': False,
                'cost_unit': 'pounds'}

VARIANTS = {
    'mccall30':    {'u_search_rule': 'mccall', 'opt_search_params': {**_MCCALL_BASE, 'full_offer_set': False}},
    'mccall_all':  {'u_search_rule': 'mccall', 'opt_search_params': {**_MCCALL_BASE, 'full_offer_set': True}},
    'planner_fwd': {'u_search_rule': 'planner_fwd',
                    'opt_search_params': {'rank_weight': 'raw', 'mccall_b': 0.0, 'mccall_beta': 0.996,
                                          'mccall_r_source': 'offer_dist', 'cost_unit': 'pounds',
                                          'mccall_window': 3, 'mccall_m': 5.0, 'planner_fwd_sweeps': 3,
                                          'planner_below_prob': 0.0}},
}
LABELS = {'mccall30': 'McCall (30 Vacancies)', 'mccall_all': 'McCall (All Vacancies)',
          'planner_fwd': 'Forward-Looking Planner'}
COLORS = {'mccall30': '#7B3294', 'mccall_all': '#C51B7D', 'planner_fwd': '#D94801'}

# Test (2026-12-05): expectations from the open-vacancy stock instead of the lognormal (mccall_offer_src 'stock'),
# same kappa and d_u / gamma_u as the base variant, to see how much the offer source moves the results
for _b in list(VARIANTS):
    VARIANTS[_b + '_stock'] = deepcopy(VARIANTS[_b])
    VARIANTS[_b + '_stock']['opt_search_params']['mccall_offer_src'] = 'stock'
    LABELS[_b + '_stock'] = LABELS[_b] + ', Stock Offers'
COLORS.update({'mccall30_stock': '#C2A5CF', 'mccall_all_stock': '#F1B6DA', 'planner_fwd_stock': '#FDAE6B'})
KAPPA_FROM = {_b + '_stock': _b for _b in ('mccall30', 'mccall_all', 'planner_fwd')}

# ABC estimates (posterior-weighted means, final generation), copied from
# opt_search_benchmark/recalibration_otj_disc/<name>_estimate.json (runs of 2026-12-04/05: priors d_u U(0.001, 0.1),
# gamma_u U(0.0001, 0.75), 100 particles, 8 generations, data-month kappa). NB the ABC used delay=24 (burn-in), the
# benchmark and the paper calibration delay=25.
CALIBRATED = {
    'mccall30':    {'d_u': 0.006630450616579621, 'gamma_u': 0.04550724399658287},
    'mccall_all':  {'d_u': 0.004463502496282955, 'gamma_u': 0.05256909928674262},
    'planner_fwd': {'d_u': 0.005528481165016834, 'gamma_u': 0.0483628527625843},
}
# Stock-offer variants: their own ABC (opt_search_benchmark/recalibration_otj_disc_stock/<name>_estimate.json, runs of
# 2026-12-06: same priors, 100 particles, 8 generations, delay=25, stock-offer kappa)
CALIBRATED.update({
    'mccall30_stock':    {'d_u': 0.009481089878508035, 'gamma_u': 0.0735865018624123},
    'mccall_all_stock':  {'d_u': 0.006705487651832263, 'gamma_u': 0.05370492842310403},
    'planner_fwd_stock': {'d_u': 0.007147945193378309, 'gamma_u': 0.0810058308742906},
})


def load_kappa(name, required=True):
    """kappa for a variant from the data-month calibration (opt_search_kappa_data.py). The *_stock variants
    read theirs from the data month with stock offers (KAPPA_JSON_STOCK, approved 2026-12-05: mccall_all_stock
    67.48; mccall30_stock and planner_fwd_stock the $1 floor)."""
    path = KAPPA_JSON_STOCK if name.endswith('_stock') else KAPPA_JSON
    if os.path.exists(path):
        with open(path) as f:
            k = json.load(f).get(name, {}).get('kappa')
        if k is not None:
            return float(k)
    if required:
        raise FileNotFoundError(f"no data-month kappa for '{name}' in {KAPPA_JSON}: run opt_search_kappa_data.py")
    return None


def variant(name, required=True):
    """Scenario dict for a variant: rule, parameters with the data-month kappa, and calibrated d_u / gamma_u
    (top level) when estimated. With required=False a missing kappa is left as None."""
    v = deepcopy(VARIANTS[name])
    v['opt_search_params']['kappa'] = load_kappa(name, required)
    v.update(CALIBRATED.get(name, {}))
    return v
