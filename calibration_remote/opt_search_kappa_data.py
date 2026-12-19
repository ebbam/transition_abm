"""
opt_search_kappa_data.py

Application cost kappa for each optimizing search rule, set by one method before any ABM run and then held
fixed: kappa is the cost (share of the previous wage) at which the rule, applied to a representative
"data month", sends 5.25 applications per unemployed worker on average (the CPS mean, matched by the paper
model by construction). Applications include the paper model's below-R extras where a rule has them.

The data month (2001-2019 averages; the model's own inputs where the model has them):
  - workers and wages: the initial network (OEWS wage distributions, data employment shares); unemployed
    searchers drawn from its unemployed, with their previous wages
  - scale: U and V relative to employment from the 2001-2019 mean unemployment and vacancy (JOLTS) rates
  - vacancies: occupation drawn in proportion to target demand, wage drawn from the occupation's OEWS
    lognormal, as the model creates vacancies
  - reachable vacancies and the 30-draw sample: the network, exactly as opt_search_and_apply draws them
  - chance of being picked: the model's competition measure (mean over vacancies of 1/applicants, 1 for none)
    for Poisson applications with mean a = (5.25 U + 0.07 E emp_apps) / V
  - unemployment durations (sticky / Bayesian beliefs, DWS reservation wage): CPS DURUNEMP, 2004-2019 (the
    file starts in 2004), duration in months + 1 = months unemployed at search
  - McCall / planner reservation wage: R in pounds per occupation of origin from the vacancy wage distribution
    (mccall_offer_R: OEWS lognormals of the reachable occupations, weighted by network weight x the data month's
    vacancies), with the 2001-2019 CPS UE and EU rates (Eeckhout replication flows) as lambda and delta
    (economy-wide; in the ABM lambda is by occupation of origin). Their cost is in pounds (cost_unit), the
    behavioural rules' a share of the previous wage.
  - For reference only: the McCall ratio implied by the CPS UE wage ratios (data/behav_params/ue_wage_ratios),
    when that file exists.
  - planner: the whole data month's unemployed solved together (planner_fwd_assign, nothing submitted), with
    employed applicants per vacancy 0.07 E emp_apps / V

Rules: the variants in opt_search_variants.py (mccall30, mccall_all, planner_fwd) and the behavioural rules with
their benchmark parameters (sticky_dm, bayes_month_dm).

If even kappa = 0 gives fewer than 5.25 applications, kappa = $1 (KAPPA_FLOOR: a token positive cost;
kappa = 0 would be the closest to the target). The 'pounds' cost unit is US dollars: the model's wages are OEWS.

Writes ONLY to output/.../opt_search_benchmark/kappa_data_month/:
  kappa_data_month.json   per rule: kappa, mean applications at kappa (main + extras), inputs
  data_month_inputs.json  the data month's aggregates
Existing entries for rules not computed in this run are kept.

Run from calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_kappa_data.py                # all rules with inputs available
    KAPPA_RULES=sticky_dm,bayes_month_dm ~/.venvs/transition_abm/bin/python opt_search_kappa_data.py
"""
import os
import sys
import json
import math
import random
import datetime
from types import SimpleNamespace
from unittest import mock
from copy import deepcopy

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

import opt_search_variants as ov

# KAPPA_OUT_SUBDIR=stock writes to kappa_data_month/stock/ (2026-12-05), leaving the files in KAPPA_DIR untouched
OUT_DIR = os.path.join(ov.KAPPA_DIR, os.environ['KAPPA_OUT_SUBDIR']) if os.environ.get('KAPPA_OUT_SUBDIR') \
    else ov.KAPPA_DIR
TARGET_APPS = 5.25
KAPPA_FLOOR = 1.0                  # $1 per application where even free applications fall short of the target
OTJ_SHARE, EMP_APPS = 0.07, 1      # otj_disc: fixed 7% of employed search, emp_apps applications each
BELOW_PROB = 0.15                  # paper model's chance of applying to each below-R vacancy in the sample
YEARS = ("2001-01-01", "2019-12-01")
N_SEARCHERS, N_DRAWS, SEED = 1000, 3, 2026
N_PLANNER_MONTHS = 3               # independent data months for the planner, averaged
RATIO_CSV = os.path.join(REPO_ROOT, "data/behav_params/ue_wage_ratios/ue_wage_ratios_ue_strict.csv")

# Behavioural rules at their benchmark parameters (opt_search_benchmark.SCENARIOS 'sticky', 'bayes_month')
BEHAV = {'sticky_dm': {'u_search_rule': 'sticky',
                       'opt_search_params': {'p_bar': 0.20, 'beta0': 1.0, 'omega': 0.10, 'r': 0.10}},
         'bayes_month_dm': {'u_search_rule': 'bayes_month', 'opt_search_params': {'p_bar': 0.30, 'N0': 2.0}}}
RULES_ALL = list(BEHAV) + list(ov.VARIANTS)
_only = [x for x in os.environ.get('KAPPA_RULES', '').split(',') if x]
RULES = [r for r in RULES_ALL if not _only or r in _only]


def _out(name):
    p = os.path.abspath(os.path.join(OUT_DIR, name))
    assert p.startswith(os.path.abspath(OUT_DIR)), f"refusing to write outside {OUT_DIR}: {p}"
    return p


# ── Model inputs (writes disabled, as in opt_search_benchmark.py) ─────────────
_NO_WRITES = [mock.patch('pandas.DataFrame.to_csv'), mock.patch('matplotlib.pyplot.savefig'),
              mock.patch('matplotlib.figure.Figure.savefig')]
for _p in _NO_WRITES:
    _p.start()
from network_input_builder import network_input_builder
from abm_funs import reservation_wage, res_wage_dat
from opt_search_funs import (OPT_SEARCH_DEFAULTS, belief_sticky, belief_bayes, optimal_apps, _rank_weights,
                             mccall_reservation_wage, planner_fwd_assign, mccall_offer_R, app_cost)
mod_data, net_temp, vacs0, occ_ids, _ = network_input_builder(
    "full_omn", complete=False, delay=24, calib_date=["2001-01-01", "2019-05-01"])
for _p in _NO_WRITES:
    _p.stop()

# ── Data aggregates ────────────────────────────────────────────────────────────
macro = pd.read_csv(os.path.join(REPO_ROOT, "data/macro_vars/collated_macro_observations.csv"), parse_dates=['DATE'])
macro = macro[(macro['DATE'] >= YEARS[0]) & (macro['DATE'] <= YEARS[1])]
u_rate, v_rate = float(macro['UER'].mean()), float(macro['VACRATE'].mean())
flows = pd.read_csv(os.path.join(REPO_ROOT, "data/behav_params/Eeckhout_Replication/cps_data/transition_rates_96_24.csv"),
                    parse_dates=['date'])
flows = flows[(flows['date'] >= YEARS[0]) & (flows['date'] <= YEARS[1])]
lam_data, delta_data = float(flows['ue'].mean()), float(flows['eu'].mean())
dur = pd.read_csv(os.path.join(PROJECT_ROOT, "data/ltuer_cps_data_new.csv"))
dur = dur[(dur['YEAR'] >= 2004) & (dur['YEAR'] <= 2019)].groupby('DURUNEMP_MO')['n'].sum()
dur_share = (dur / dur.sum()).rename(index=lambda d: int(d) + 1)       # months unemployed at search

E = sum(len(o.list_of_employed) for o in net_temp)
U = int(round(E * u_rate / (1 - u_rate)))
V = int(round(E * v_rate / (1 - v_rate)))
apps_per_vac = (TARGET_APPS * U + OTJ_SHARE * EMP_APPS * E) / V
# model competition measure for Poisson(a) applicants: P(0) * 1 + sum_{n>=1} P(n) / n
_n = np.arange(1, 400)
p_comp = float(math.exp(-apps_per_vac) +
               np.sum(np.exp(-apps_per_vac + _n * np.log(apps_per_vac) - np.array([math.lgamma(k + 1) for k in _n])) / _n))
e_per_vac = OTJ_SHARE * EMP_APPS * E / V

ratios = None
if os.path.exists(RATIO_CSV):
    _r = pd.read_csv(RATIO_CSV)
    ratios = (_r['ratio'].to_numpy(float), _r['weight'].to_numpy(float))
r_data = (mccall_reservation_wage(1.0, ratios[0], lam_data, delta_data,
                                  {**OPT_SEARCH_DEFAULTS, 'mccall_b': 0.0, 'mccall_beta': 0.996}, weights=ratios[1])
          if ratios is not None else None)

inputs = {'years': YEARS, 'E_model': E, 'U': U, 'V': V, 'u_rate': u_rate, 'v_rate': v_rate,
          'apps_per_vacancy': apps_per_vac, 'p_pick': p_comp, 'employed_apps_per_vacancy': e_per_vac,
          'lambda_ue': lam_data, 'delta_eu': delta_data, 'r_mccall_cps_ratios_reference': r_data,
          'ratio_file': RATIO_CSV if ratios is not None else None,
          'n_ratios': int(ratios[0].size) if ratios is not None else 0,
          'duration_years': [2004, 2019], 'mean_months_unemployed': float((dur_share * dur_share.index).sum())}
print(json.dumps(inputs, indent=1), flush=True)

# ── The data month: searchers and vacancies ──────────────────────────────────
rng = np.random.default_rng(SEED)
random.seed(SEED)
td = np.array([float(o.target_demand) for o in net_temp])


def draw_vacancies(n):
    occ = rng.choice(len(net_temp), size=n, p=td / td.sum())
    return [SimpleNamespace(occupation_id=int(o), applicants=[],
                            wage=float(rng.lognormal(net_temp[o].wage_mu, net_temp[o].wage_sigma))) for o in occ]


pool_u = [w for o in net_temp for w in o.list_of_unemployed]


def draw_searchers(n):
    return [SimpleNamespace(occupation_id=w.occupation_id, wage=float(w.wage), time_unemployed=1, n_fail=0)
            for w in (pool_u[k] for k in rng.integers(0, len(pool_u), size=n))]


def reachable(vac_list):
    by_occ = {}
    for v in vac_list:
        by_occ.setdefault(v.occupation_id, []).append(v)
    out = []
    for o in net_temp:
        pool, wts = [], []
        for oid, wt in o.neigh_nonzero:
            vs = by_occ.get(oid, [])
            pool.extend(vs)
            wts.extend([wt] * len(vs))
        out.append((pool, wts))
    return out


VACS = draw_vacancies(V)
REACH = reachable(VACS)
SEARCHERS = [s for s in draw_searchers(N_SEARCHERS) if REACH[s.occupation_id][0]]
n_no_reach = N_SEARCHERS - len(SEARCHERS)
SAMPLES = []   # per searcher: N_DRAWS 30-draw samples (with replacement, network-weighted), as in the ABM
for s in SEARCHERS:
    pool, wts = REACH[s.occupation_id]
    SAMPLES.append([random.choices(pool, weights=wts, k=min(30, len(pool))) for _ in range(N_DRAWS)])
inputs['mean_distinct_in_30_sample'] = float(np.mean([len({id(v) for v in d}) for ss in SAMPLES for d in ss]))
inputs['mean_reachable_vacancies'] = float(np.mean([len(REACH[s.occupation_id][0]) for s in SEARCHERS]))
inputs['share_searchers_no_reachable_vacancy'] = n_no_reach / N_SEARCHERS


def offer_R(vac_list, src='lognormal'):
    """McCall R (pounds) by occupation of origin for this data month's vacancies, CPS lambda / delta.
    src (mccall_offer_src): 'lognormal' = OEWS lognormals of the reachable occupations; 'stock' = the wages of
    this data month's vacancies in them (the same vacancies the searchers sample)."""
    net = [SimpleNamespace(occupation_id=o.occupation_id, neigh_nonzero=o.neigh_nonzero, wage_mu=o.wage_mu,
                           wage_sigma=o.wage_sigma, list_of_neigh_weights=o.list_of_neigh_weights,
                           mccall_lambda=lam_data, mccall_delta=delta_data) for o in net_temp]
    cnt, wages = {}, {}
    for v in vac_list:
        cnt[v.occupation_id] = cnt.get(v.occupation_id, 0) + 1
        wages.setdefault(v.occupation_id, []).append(v.wage)
    mccall_offer_R(net, cnt, {**OPT_SEARCH_DEFAULTS, 'mccall_beta': 0.996, 'mccall_offer_src': src},
                   vac_wages=wages)
    return net


NET_R = offer_R(VACS)
NET_R_STOCK = offer_R(VACS, 'stock')
_Rk = np.array([NET_R_STOCK[s.occupation_id].mccall_R for s in SEARCHERS])
inputs['mccall_R_stock_over_lognormal_mean'] = float(np.nanmean(_Rk / np.array([NET_R[s.occupation_id].mccall_R
                                                                                  for s in SEARCHERS])))
inputs['mccall_R_stock_over_prev_wage_mean'] = float(np.nanmean(_Rk / np.array([s.wage for s in SEARCHERS])))
print(f"McCall R, stock offers / lognormal offers (data month, mean over searchers): "
      f"{inputs['mccall_R_stock_over_lognormal_mean']:.3f}; stock R / previous wage: "
      f"{inputs['mccall_R_stock_over_prev_wage_mean']:.2f}", flush=True)
_Rs = np.array([NET_R[s.occupation_id].mccall_R for s in SEARCHERS])
_ws = np.array([s.wage for s in SEARCHERS])
inputs['mccall_R_over_prev_wage_mean'] = float(np.nanmean(_Rs / _ws))
inputs['mccall_R_over_prev_wage_p10_p90'] = [float(x) for x in np.nanquantile(_Rs / _ws, [0.1, 0.9])]
print(f"McCall R / previous wage (data month): mean {inputs['mccall_R_over_prev_wage_mean']:.2f}, "
      f"10th-90th {inputs['mccall_R_over_prev_wage_p10_p90'][0]:.2f}-{inputs['mccall_R_over_prev_wage_p10_p90'][1]:.2f}",
      flush=True)
print(f"distinct vacancies in a 30-draw sample: {inputs['mean_distinct_in_30_sample']:.1f}; "
      f"reachable: {inputs['mean_reachable_vacancies']:.1f}", flush=True)


def _dedup(vs):
    seen = set()
    return [v for v in vs if not (id(v) in seen or seen.add(id(v)))]


# ── Per-rule decision problems, precomputed (only kappa varies) ───────────────
def problems(rule_name):
    """List of (weight, p, dV ranked best-first, previous wage, expected below-R extras); mean applications
    for kappa = sum weight * (A*(kappa) + extras) over the list (searchers with nothing reachable count 0)."""
    spec = BEHAV.get(rule_name) or ov.VARIANTS[rule_name]
    rule, prm = spec['u_search_rule'], {**OPT_SEARCH_DEFAULTS, **spec['opt_search_params']}
    out = []
    w_s = (1 - n_no_reach / N_SEARCHERS) / (len(SEARCHERS) * N_DRAWS)
    if rule in ('sticky', 'bayes_month'):
        for s, draws in zip(SEARCHERS, SAMPLES):
            rho = _rank_weights(net_temp[s.occupation_id], prm)
            for d in draws:
                wages = np.array([v.wage for v in d])
                for tau, sh in dur_share.items():
                    R = s.wage * reservation_wage(tau, res_wage_dat)
                    cands = [v for v in _dedup(d) if v.wage >= R]
                    dV = np.sort(np.array([(v.wage - R) * rho[v.occupation_id] for v in cands]))[::-1]
                    belief = (belief_sticky(tau - 1, prm['beta0'], prm['omega'], prm['r']) if rule == 'sticky'
                              else belief_bayes(tau - 1, prm['N0']))
                    out.append((w_s * sh, belief * prm['p_bar'], dV, s.wage, BELOW_PROB * np.sum(wages < R)))
    elif rule == 'mccall':
        for s, draws in zip(SEARCHERS, SAMPLES):
            rw = _rank_weights(net_temp[s.occupation_id], prm)
            R = (NET_R_STOCK if prm.get('mccall_offer_src') == 'stock' else NET_R)[s.occupation_id].mccall_R
            for d in draws:
                cands = REACH[s.occupation_id][0] if prm['full_offer_set'] else _dedup(d)
                g = np.array([(v.wage - R) * rw[v.occupation_id] for v in _dedup(cands)])
                dV = np.sort(g[g > 0])[::-1]
                ex = BELOW_PROB * sum(v.wage < R for v in d) if prm.get('mccall_soft', False) else 0.0
                out.append((w_s, p_comp, dV, s.wage, ex))
    else:
        raise ValueError(rule)
    return out


def mean_apps(probs, kappa, prm):
    prm = {**prm, 'kappa': kappa}
    return sum(wt * (optimal_apps(p, dV, app_cost(prm, w), a_min=prm['a_min'], A_bar=prm['A_bar']) + ex)
               for wt, p, dV, w, ex in probs)


def planner_mean_apps(kappa, prm, months):
    tot = n = 0
    for k, (seekers, vac_by_occ, net) in enumerate(months):
        random.seed(SEED + k)
        tot += planner_fwd_assign(seekers, vac_by_occ, net, {**prm, 'kappa': kappa}, submit=False)
        n += len(seekers)
    return tot / n


def planner_months(prm):
    months = []
    for _ in range(N_PLANNER_MONTHS):
        vl = draw_vacancies(V)
        by_occ = {}
        for v in vl:
            by_occ.setdefault(v.occupation_id, []).append(v)
        net = offer_R(vl, prm.get('mccall_offer_src', 'lognormal'))
        for o in net:
            o.emp_apps_per_vac_last = e_per_vac
        months.append((draw_searchers(U), by_occ, net))
    return months


def bisect(f, lo=1e-7, hi=1.0, iters=40):
    # (cost as a share of the previous wage; pounds rules call it with a range in pounds)
    """kappa with f(kappa) = TARGET_APPS; f falls with kappa (bisection in log kappa)."""
    f_lo, f_hi = f(lo), f(hi)
    if not (f_lo >= TARGET_APPS >= f_hi):
        return None, f_lo, f_hi
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if f(mid) > TARGET_APPS:
            lo = mid
        else:
            hi = mid
    k = float(f"{math.sqrt(lo * hi):.4g}")
    return k, f(k), None


# ── Solve ─────────────────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
res_path = _out("kappa_data_month.json")
results = json.load(open(res_path)) if os.path.exists(res_path) else {}
stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
for name in RULES:
    spec = BEHAV.get(name) or ov.VARIANTS[name]
    prm = {**OPT_SEARCH_DEFAULTS, **spec['opt_search_params']}
    rng_k = (1e-3, 1e6) if prm.get('cost_unit') == 'pounds' else (1e-7, 1.0)
    if spec['u_search_rule'] == 'planner_fwd':
        months = planner_months(prm)
        f = lambda kk: planner_mean_apps(kk, prm, months)
        extras = 0.0
    else:
        probs = problems(name)
        extras = sum(wt * ex for wt, _, _, _, ex in probs)
        f = lambda kk: mean_apps(probs, kk, prm)
    # applications against kappa, from (almost) free applications upwards
    grid = ([0.0, 0.01, 0.1, 1, 10, 30, 100, 300, 1000] if prm.get('cost_unit') == 'pounds'
            else [0.0, 0.001, 0.003, 0.01, 0.03, 0.1])
    curve = {g: f(g) for g in grid}
    print(f"{name}: applications by kappa ({prm.get('cost_unit', 'share')}): " +
          ", ".join(f"{g:g}: {a:.2f}" for g, a in curve.items()), flush=True)
    if curve[0.0] < TARGET_APPS:
        # Even free applications fall short of the target: the cost is not what limits search (few acceptable
        # vacancies in view, or crowding for the planner). The closest the method allows is kappa = 0; a token
        # KAPPA_FLOOR is used instead (user's choice, 2026-12-04), so the cost stays positive
        k = KAPPA_FLOOR if prm.get('cost_unit') == 'pounds' else 0.0
        apps, _ = f(k), None
    else:
        k, apps, _ = bisect(f, *rng_k, iters=40)
    if k is None:
        print(f"{name}: no kappa gives {TARGET_APPS} applications (range {apps:.2f} .. {_:.2f})", flush=True)
        results[name] = {'kappa': None, 'note': 'target outside the range of applications',
                         'max_mean_apps': curve[0.0], 'apps_by_kappa': curve, 'timestamp': stamp}
        continue
    results[name] = {'kappa': k, 'cost_unit': prm.get('cost_unit', 'share'), 'mean_apps': apps, 'apps_by_kappa': curve,
                     'below_r_extras': extras, 'target': TARGET_APPS,
                     'rule': spec['u_search_rule'], 'params': spec['opt_search_params'], 'timestamp': stamp}
    print(f"{name}: kappa = {k:.4g} ({prm.get('cost_unit', 'share')}) -> {apps:.2f} applications per unemployed "
          f"({extras:.2f} below-R extras)",
          flush=True)

with open(res_path, 'w') as f:
    json.dump(results, f, indent=1, default=str)
with open(_out("data_month_inputs.json"), 'w') as f:
    json.dump({**inputs, 'timestamp': stamp}, f, indent=1, default=str)
print(f"Wrote {res_path}")
