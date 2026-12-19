"""
opt_search_policy_scenarios.py

The two policy exercises, run for every search rule kept for the paper (Maria's request: check all models in the
LTUER policy and the Eloundou shock scenario):

  ltu       LTU preferential hiring (ltu_hire_bias = 1.0, i.e. long-term unemployed applicants weighted x2) against
            no bias, over the historical window 2001-2024 -- as entry_policy_exercise.py Section 5B /
            ltu_cross_model_hirefix.py, on the otj_disc reference model.
  eloundou  The AI-exposure (Eloundou v2) demand shock: warm start from each rule's own 2024 state, then 20 years
            with vs without the S-curve shock (EXPOSURE_EXERCISE=shock, default) or, under the shock, entry-level
            preferential hiring vs none (EXPOSURE_EXERCISE=policy) -- as exposure_entry_policy_exercise.py
            Sections 9-11 on the otj_disc model.

Rules (search of the unemployed; everything else is the otj_disc reference model):
  paper        CPS application schedule, DWS reservation wage (the paper model), paper d_u / gamma_u
  sticky       optimizing, sticky beliefs, kappa 0.015, paper d_u / gamma_u (its ABC estimate was the paper's)
  bayes_month  optimizing, Bayesian beliefs, kappa 0.015, paper d_u / gamma_u
  mccall30, mccall_all, planner_fwd   opt_search_variants.py, data-month kappa, d_u / gamma_u from their ABC
               (recalibration_otj_disc/<rule>_estimate.json; a rule without an estimate yet is skipped)
  sticky_dm, bayes_month_dm   the behavioural rules with their data-month kappa, if recalibrated
               (<rule>_estimate.json present); otherwise skipped

Nothing in the two exercise scripts is changed: their own setup code (network, parameters, shock construction,
run helpers) is executed from their source, with run_single_local replaced by model_fun_opt.run_single_opt (same
arguments and return values, plus the search rule), and with every file write switched off while it runs.

Writes ONLY to output/.../opt_search_benchmark/policy_scenarios/:
  ltu/<rule>_baseline.pkl, ltu/<rule>_ltu_bias.pkl     {key: (transition_df, grouped_df, occ_df)}, as
                                                       entry_policy_exercise.run_policy_scenario returns
  ltu/ltu_policy_summary.csv, ltu/figures/ltu_policy_by_rule.png
  eloundou_v2_<exercise>/warmstart_<rule>.pkl          warm-start states (each rule's own 2024 state)
  eloundou_v2_<exercise>/shock_results_<rule>.pkl      (results, wage_age) as exposure_entry_policy_exercise
  eloundou_v2_<exercise>/shock_summary.csv, figures/entry_uer_delta_by_rule.png
Caches are reused when they exist (delete one to rerun it).

Run from calibration_remote/ AFTER the ABC calibrations have finished (uses N_WORKERS cores):
    ~/.venvs/transition_abm/bin/python opt_search_policy_scenarios.py
    POLICY_EXERCISES=ltu POLICY_RULES=paper,mccall30 ~/.venvs/transition_abm/bin/python opt_search_policy_scenarios.py
Settings (environment): POLICY_EXERCISES (ltu,eloundou), POLICY_RULES (all available), EXPOSURE_EXERCISE (shock),
N_LTU_SIMS (10 per arm), N_WS_SIMS (10 warm starts), N_WORKERS (6).
"""
import os
import sys
import json
import pickle
import random
import multiprocessing as mp
from copy import deepcopy
from unittest import mock

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

import opt_search_variants as ov
from model_fun_opt import run_single_opt

EXERCISES = [x for x in os.environ.get('POLICY_EXERCISES', 'ltu,eloundou').split(',') if x]
EXPOSURE_EXERCISE = os.environ.get('EXPOSURE_EXERCISE', 'shock')
N_LTU_SIMS = int(os.environ.get('N_LTU_SIMS', 10))
N_WS_SIMS = int(os.environ.get('N_WS_SIMS', 10))
N_WORKERS = int(os.environ.get('N_WORKERS', 6))
assert N_WORKERS <= (os.cpu_count() or 8) - 2, "leave at least 2 cores free"

# POLICY_OUT_SUBDIR / POLICY_RECAL_SUBDIR (2026-12-06): e.g. policy_scenarios_stock / recalibration_otj_disc_stock for
# the stock-offer variants, so their outputs never mix with (or reuse the caches of) the lognormal ones
OUT_DIR = os.path.join(ov.BENCH_DIR, os.environ.get('POLICY_OUT_SUBDIR', 'policy_scenarios') + "/")
LTU_DIR = os.path.join(OUT_DIR, "ltu/")
ELO_DIR = os.path.join(OUT_DIR, f"eloundou_v2_{EXPOSURE_EXERCISE}/")
RECAL_DIR = os.path.join(ov.BENCH_DIR, os.environ.get('POLICY_RECAL_SUBDIR', 'recalibration_otj_disc') + "/")
assert os.path.isdir(RECAL_DIR), f"no ABC estimates folder {RECAL_DIR}"
assert os.path.abspath(OUT_DIR).startswith(os.path.abspath(ov.BENCH_DIR)), OUT_DIR
CALIB_CSV = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/calibrated_params_all_exog_wage_update_True.csv")
OTJ_DISC = {'otj': True, 'cyc_otj': False, 'cyc_ue': False, 'disc': True, 'wage_prefs': True, 'strict_rw': False}


def _out(*parts):
    p = os.path.abspath(os.path.join(*parts))
    assert p.startswith(os.path.abspath(OUT_DIR)), f"refusing to write outside {OUT_DIR}: {p}"
    return p


# ── Search rules and their parameters ─────────────────────────────────────────
_ref = pd.read_csv(CALIB_CSV)
_ref = _ref[_ref['model_cat'] == 'otj_disc'].sort_values('Timestamp', ascending=False)
PAPER_SEP = {k: float(_ref.loc[_ref['Parameter'] == k, 'Value'].iloc[0]) for k in ('d_u', 'gamma_u')}


def _estimate(name):
    p = os.path.join(RECAL_DIR, f"{name}_estimate.json")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        e = json.load(f)
    return {'d_u': float(e['d_u']), 'gamma_u': float(e['gamma_u'])}


def _kappa_dm(name):
    p = ov.KAPPA_JSON
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return json.load(f).get(name, {}).get('kappa')


RULES = {
    'paper':       {'u_search_rule': 'empirical', 'opt_search_params': None, **PAPER_SEP},
    # keep in sync with opt_search_benchmark.SCENARIOS 'sticky' / 'bayes_month'
    'sticky':      {'u_search_rule': 'sticky', 'opt_search_params': {'p_bar': 0.20, 'kappa': 0.015, 'beta0': 1.0,
                                                                     'omega': 0.10, 'r': 0.10}, **PAPER_SEP},
    'bayes_month': {'u_search_rule': 'bayes_month', 'opt_search_params': {'p_bar': 0.30, 'kappa': 0.015, 'N0': 2.0},
                    **PAPER_SEP},
}
for _n in ov.VARIANTS:
    _e = _estimate(_n)
    if _e is not None:
        _v = ov.variant(_n)
        RULES[_n] = {'u_search_rule': _v['u_search_rule'], 'opt_search_params': _v['opt_search_params'], **_e}
for _n, _base in (('sticky_dm', 'sticky'), ('bayes_month_dm', 'bayes_month')):
    _e, _k = _estimate(_n), _kappa_dm(_n)
    if _e is not None and _k is not None:
        RULES[_n] = {**deepcopy(RULES[_base]), **_e}
        RULES[_n]['opt_search_params']['kappa'] = _k
_only = [x for x in os.environ.get('POLICY_RULES', '').split(',') if x]
_missing = [r for r in _only if r not in RULES]
if _missing:
    print(f"no parameters yet for {_missing} (ABC estimate or data-month kappa missing): skipped", flush=True)
RULES = {k: v for k, v in RULES.items() if not _only or k in _only}
LABELS = {'paper': 'CPS Schedule (Paper Model)', 'sticky': 'Optimizing: Sticky Beliefs',
          'bayes_month': 'Optimizing: Bayesian Beliefs', 'sticky_dm': 'Optimizing: Sticky Beliefs',
          'bayes_month_dm': 'Optimizing: Bayesian Beliefs', **ov.LABELS}
COLORS = {'paper': '#4D4D4D', 'sticky': '#08306B', 'bayes_month': '#4292C6', 'sticky_dm': '#08306B',
          'bayes_month_dm': '#4292C6', **ov.COLORS}


def _rule_params(name):
    r = RULES[name]
    return {'u_search_rule': r['u_search_rule'], 'opt_search_params': deepcopy(r['opt_search_params']),
            'd_u': r['d_u'], 'gamma_u': r['gamma_u']}


# ── The exercise scripts' own setup code, executed with writes off ────────────
_NO_WRITES = [mock.patch('pandas.DataFrame.to_csv'), mock.patch('matplotlib.pyplot.savefig'),
              mock.patch('matplotlib.figure.Figure.savefig'), mock.patch('plot_style.save_plot_standard')]


def _between(src, start, end):
    assert src.count(start) == 1 and src.count(end) == 1, (start[:50], end[:50])
    i = src.index(start)
    return src[i:src.index(end, i)]


def _exec_setup(src, path):
    ns = {'__file__': path, '__name__': 'policy_setup'}
    for p in _NO_WRITES:
        p.start()
    try:
        exec(compile(src, path, 'exec'), ns)
    finally:
        for p in _NO_WRITES:
            p.stop()
    ns['run_single_local'] = run_single_opt   # same arguments / returns, plus the search rule
    return ns


def _ltu_setup():
    path = os.path.join(PROJECT_ROOT, "entry_policy_exercise.py")
    src = open(path).read()
    setup = "\n".join([   # as ltu_cross_model_hirefix.py
        _between(src, '"""\nentry_policy_exercise.py', "# ── Load cached simulation results"),
        _between(src, "from copy import deepcopy\nfrom scipy.stats import gaussian_kde as _gkde",
                 "# ── Baseline economy-wide time series"),
        _between(src, "_CM_SPECS = {", "if os.path.exists(CROSS_MODEL_PKL) and not FORCE_CROSS_RERUN:"),
    ]).replace("SAVE_FIG5_TO_DROPBOX = True", "SAVE_FIG5_TO_DROPBOX = False")
    return _exec_setup(setup, path)


def _elo_setup():
    os.environ['EXPOSURE_EXERCISE'] = EXPOSURE_EXERCISE
    path = os.path.join(PROJECT_ROOT, "exposure_entry_policy_exercise.py")
    src = open(path).read()
    setup = src[:src.index('print("\\n=== Section 4: Warm-start runs ===")')]
    return _exec_setup(setup, path)


def _reseed():
    s = int.from_bytes(os.urandom(4), 'little')
    random.seed(s)
    np.random.seed(s)


# ── Jobs (one per rule and exercise; run in forked workers) ───────────────────
NS = {}


def _ltu_job(name):
    _reseed()
    ns = NS['ltu']
    bp = ns['_build_model_params']('otj_disc')
    bp.update(_rule_params(name))
    for arm, overrides in (('baseline', {}), ('ltu_bias', {'ltu_hire_bias': 1.0})):
        p = _out(LTU_DIR, f"{name}_{arm}.pkl")
        if os.path.exists(p):
            print(f"  [ltu {name}] {arm}: cached", flush=True)
            continue
        res = ns['run_policy_scenario'](f"{name}_{arm}", overrides, bp, ns['CALIB_DATE'], n_sims=N_LTU_SIMS)
        with open(p, 'wb') as f:
            pickle.dump({f"{name}_{arm}": res}, f)
        print(f"  [ltu {name}] {arm}: saved {p}", flush=True)
    return ('ltu', name)


def _elo_job(name):
    _reseed()
    ns = NS['eloundou']
    bp = deepcopy(ns['REF_BASE_PARAMS'])
    bp.update(OTJ_DISC)
    bp['theta'] = None
    bp.update(_rule_params(name))
    ws_p = _out(ELO_DIR, f"warmstart_{name}.pkl")
    if os.path.exists(ws_p):
        with open(ws_p, 'rb') as f:
            states = pickle.load(f)
    else:
        states = ns['_run_warmstart_batch'](bp, N_WS_SIMS, name)
        with open(ws_p, 'wb') as f:
            pickle.dump(states, f)
    sh_p = _out(ELO_DIR, f"shock_results_{name}.pkl")
    if not os.path.exists(sh_p):
        sbp = deepcopy(bp)
        sbp.update({'time_steps': int(ns['SHOCK_OCC_ARRAY'].shape[1]), 'occ_shocks_data': ns['SHOCK_OCC_ARRAY'],
                    'vac_data': ns['SHOCK_VAC_DATA'], 'delay': ns['SHOCK_DELAY']})
        res = ns['_run_shock_batch'](sbp, ns['SHOCK_SCENARIOS'], states, sim_id_offset=0, label=name)
        with open(sh_p, 'wb') as f:
            pickle.dump(res, f)
    print(f"  [eloundou {name}] done", flush=True)
    return ('eloundou', name)


def _job(spec):
    kind, name = spec
    return _ltu_job(name) if kind == 'ltu' else _elo_job(name)


# ── Summaries and figures ─────────────────────────────────────────────────────
def _ltu_summary():
    from plot_style import TEXTWIDTH, ROW_HEIGHT, save_plot_standard
    rows = []
    for name in RULES:
        arms = {}
        for arm in ('baseline', 'ltu_bias'):
            p = os.path.join(LTU_DIR, f"{name}_{arm}.pkl")
            if not os.path.exists(p):
                break
            with open(p, 'rb') as f:
                _, g, _ = pickle.load(f)[f"{name}_{arm}"]
            g = g[g['DATE'] <= '2019-12-31']
            arms[arm] = g.groupby('sim_id').apply(
                lambda d: pd.Series({'UER': d['UER'].mean(),
                                     'LTUER': (d['LT Unemployed Persons'] / d['Unemployment']).mean()}))
        if len(arms) < 2:
            continue
        for k in ('UER', 'LTUER'):
            b, t = arms['baseline'][k], arms['ltu_bias'][k]
            d = t.mean() - b.mean()
            se = np.sqrt(t.var(ddof=1) / len(t) + b.var(ddof=1) / len(b))
            rows.append({'rule': name, 'metric': k, 'baseline': b.mean(), 'ltu_bias': t.mean(), 'delta': d,
                         'delta_ci95': 1.96 * se, 'n_sims': len(b)})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(_out(LTU_DIR, "ltu_policy_summary.csv"), index=False)
    print(df.round(4).to_string(index=False))
    os.makedirs(_out(LTU_DIR, "figures"), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(TEXTWIDTH, ROW_HEIGHT))
    for ax, k in zip(axes, ('UER', 'LTUER')):
        s = df[df['metric'] == k]
        y = np.arange(len(s))[::-1]
        ax.barh(y, 100 * s['delta'], xerr=100 * s['delta_ci95'], color=[COLORS[r] for r in s['rule']], height=0.7)
        ax.axvline(0, color='grey', lw=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels([LABELS[r] for r in s['rule']] if k == 'UER' else [], fontsize=7)
        ax.set_title(f"{k}: LTU Bias − Baseline", fontweight='bold', fontsize=8)
        ax.set_xlabel("pp, mean over 2001–2019", fontsize=7)
    plt.tight_layout()
    save_plot_standard(fig, _out(LTU_DIR, "figures", "ltu_policy_by_rule.png"), aspect_ratio=ROW_HEIGHT / TEXTWIDTH,
                       apply_grid=False)


def _elo_summary():
    from plot_style import TEXTWIDTH, ROW_HEIGHT, save_plot_standard, add_shared_legend
    ns = NS.get('eloundou')
    if ns is None:
        return
    entry = ns['ENTRY_IDS']
    base, treat = ns['BASE_SCEN'], ns['TREAT_SCEN']
    rows, series = [], {}
    for name in RULES:
        p = os.path.join(ELO_DIR, f"shock_results_{name}.pkl")
        if not os.path.exists(p):
            continue
        with open(p, 'rb') as f:
            res, _ = pickle.load(f)

        def _entry_uer(occ):
            o = occ[occ['Occupation'].isin(entry)].groupby(['sim_id', 'Time Step'])[['Unemployment', 'Workers']].sum()
            return (o['Unemployment'] / o['Workers']).unstack('sim_id')
        d = _entry_uer(res[treat][1]) - _entry_uer(res[base][1])     # paired by warm start (sim_id)
        series[name] = d
        last5 = d.iloc[-60:].mean()
        rows.append({'rule': name, 'delta_entry_uer_last5y': last5.mean(),
                     'ci95': 1.96 * last5.std(ddof=1) / np.sqrt(len(last5)),
                     'delta_entry_uer_first5y': d.iloc[:60].mean().mean(), 'n_sims': d.shape[1]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(_out(ELO_DIR, "shock_summary.csv"), index=False)
    print(df.round(4).to_string(index=False))
    os.makedirs(_out(ELO_DIR, "figures"), exist_ok=True)
    fig, ax = plt.subplots(figsize=(TEXTWIDTH, ROW_HEIGHT))
    for name, d in series.items():
        m = 100 * d.mean(axis=1)
        h = 100 * 1.96 * d.std(axis=1, ddof=1) / np.sqrt(d.shape[1])
        ax.plot(m.index / 12, m.values, color=COLORS[name], lw=1.2, label=LABELS[name])
        ax.fill_between(m.index / 12, m - h, m + h, color=COLORS[name], alpha=0.15, lw=0)
    ax.axhline(0, color='grey', lw=0.6)
    ax.set_xlabel("Years Since Shock Onset")
    ax.set_ylabel("Change in Entry-Level UER (pp)")
    ax.set_title(f"Entry-Level Unemployment Rate: {ns['TREAT_LABEL']} − {ns['BASE_LABEL']}", fontweight='bold')
    add_shared_legend(fig, {LABELS[n]: COLORS[n] for n in series})
    save_plot_standard(fig, _out(ELO_DIR, "figures", "entry_uer_delta_by_rule.png"), aspect_ratio=ROW_HEIGHT / TEXTWIDTH)


if __name__ == "__main__":
    print(f"Rules: {list(RULES)}; exercises: {EXERCISES}; {N_WORKERS} workers", flush=True)
    for name, r in RULES.items():
        print(f"  {name}: {r['u_search_rule']}, d_u={r['d_u']:.5f}, gamma_u={r['gamma_u']:.4f}, "
              f"kappa={(r['opt_search_params'] or {}).get('kappa')}", flush=True)
    jobs = []
    if 'ltu' in EXERCISES:
        os.makedirs(_out(LTU_DIR), exist_ok=True)
        NS['ltu'] = _ltu_setup()
        jobs += [('ltu', n) for n in RULES]
    if 'eloundou' in EXERCISES:
        os.makedirs(_out(ELO_DIR), exist_ok=True)
        NS['eloundou'] = _elo_setup()
        jobs += [('eloundou', n) for n in RULES]
    with mp.get_context('fork').Pool(min(N_WORKERS, len(jobs))) as pool:
        for kind, name in pool.imap_unordered(_job, jobs):
            print(f"✓ {kind} {name}", flush=True)
    if 'ltu' in EXERCISES:
        _ltu_summary()
    if 'eloundou' in EXERCISES:
        _elo_summary()
    print(f"Done. Outputs in {OUT_DIR}", flush=True)
