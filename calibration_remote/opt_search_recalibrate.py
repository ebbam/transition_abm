"""
opt_search_recalibrate.py

Recalibrates d_u and gamma_u for a benchmark search rule with the paper's calibration method
(calibration_script.py, exogenous vacancies): pyabc ABC-SMC, uniform priors on d_u and gamma_u, distance =
sqrt(sum of squared UER errors / variance of observed UER) over the calibration window, one run per particle,
posterior-weighted mean as the point estimate. Everything else is the otj_disc reference model (Behavioural w.o.
Cyc. OTJ w. RW) exactly as calibrated: same network inputs, calibration window (2001-01 to 2019-05), burn-in
(24), vacancy series and settings. Only the unemployed search rule differs:

    mccall          Rational Expectations: McCall (benchmark scenario mccall_b0_raw_lm; application cost held at
                    its level-matched value from the otj_disc run)
    planner_match   Planner: Max Matches
    sticky          Optimizing: Sticky Beliefs
    empirical       CPS schedule (the paper model itself; a check that the method recovers its parameters)

Differences from calibration_script.py: the model is run through model_fun_opt.run_single_opt (identical to
model_fun.run_single_local for the CPS schedule); priors are set on the command line (required, no defaults);
the run stops after --max_pops generations; output goes to RECAL_DIR below.

WRITES ONLY INSIDE RECAL_DIR (opt_search_benchmark/recalibration_otj_disc/). collate_macro_vars and
network_input_builder have side-effect writes on import/call; both are blocked here.

From calibration_remote/:
    # one run at the current parameters: time per run, memory, distance
    ~/.venvs/transition_abm/bin/python opt_search_recalibrate.py --model mccall --smoke
    # calibration
    caffeinate -i ~/.venvs/transition_abm/bin/python opt_search_recalibrate.py --model mccall \
        --du 0.005 0.03 --gu 0.0001 0.75 --pop_size 100 --max_pops 10 --n_procs 8
    # resume an interrupted run (same arguments plus --continue_calibration)
"""
import os
import sys
import csv
import json
import time
import argparse
import datetime
import resource
import multiprocessing as mp
from unittest import mock

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

BENCH_DIR = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/")
RECAL_DIR = os.path.join(BENCH_DIR, "recalibration_otj_disc/")
CALIB_CSV = os.path.join(PROJECT_ROOT, "output/calib_final/full_omn/exog_vac/calibrated_params_all_exog_wage_update_True.csv")
LEVEL_MATCH_JSON = os.path.join(BENCH_DIR, "overnight_N5_otj_disc/level_match_mccall_b0_raw_lm.json")


def _out(*parts):
    p = os.path.abspath(os.path.join(*parts))
    assert p.startswith(os.path.abspath(RECAL_DIR)), f"refusing to write outside {RECAL_DIR}: {p}"
    return p


# Search rules: the benchmark scenarios of opt_search_benchmark.py (keep in sync)
with open(LEVEL_MATCH_JSON) as f:
    _kappa_mccall = json.load(f)['kappa']
RULES = {
    'empirical': {},
    'sticky': {'u_search_rule': 'sticky',
               'opt_search_params': {'p_bar': 0.20, 'kappa': 0.015, 'beta0': 1.0, 'omega': 0.10, 'r': 0.10}},
    'planner_match': {'u_search_rule': 'planner', 'opt_search_params': {'planner_objective': 'matches'}},
    'mccall': {'u_search_rule': 'mccall',
               'opt_search_params': {'p_bar': 0.20, 'kappa': _kappa_mccall, 'use_res_wage': True,
                                     'mccall_b': 0.0, 'mccall_beta': 0.996, 'full_offer_set': True,
                                     'rank_weight': 'raw'}},
}
# Variants kept for the paper, with their data-month kappa (opt_search_variants.py, opt_search_kappa_data.py);
# a variant without a kappa yet is not offered
import opt_search_variants as _ov
for _n in _ov.VARIANTS:
    _v = _ov.variant(_n, required=False)
    RULES[_n] = {k: _v[k] for k in ('u_search_rule', 'opt_search_params')}   # kappa None until the data month

parser = argparse.ArgumentParser()
parser.add_argument("--model", required=True, choices=list(RULES))
parser.add_argument("--smoke", action="store_true", help="one run at the current otj_disc parameters, then exit")
parser.add_argument("--at", type=float, nargs=2, metavar=("D_U", "GAMMA_U"), help="smoke run at these values instead")
parser.add_argument("--du", type=float, nargs=2, metavar=("LO", "HI"), help="uniform prior bounds for d_u")
parser.add_argument("--gu", type=float, nargs=2, metavar=("LO", "HI"), help="uniform prior bounds for gamma_u")
parser.add_argument("--pop_size", type=int, default=100)
parser.add_argument("--max_pops", type=int, default=10)
parser.add_argument("--min_eps", type=float, default=0.1)
parser.add_argument("--max_sims", type=int, default=6000, help="stop after this many simulations in total")
parser.add_argument("--n_procs", type=int, default=8)
parser.add_argument("--continue_calibration", action="store_true")
parser.add_argument("--kappa", type=float, help="smoke runs only: kappa to use (e.g. before the data month exists)")
# 2026-12-05: the stock-offer recalibrations write to their own folder and use the paper's burn-in (25, as in
# auto_run_model_modified.py and opt_search_benchmark.py); the defaults keep the runs of 2026-12-04/05 reproducible
parser.add_argument("--out_subdir", default="recalibration_otj_disc",
                    help="folder under opt_search_benchmark/ for the .db, estimates and plots")
parser.add_argument("--delay", type=int, default=24, help="burn-in months (24 in the runs of 2026-12-04/05)")
args = parser.parse_args()
RECAL_DIR = os.path.join(BENCH_DIR, args.out_subdir.strip("/") + "/")
assert os.path.abspath(RECAL_DIR).startswith(os.path.abspath(BENCH_DIR)) and args.out_subdir.strip("/"), \
    f"--out_subdir must be a folder inside {BENCH_DIR}"
if args.kappa is not None:
    if not args.smoke:
        parser.error("--kappa is for smoke runs only; calibrations use the data-month kappa")
    RULES[args.model]['opt_search_params']['kappa'] = args.kappa
if RULES[args.model].get('opt_search_params', {}).get('kappa', 0) is None:
    parser.error(f"no data-month kappa for '{args.model}' yet: run opt_search_kappa_data.py (or --smoke --kappa K)")
if not args.smoke and (args.du is None or args.gu is None):
    parser.error("--du and --gu are required for a calibration run")
if args.n_procs > os.cpu_count() - 2:
    parser.error(f"--n_procs {args.n_procs} leaves fewer than 2 of {os.cpu_count()} cores free")

# ── Inputs, as in calibration_script.py ───────────────────────────────────────
_NO_WRITES = [mock.patch('pandas.DataFrame.to_csv'), mock.patch('matplotlib.pyplot.savefig'),
              mock.patch('matplotlib.figure.Figure.savefig')]
for _p in _NO_WRITES:
    _p.start()
from collate_macro_vars import macro_observations, gdp_dat, calib_date
from network_input_builder import network_input_builder
from abm_funs import duration_to_prob_dict
from model_fun_opt import run_single_opt
print("Building network...", flush=True)
mod_data, net_temp, vacs, occ_ids, occ_shocks_dat = network_input_builder(
    "full_omn", complete=False, delay=args.delay, calib_date=["2001-01-01", "2019-05-01"])
for _p in _NO_WRITES:
    _p.stop()
plt.close('all')

observation = macro_observations.loc[(macro_observations['DATE'] >= calib_date[0]) &
                                     (macro_observations['DATE'] <= calib_date[1])
                                     ].dropna(subset=["UNRATE", "VACRATE"]).reset_index()
vac_dat = observation['VACRATE'].to_numpy()[:len(observation)]
OBS = {"UER": observation["UER"].values, "VACRATE": observation["VACRATE"].values}

_ref = pd.read_csv(CALIB_CSV)
_ref = _ref[_ref['model_cat'] == 'otj_disc'].sort_values('Timestamp', ascending=False)
REF = {k: float(_ref.loc[_ref['Parameter'] == k, 'Value'].iloc[0]) for k in ('d_u', 'gamma_u')}

PARAMS = {'mod_data': mod_data, 'net_temp': net_temp, 'vacs': vacs,
          'time_steps': occ_shocks_dat.shape[1], 'gdp_data': gdp_dat, 'bus_confidence_dat': gdp_dat,
          'app_effort_dat': duration_to_prob_dict, 'vac_data': vac_dat, 'occ_shocks_data': occ_shocks_dat,
          'simple_res': True, 'delay': args.delay, 'emp_apps': 1, 'theta': None, 'dumb_hire': False,
          'steady_state': False, 'mistake_rate': 0.1, 'vac_method': 'exog', 'vac_wage_update': True,
          'gamma_v': np.nan, 'd_v': np.nan,
          # otj_disc
          'otj': True, 'cyc_otj': False, 'cyc_ue': False, 'wage_prefs': True, 'disc': True, 'strict_rw': False,
          **RULES[args.model]}


def harmonise_length(x, y):
    return pd.DataFrame({col: np.interp(np.linspace(0, len(x[col]) - 1, len(y[col])),
                                        np.linspace(0, len(x[col]) - 1, len(x[col])), x[col])
                         for col in x.keys()})


def distance_weighted(x, y):
    """calibration_script.distance_weighted (UER only, exogenous vacancies)."""
    if not isinstance(x, dict):
        return np.inf
    x_ = harmonise_length(x, y)
    return np.sqrt(np.sum((x_["UER"] - y["UER"]) ** 2) / np.var(y["UER"]))


def model(parameter):
    try:
        return run_single_opt(**{**PARAMS, **parameter})
    except Exception as e:   # a failed run is rejected, as in calibration_script.py
        print(f"run failed at {dict(parameter)}: {e}", flush=True)
        return None


os.makedirs(_out(RECAL_DIR), exist_ok=True)

if args.smoke:
    # Full-record run (slower than a calibration run) with diagnostics: applications per unemployed seeker,
    # reservation wage / previous wage, and the path of the 'realised' McCall ratio (seeker-weighted mean over
    # occupations) to check it does not drift
    import opt_search_funs as _osf
    r_path = []
    _orig_update = _osf.McCallRealised.update

    def _logged_update(self, net):
        _orig_update(self, net)
        u = np.array([getattr(o, 'n_u_search', 0) for o in net], dtype=float)
        r = np.array([getattr(o, 'mccall_r', np.nan) for o in net], dtype=float)
        r_path.append(float(np.average(r, weights=u)) if u.sum() > 0 else float(np.nanmean(r)))
    _osf.McCallRealised.update = _logged_update
    t0 = time.time()
    at = dict(zip(('d_u', 'gamma_u'), args.at)) if args.at else REF
    out = run_single_opt(**{**PARAMS, **at, 'simple_res': False})
    grouped, data = out[1], out[3]
    abd = data['apps_by_duration']
    x = {'UER': grouped['UER'].to_numpy()}
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9   # bytes on macOS
    print(f"SMOKE {args.model}: d_u={at['d_u']:.5f} gamma_u={at['gamma_u']:.4f} "
          f"kappa={RULES[args.model].get('opt_search_params', {}).get('kappa')}  "
          f"{(time.time() - t0) / 60:.2f} min  peak memory {rss:.2f} GB", flush=True)
    print(f"  mean UER {np.mean(x['UER']):.4f} (obs {OBS['UER'].mean():.4f})  distance {distance_weighted(x, OBS):.2f}"
          f"  min/max UER {np.min(x['UER']):.4f}/{np.max(x['UER']):.4f}", flush=True)
    print(f"  applications per unemployed seeker {abd['Applications Sent'].sum() / abd['Unemployed Seekers'].sum():.2f}"
          f"  zero-application share {abd['Zero-Application Seekers'].sum() / abd['Unemployed Seekers'].sum():.3f}"
          f"  reservation wage / previous wage {abd['Reservation Wage Ratio'].sum() / max(abd['Reservation Wage Count'].sum(), 1):.3f}",
          flush=True)
    if r_path:
        idx = [i for i in (0, 1, 2, 6, 12, 24, 48, 96, 144, 192, len(r_path) - 1) if i < len(r_path)]
        print("  McCall ratio r (month: value): " + ", ".join(f"{i}: {r_path[i]:.3f}" for i in idx), flush=True)
        q = len(r_path) // 4
        print(f"  r by quarter of the run (mean): " +
              ", ".join(f"{np.mean(r_path[k * q:(k + 1) * q]):.3f}" for k in range(4)), flush=True)
    sys.exit(0)

# ── ABC-SMC ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import pyabc
    from pyabc.visualization import plot_kde_matrix
    mp.set_start_method("fork", force=True)   # workers inherit the network built above

    lo_du, hi_du = args.du
    lo_gu, hi_gu = args.gu
    prior = pyabc.Distribution(d_u=pyabc.RV("uniform", lo_du, hi_du - lo_du),
                               gamma_u=pyabc.RV("uniform", lo_gu, hi_gu - lo_gu))
    db_path = "sqlite:///" + _out(RECAL_DIR, f"{args.model}.db")
    abc = pyabc.ABCSMC(model, prior, distance_weighted, population_size=args.pop_size,
                       sampler=pyabc.sampler.MulticoreEvalParallelSampler(n_procs=args.n_procs))
    if args.continue_calibration:
        abc.load(db_path, pyabc.History(db_path)._find_latest_id())
    else:
        abc.new(db_path, OBS)
    print(f"Calibrating {args.model}: d_u ~ U({lo_du}, {hi_du}), gamma_u ~ U({lo_gu}, {hi_gu}), "
          f"{args.pop_size} particles, up to {args.max_pops} generations, {args.n_procs} processes", flush=True)
    t0 = time.time()
    history = abc.run(minimum_epsilon=args.min_eps, max_nr_populations=args.max_pops,
                      max_total_nr_simulations=args.max_sims)

    df, w = history.get_distribution(t=history.max_t)
    est = {k: float(np.sum(df[k] * w)) for k in ('d_u', 'gamma_u')}
    sd = {k: float(np.sqrt(np.sum(w * (df[k] - est[k]) ** 2))) for k in est}
    pops = history.get_all_populations()
    summary = {'model': args.model, 'd_u': est['d_u'], 'd_u_sd': sd['d_u'], 'gamma_u': est['gamma_u'],
               'gamma_u_sd': sd['gamma_u'], 'prior_d_u': [lo_du, hi_du], 'prior_gamma_u': [lo_gu, hi_gu],
               'generations': int(history.max_t + 1), 'final_epsilon': float(pops['epsilon'].iloc[-1]),
               'simulations': int(history.total_nr_simulations), 'hours': (time.time() - t0) / 3600,
               'reference_otj_disc': REF, 'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    with open(_out(RECAL_DIR, f"{args.model}_estimate.json"), 'w') as f:
        json.dump(summary, f, indent=1)
    csv_path = _out(RECAL_DIR, "recalibrated_params.csv")
    new = not os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["Parameter", "Value", "SD", "model_cat", "Timestamp"])
        for k in est:
            wr.writerow([k, est[k], sd[k], args.model, summary['timestamp']])
    print(json.dumps(summary, indent=1), flush=True)

    # Plots as in calibration_script.py
    base = _out(RECAL_DIR, f"calibration_{args.model}")
    plot_kde_matrix(df, w, limits={"d_u": (lo_du, hi_du), "gamma_u": (lo_gu, hi_gu)}, refval=est,
                    names={"d_u": r"$\delta_u$", "gamma_u": r"$\gamma_u$"})
    plt.savefig(f"{base}_kde_matrix.png", bbox_inches='tight', pad_inches=0.5)
    plt.close('all')
    fig, ax = plt.subplots(figsize=(8, 4))
    stats = history.get_weighted_sum_stats_for_model(m=0, t=history.max_t)[1]
    for s in stats[:15]:
        ax.plot(observation['DATE'], harmonise_length(s, OBS)["UER"], color="green", alpha=0.5)
    ax.plot(observation['DATE'], OBS['UER'], color="black", linewidth=1.5)
    ax.set_ylabel("UER")
    ax.set_title(f"Accepted runs, final generation: {args.model}")
    plt.savefig(f"{base}_sim_results.png", bbox_inches='tight', pad_inches=0.5)
    plt.close('all')
