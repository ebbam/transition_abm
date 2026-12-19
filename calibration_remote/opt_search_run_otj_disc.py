"""
opt_search_run_otj_disc.py

Reruns the optimizing-search benchmark on the otj_disc reference model (Behavioural w.o. Cyc. OTJ w. RW) with
5 runs per scenario, plus the single-run McCall diagnostics, at most MAX_PARALLEL simulations at a time (so the
machine stays usable). Level-matched scenarios start once the CPS-schedule ('empirical') cache exists.

Writes only inside opt_search_benchmark/overnight_N5_otj_disc/ (via opt_search_benchmark.py and
opt_search_mccall_diag.py); logs in overnight_N5_otj_disc/logs/.

From calibration_remote/:
    nohup caffeinate -i ~/.venvs/transition_abm/bin/python opt_search_run_otj_disc.py &
"""
import os
import sys
import json
import glob
import time
import subprocess

MAX_PARALLEL = 5
ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
RUN_DIR = os.path.join(ROOT, "output/calib_final/full_omn/exog_vac/figures/covid_oos/"
                             "opt_search_benchmark/overnight_N5_otj_disc/")
LOG_DIR = os.path.join(RUN_DIR, "logs/")
os.makedirs(LOG_DIR, exist_ok=True)
ENV = {**os.environ, 'OPT_REF_MODEL': 'otj_disc', 'OPT_N_SIMS': '5', 'PYTHONUNBUFFERED': '1'}


def bench(scenarios, needs_empirical=False):
    name = scenarios.split(',')[-1]
    return {'name': name, 'needs_empirical': needs_empirical,
            'cmd': [PY, 'opt_search_benchmark.py'],
            'env': {**ENV, 'OPT_SCENARIOS': scenarios, 'OPT_OUT_SUBDIR': f"part_{name}"}}


# McCall diagnostics: b = 0, all reachable vacancies, raw network weights, cost near the level-matched value
DIAG_BASE = {"p_bar": 0.2, "beta0": 1.0, "use_res_wage": True, "mccall_b": 0.0, "mccall_beta": 0.996,
             "full_offer_set": True, "rank_weight": "raw", "kappa": 0.00015}


def diag(label, prm=None, top=None):
    ov = {"u_search_rule": "mccall", "opt_search_params": {**DIAG_BASE, **(prm or {})}, **(top or {})}
    return {'name': f"diag_{label}", 'needs_empirical': False,
            'cmd': [PY, 'opt_search_mccall_diag.py', label, json.dumps(ov), '1'], 'env': ENV}


JOBS = [
    bench('planner_limited'),                      # slowest (about 8 min per run): first
    bench('empirical'),                            # sets the application target for level matching
    bench('sticky'),
    bench('planner_match'),
    bench('planner_surplus'),
    bench('empirical,mccall_b0_raw_lm', True),
    bench('empirical,nb_rational_full_raw_lm', True),
    bench('empirical,nb_fixed_lm', True),
    bench('empirical,nb_rational_lm', True),
    bench('bayes_month'),
    diag('beta098', {"mccall_beta": 0.98}),
    diag('delta005', {"mccall_delta_override": 0.05}),
    diag('compress05', {"mccall_offer_compress": 0.5}),
    diag('nodrift', top={"vac_wage_update": False}),
    diag('fixedp', {"mccall_fixed_p": True, "kappa": 0.0012}),
    diag('sample', {"full_offer_set": False}),
    diag('sample_beta098', {"full_offer_set": False, "mccall_beta": 0.98}),
    diag('fixedR10', {"mccall_fixed_ratio": 1.0}),
    diag('fixedR12', {"mccall_fixed_ratio": 1.2}),
    diag('below_sample', {"mccall_soft": True, "full_offer_set": False}),
    diag('below_all', {"mccall_soft": True}),
    diag('percentile', {"rank_weight": "percentile", "kappa": 0.0042}),
    diag('b04', {"mccall_b": 0.4}),
]


def empirical_ready():
    return bool(glob.glob(os.path.join(RUN_DIR, "empirical_????????_N5.pkl")))


pending, running, done = list(JOBS), [], []
t0 = time.time()
while pending or running:
    for j in list(running):
        if j['proc'].poll() is not None:
            running.remove(j)
            done.append(j)
            print(f"{(time.time() - t0) / 60:6.1f} min  done  {j['name']} (exit {j['proc'].returncode})", flush=True)
    while len(running) < MAX_PARALLEL:
        nxt = next((j for j in pending if not j['needs_empirical'] or empirical_ready()), None)
        if nxt is None:
            break
        pending.remove(nxt)
        nxt['log'] = open(os.path.join(LOG_DIR, f"{nxt['name']}.log"), 'w')
        nxt['proc'] = subprocess.Popen(nxt['cmd'], cwd=ROOT, env=nxt['env'], stdout=nxt['log'],
                                       stderr=subprocess.STDOUT)
        running.append(nxt)
        print(f"{(time.time() - t0) / 60:6.1f} min  start {nxt['name']}", flush=True)
    time.sleep(15)
print(f"ALL DONE in {(time.time() - t0) / 60:.1f} min; failed: "
      f"{[j['name'] for j in done if j['proc'].returncode != 0]}", flush=True)
