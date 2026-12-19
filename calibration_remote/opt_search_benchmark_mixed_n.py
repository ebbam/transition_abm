"""
opt_search_benchmark_mixed_n.py  (2026-12-07)

Re-plots the N25 otj_disc benchmark (paper model + stock-offer McCall-30 / McCall-all / planner) together with the
sticky and Bayesian rules taken from their existing 5-run caches (overnight_N5_otj_disc/, same settings: paper
d_u / gamma_u, kappa 0.015, otj_disc reference). Nothing is simulated: the script stops if any cache is missing.
Labels of the two N5 rules say "(5 runs)"; their bands are wider for that reason.

Runs opt_search_benchmark.py's own code with only _cache_path redirected for those two rules and the output folder
set to overnight_N25_otj_disc/variants_stock_all/. Caches are only read.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_benchmark_mixed_n.py
"""
import os
os.environ.update({'OPT_REF_MODEL': 'otj_disc', 'OPT_N_SIMS': '25', 'OPT_OUT_SUBDIR': 'variants_stock_all',
                   'OPT_SCENARIOS': 'empirical,sticky,bayes_month,mccall30_stock,mccall_all_stock,planner_fwd_stock'})
os.environ.pop('OPT_CACHE_TAG', None)
os.environ.pop('OPT_FORCE_RERUN', None)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, 'opt_search_benchmark.py')
N5 = {'sticky': 'sticky_b862bdaf_N5.pkl', 'bayes_month': 'bayes_month_b8f4ec6e_N5.pkl'}

src = open(SRC).read()
anchor = "def _cache_path(name, overrides):"
assert src.count(anchor) == 1
patch = '''
_N5_FILES = %r
_orig_cache_path = _cache_path
def _cache_path(name, overrides):
    p = _orig_cache_path(name, overrides)
    if name in _N5_FILES:
        # same hash key as the N5 file (same overrides), else stop
        assert os.path.basename(p).replace('_N25.pkl', '_N5.pkl') == _N5_FILES[name], (p, _N5_FILES[name])
        p = os.path.join(OUTPUT_PATH, 'overnight_N5_otj_disc', _N5_FILES[name])
    assert os.path.exists(p), f"cache missing, would simulate: {p}"
    return p
SCENARIO_LABELS['sticky'] = SCENARIO_LABELS['sticky'] + ' (5 runs)'
SCENARIO_LABELS['bayes_month'] = SCENARIO_LABELS['bayes_month'] + ' (5 runs)'
''' % N5
# insert right after the original function (before the next top-level def)
i = src.index(anchor)
j = src.index("\ndef ", i + len(anchor))
src = src[:j] + "\n" + patch + src[j:]
# the loop must never simulate
assert "results[name] = run_scenario(name, overrides)" in src
src = src.replace("results[name] = run_scenario(name, overrides)",
                  "raise RuntimeError(f'would simulate {name}; refusing')")
exec(compile(src, SRC, 'exec'), {'__name__': '__main__', '__file__': SRC})
