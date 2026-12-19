"""
opt_search_paper_ltu_figure.py  (2026-12-07)

The paper's LTU-policy figure (fig_cross_model_combined_jfr: Δ mean UE duration and % Δ job-finding rate by worker
type, Δ aggregate LTUER over time, Δ LTUER by occupation) for the search rules of opt_search_policy_scenarios.py, from
their LTU runs in opt_search_benchmark/policy_scenarios_stock_all/ltu/ (10 runs per arm). No new simulations.

The figure code is the paper's own: ltu_cross_model_hirefix._figure_source() (entry_policy_exercise.py Section 5B)
with the edits of the script that made fig_cross_model_combined_jfr (rebuilt 2026-12-07 from the session log of
2026-11-04: % Δ job-finding-rate panel, 2x2 layout). Here, in addition: the models are the search rules, the bars are
narrower and the legend has 3 columns (six models instead of three), and the output folder is separate.

MODE=paper  reproduces the paper's figure from the paper's caches (entry_policy_hirefix/ltu_bias_7pct_flagfix/) into
            OUT_DIR, as a check that this script draws what the paper shows.
MODE=rules  (default) the search rules -> policy_scenarios_stock_all/ltu/figures/fig_cross_model_combined_jfr_rules.png

Every file write outside OUT_DIR is blocked (audit hook), since the setup code executed here has writes of its own.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_paper_ltu_figure.py
    MODE=paper OUT_DIR=<scratch dir> ~/.venvs/transition_abm/bin/python opt_search_paper_ltu_figure.py
"""
import os
import sys

CR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CR)
sys.path.insert(0, CR)
BENCH = os.path.join(CR, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/")
LTU_DIR = os.path.join(BENCH, "policy_scenarios_stock_all/ltu/")
MODE = os.environ.get('MODE', 'rules')
assert MODE in ('paper', 'rules')
OUT_DIR = os.path.abspath(os.environ.get('OUT_DIR', os.path.join(LTU_DIR, "figures")))
if MODE == 'rules':
    assert OUT_DIR.startswith(os.path.abspath(BENCH)), OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)


def _guard(event, args):
    """Block writes outside OUT_DIR (temp files and bytecode caches are let through)."""
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    path, mode = os.fsdecode(args[0]), args[1] if len(args) > 1 else 'r'
    flags = args[2] if len(args) > 2 else 0
    writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
        isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
    if not writing:
        return
    p = os.path.abspath(path)
    if p.startswith(OUT_DIR) or '__pycache__' in p or p.startswith(('/private/tmp', '/tmp', '/var/folders')) \
            or '.matplotlib' in p or '/.cache/' in p:
        return
    raise PermissionError(f"[guard] write blocked: {p}")


sys.addaudithook(_guard)

import pandas as _pd   # noqa: E402
_orig_to_csv = _pd.DataFrame.to_csv


def _to_csv(self, path_or_buf=None, *a, **k):
    """The setup code's own CSV writes (e.g. collate_macro_vars) are skipped, not failed."""
    if isinstance(path_or_buf, (str, os.PathLike)) and not os.path.abspath(path_or_buf).startswith(OUT_DIR):
        return None
    return _orig_to_csv(self, path_or_buf, *a, **k)


_pd.DataFrame.to_csv = _to_csv

import matplotlib.figure as _mfig   # noqa: E402
_orig_savefig = _mfig.Figure.savefig


def _savefig(self, fname, *a, **k):
    """Figures the setup code saves elsewhere (including the Overleaf/Dropbox folder) are skipped, not failed."""
    if isinstance(fname, (str, os.PathLike)) and not os.path.abspath(fname).startswith(OUT_DIR):
        return None
    return _orig_savefig(self, fname, *a, **k)


_mfig.Figure.savefig = _savefig

import ltu_cross_model_hirefix as m   # noqa: E402

RULES = ['paper', 'sticky', 'bayes_month', 'mccall30_stock', 'mccall_all_stock', 'planner_fwd_stock']
DISPLAY = {'paper': 'CPS Schedule (Paper Model)', 'sticky': 'Sticky Beliefs', 'bayes_month': 'Bayesian Beliefs',
           'mccall30_stock': 'McCall (30 Vacancies)', 'mccall_all_stock': 'McCall (All Vacancies)',
           'planner_fwd_stock': 'Forward-Looking Planner'}
COLORS = {'paper': '#4D4D4D', 'sticky': '#08306B', 'bayes_month': '#4292C6', 'mccall30_stock': '#C2A5CF',
          'mccall_all_stock': '#F1B6DA', 'planner_fwd_stock': '#FDAE6B'}


def _sub(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


# ── the edits that made fig_cross_model_combined_jfr (rebuilt from the 2026-11-04 session log) ──
_HELPER = '''
def _jfr_by_type(tr, grp):
    """Per-sim mean monthly job-finding rate (%) of LTU and non-LTU unemployed: UE hires in month t / the unemployed who
    could be hired in month t. Stocks are counted at the end of each month (after hiring and the duration update);
    entrants join at the start of a month and can be hired in it; workers separated in a month only search the next.
    So LTU = LTU stock (t-1), exactly the workers the LTU flag applied to in hiring, and non-LTU = non-LTU stock (t-1)
    + entrants (t) (grouped's Entry_Level_Hires)."""
    _ue = tr[tr['TransitionType'] == 'UE']
    _h = (_ue.assign(ltu=_ue['LongtermUnemp'] == True)
             .groupby(['sim_id', 'Time Step', 'ltu']).size()
             .unstack('ltu', fill_value=0).reindex(columns=[False, True], fill_value=0))
    _g = grp[grp['DATE'].notna()].groupby(['sim_id', 'Time Step'])[['Unemployment', 'LT Unemployed Persons',
                                                                    'Entry_Level_Hires']].sum()
    _s = _g[['Unemployment', 'LT Unemployed Persons']].groupby(level='sim_id').shift(1)
    _s['entrants'] = _g['Entry_Level_Hires']
    _m = _s.dropna().join(_h, how='left').fillna(0)
    return pd.DataFrame({
        'ltu':     _m[True] / _m['LT Unemployed Persons'].clip(lower=1) * 100,
        'non_ltu': _m[False] / (_m['Unemployment'] - _m['LT Unemployed Persons'] + _m['entrants']).clip(lower=1) * 100,
    }).groupby('sim_id').mean()

'''
_COMPUTE = '''    # % change in the mean monthly job-finding rate by worker type (delta-method SE; the two arms are independent)
    _jf_bl = _jfr_by_type(_tr_bl, _grp_bl)
    _jf_po = _jfr_by_type(_tr_po, _grp_po)
    _jf = {}
    for _k in ('ltu', 'non_ltu'):
        _b, _p = _jf_bl[_k].mean(), _jf_po[_k].mean()
        _jf[f'pct_jfr_{_k}'] = (_p / _b - 1) * 100
        _jf[f'se_pct_jfr_{_k}'] = (_p / _b) * np.sqrt((_jf_po[_k].sem() / _p)**2 + (_jf_bl[_k].sem() / _b)**2) * 100
        print(f"  [{_mc}] {_k} monthly JFR: baseline {_b:.2f}%, LTU bias {_p:.2f}%, "
              f"change {_jf[f'pct_jfr_{_k}']:+.1f}% (SE {_jf[f'se_pct_jfr_{_k}']:.1f})")

    _cm_te[_mc] = {
        **_jf,
'''
_PANEL = '''# ── Panel C: % change in monthly job-finding rate by worker type ─────────────
_jf_keys_val = ['pct_jfr_ltu', 'pct_jfr_non_ltu']
_jf_keys_se  = ['se_pct_jfr_ltu', 'se_pct_jfr_non_ltu']
for _mi, _mc in enumerate(_wr_models):
    ax_JF.bar(_dur_grp_x + _dur_offsets[_mi], [_cm_te[_mc][_k] for _k in _jf_keys_val], _bw,
              color=MODEL_COLORS_BY_ID.get(_mc, '#aaaaaa'), alpha=0.85, edgecolor='white', linewidth=0.3,
              yerr=[1.96 * _cm_te[_mc][_k] for _k in _jf_keys_se],
              error_kw=dict(ecolor='black', elinewidth=1.2, capsize=4, capthick=1.2))
ax_JF.axhline(0, color='black', linewidth=0.8)
ax_JF.set_xticks(_dur_grp_x)
ax_JF.set_xticklabels(_dur_groups)
ax_JF.set_ylabel("% Δ Monthly Job-Finding Rate")
ax_JF.set_title("% Δ Job-Finding Rate\\nby Worker Type", fontweight='normal')
ax_JF.grid(axis='y', alpha=0.3)

# ── Panel D: occupational heterogeneity scatter (SOC broad) ───────────────────
'''

src = m._figure_source()
_specs = "_CM_SPECS_NO_CYC = {k: v for k, v in _CM_SPECS.items() if 'cyclical_e' not in k}\n"
if MODE == 'paper':
    order = ['otj_nonbehav', 'otj_disc_no_rw', 'otj_disc']
    src = _sub(src, _specs, _specs + "_CM_SPECS_NO_CYC = {k: _CM_SPECS_NO_CYC[k] for k in %r}\n" % order)
else:
    # the six search rules, read from the policy runs; display names and colours as in the summary
    src = _sub(src, _specs, _specs + "_CM_SPECS_NO_CYC = {k: None for k in %r}\n_CM_DISPLAY.update(%r)\n"
               "MODEL_COLORS_BY_ID = {**MODEL_COLORS_BY_ID, **%r}\n" % (RULES, DISPLAY, COLORS))
    src = _sub(src, m._LOADER_SRC.split("def _load_cm_model(mc):")[1],
               "\n    with open(os.path.join(%r, f'{mc}_baseline.pkl'), 'rb') as _f:\n"
               "        _bl = pickle.load(_f)[f'{mc}_baseline']\n"
               "    with open(os.path.join(%r, f'{mc}_ltu_bias.pkl'), 'rb') as _f:\n"
               "        _po = pickle.load(_f)[f'{mc}_ltu_bias']\n"
               "    return _bl, _po\n" % (LTU_DIR, LTU_DIR))
    src = _sub(src, "_bw        = 0.22", "_bw        = 0.13")
    src = _sub(src, "add_shared_legend(fig_cb, _cb_legend_colors, ncol=len(_CM_SPECS_NO_CYC))",
               "add_shared_legend(fig_cb, _cb_legend_colors, ncol=3)")
src = _sub(src, "# Pre-collect all treatment-effect metrics\n", _HELPER + "# Pre-collect all treatment-effect metrics\n")
src = _sub(src, "    _cm_te[_mc] = {\n", _COMPUTE)
src = _sub(src,
           "_gs_cb = _GS_CB(2, 2, figure=fig_cb, hspace=0.45, wspace=0.33)\n"
           "ax_C  = fig_cb.add_subplot(_gs_cb[0, :])   # Δ LTUER ts\n"
           "ax_GF = fig_cb.add_subplot(_gs_cb[1, 0])   # Δ UE duration bar\n"
           "ax_I  = fig_cb.add_subplot(_gs_cb[1, 1])   # occ scatter\n",
           "_gs_cb = _GS_CB(2, 2, figure=fig_cb, hspace=0.6, wspace=0.4)\n"
           "ax_GF = fig_cb.add_subplot(_gs_cb[0, 0])   # Δ UE duration bar\n"
           "ax_JF = fig_cb.add_subplot(_gs_cb[0, 1])   # % Δ job-finding rate bar\n"
           "ax_C  = fig_cb.add_subplot(_gs_cb[1, 0])   # Δ LTUER ts\n"
           "ax_I  = fig_cb.add_subplot(_gs_cb[1, 1])   # occ scatter\n")
src = _sub(src, "_dur_groups   = ['LTU Workers', 'Non-LTU Workers']", "_dur_groups   = ['LTU\\nWorkers', 'Non-LTU\\nWorkers']")
src = _sub(src, 'ax_GF.set_title("Δ Mean UE Duration by Worker Type",', 'ax_GF.set_title("Δ Mean UE Duration\\nby Worker Type",')
src = _sub(src, "# ── Panel D: occupational heterogeneity scatter (SOC broad) ───────────────────\n", _PANEL)
src = _sub(src, '_fname_cb = "fig_cross_model_combined.png"',
           '_fname_cb = "fig_cross_model_combined_jfr%s.png"' % ('' if MODE == 'paper' else '_rules'))
# figures go to OUT_DIR, not the paper's cache folder
src = src.replace("save_plot_standard(fig_cb, os.path.join(HIREFIX_DIR, _fname_cb",
                  "save_plot_standard(fig_cb, os.path.join(%r, _fname_cb" % OUT_DIR)

m.HIREFIX_DIR = os.path.join(CR, "output/calib_final/full_omn/exog_vac/figures/covid_oos/entry_policy_hirefix/"
                                 "ltu_bias_7pct_flagfix/")
print(f"=== fig_cross_model_combined_jfr, MODE={MODE} -> {OUT_DIR} ===", flush=True)
fig_ns = {'__file__': m.EPE_PATH, '__name__': '__main__', 'HIREFIX_DIR': m.HIREFIX_DIR,
          'HIREFIX_MODELS': m.HIREFIX_MODELS, '_ltu_pkl': m._ltu_pkl, '_topup_pkl': m._topup_pkl,
          '_baseline_pkl': m._baseline_pkl}
exec(compile(src, m.EPE_PATH, 'exec'), fig_ns)
print(f"Done. Output in {OUT_DIR}")
