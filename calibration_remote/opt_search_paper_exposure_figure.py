"""
opt_search_paper_exposure_figure.py  (2026-12-07)

The paper's AI-exposure shock figure (fig_exposure_shock_otj_disc_summary_delta_paper: shock - no shock in the
unemployment rate, wage ratio and wage level of top-quartile-exposure occupations and the rest, and the cumulative
earnings of new entrants) for each search rule of opt_search_policy_scenarios.py, from their Eloundou runs in
opt_search_benchmark/policy_scenarios_stock_all/eloundou_v2_shock/ (10 warm starts). No new simulations.

The figure code is the paper's own: exposure_entry_policy_exercise.py's setup (Sections 1-3) and the function
definitions and constants of its later sections, taken from its source unchanged; the data loops of those sections
are not run. _shock_exposure_delta_figure(rule, paper=True) is then called with CM_SHOCK_RESULTS / CM_SHOCK_WAGE_AGE
filled from the rule's shock_results_<rule>.pkl.

MODE=paper  draws otj_disc from the paper's own caches (exposure_entry_policy/eloundou_v2_shock_scenarios/, 5 + 5
            top-up warm starts) into OUT_DIR, as a check that this script draws what the paper shows.
MODE=rules  (default) one figure per rule -> policy_scenarios_stock_all/eloundou_v2_shock/figures/
            fig_exposure_shock_<rule>_summary_delta_paper.png
MODE=combined  one figure, all rules overlaid in their summary colours, in the paper figure's layout and style: panels
            A-C top-quartile-exposure occupations only (the paper figure also shows the rest; with six rules that would
            be twelve lines), panel D all entrants -> fig_exposure_shock_rules_summary_delta_paper.png

Writes outside OUT_DIR are skipped (CSV and figure saves of the setup code, including one to the Overleaf/Dropbox
folder) or blocked (any other file write, audit hook).

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_paper_exposure_figure.py
"""
import ast
import os
import pickle
import sys

CR = os.path.dirname(os.path.abspath(__file__))
os.chdir(CR)
sys.path.insert(0, CR)
os.environ.setdefault('EXPOSURE_EXERCISE', 'shock')
assert os.environ['EXPOSURE_EXERCISE'] == 'shock'
BENCH = os.path.join(CR, "output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/")
ELO_DIR = os.path.join(BENCH, "policy_scenarios_stock_all/eloundou_v2_shock/")
PAPER_DIR = os.path.join(CR, "output/calib_final/full_omn/exog_vac/figures/covid_oos/exposure_entry_policy/"
                             "eloundou_v2_shock_scenarios/")
MODE = os.environ.get('MODE', 'rules')
assert MODE in ('paper', 'rules', 'combined')
OUT_DIR = os.path.abspath(os.environ.get('OUT_DIR', os.path.join(ELO_DIR, "figures")))
if MODE in ('rules', 'combined'):
    assert OUT_DIR.startswith(os.path.abspath(BENCH)), OUT_DIR
os.makedirs(OUT_DIR, exist_ok=True)
RULES = ['paper', 'sticky', 'bayes_month', 'mccall30_stock', 'mccall_all_stock', 'planner_fwd_stock']


def _guard(event, args):
    if event != 'open' or not args or not isinstance(args[0], (str, bytes, os.PathLike)):
        return
    mode = args[1] if len(args) > 1 else 'r'
    flags = args[2] if len(args) > 2 else 0
    if not ((isinstance(mode, str) and any(c in mode for c in 'wax+')) or (
            isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))):
        return
    p = os.path.abspath(os.fsdecode(args[0]))
    if p.startswith(OUT_DIR) or '__pycache__' in p or p.startswith(('/private/tmp', '/tmp', '/var/folders')) \
            or '.matplotlib' in p or '/.cache/' in p:
        return
    raise PermissionError(f"[guard] write blocked: {p}")


sys.addaudithook(_guard)

import pandas as _pd                 # noqa: E402
import matplotlib                    # noqa: E402
matplotlib.use('Agg')
import matplotlib.figure as _mfig    # noqa: E402
_orig_to_csv, _orig_savefig = _pd.DataFrame.to_csv, _mfig.Figure.savefig


def _outside(p):
    return isinstance(p, (str, os.PathLike)) and not os.path.abspath(p).startswith(OUT_DIR)


_pd.DataFrame.to_csv = lambda self, p=None, *a, **k: None if _outside(p) else _orig_to_csv(self, p, *a, **k)
_mfig.Figure.savefig = lambda self, f, *a, **k: None if _outside(f) else _orig_savefig(self, f, *a, **k)

PATH = os.path.join(CR, "exposure_entry_policy_exercise.py")
SRC = open(PATH).read()
_cut = SRC.index('print("\\n=== Section 4: Warm-start runs ===")')
setup_src = SRC[:_cut]

# from the rest: every function definition, plus the constants those functions and the figure read (in source order)
CONSTS = {'ALL_OCC_IDS', 'COHORT_WINDOW_MONTHS', 'LAST_SNAPSHOT_TIME_STEP', 'MAX_FOLLOWUP_YEARS',
          'LE_DISPLAY_MIN_YEAR', '_le_tick_step', 'SUMMARY_MODEL', 'SUMMARY_POLICY_COLOR', '_SUMMARY_SCENARIOS',
          'SUMMARY_LW', 'SUMMARY_LW_MULTI', 'SUMMARY_MS', 'EXPOSURE_REST_COLOR', 'ENTRY_COHORT_COLOR',
          'VALIDATION_LATE_START'}
rest = ast.parse(SRC[_cut:])
keep = []
for node in rest.body:
    if isinstance(node, ast.FunctionDef):
        keep.append(node)
    elif isinstance(node, ast.Assign):
        names = set()
        for t in node.targets:
            names |= {n.id for n in ast.walk(t) if isinstance(n, ast.Name)}
        if names & CONSTS:
            keep.append(node)
defs_src = "\n\n".join(ast.get_source_segment(SRC[_cut:], n) for n in keep)

ns = {'__file__': PATH, '__name__': 'paper_exposure_figure'}
print("=== exposure_entry_policy_exercise.py setup (Sections 1-3) ===", flush=True)
exec(compile(setup_src, PATH, 'exec'), ns)
exec(compile(defs_src, PATH, 'exec'), ns)
ns['SOURCE_OUTPUT_PATH'] = OUT_DIR            # the figure function saves here
ns['plt'].show = lambda *a, **k: None

CM_RES, CM_WA = {}, {}
if MODE == 'paper':
    mc = 'otj_disc'
    with open(os.path.join(PAPER_DIR, f"shock_results_{mc}.pkl"), 'rb') as f:
        r, w = pickle.load(f)
    with open(os.path.join(PAPER_DIR, f"shock_results_{mc}_topup.pkl"), 'rb') as f:
        rt, wt = pickle.load(f)
    CM_RES[mc], CM_WA[mc] = ns['_concat_shock_results'](r, rt), ns['_concat_wage_age_results'](w, wt)
    todo = [mc]
else:
    for rule in RULES:
        with open(os.path.join(ELO_DIR, f"shock_results_{rule}.pkl"), 'rb') as f:
            CM_RES[rule], CM_WA[rule] = pickle.load(f)
    todo = RULES   # rules and combined
ns['CM_SHOCK_RESULTS'], ns['CM_SHOCK_WAGE_AGE'] = CM_RES, CM_WA
LABELS = {'paper': 'CPS Schedule (Paper Model)', 'sticky': 'Sticky Beliefs', 'bayes_month': 'Bayesian Beliefs',
          'mccall30_stock': 'McCall (30 Vacancies)', 'mccall_all_stock': 'McCall (All Vacancies)',
          'planner_fwd_stock': 'Forward-Looking Planner'}
COLORS = {'paper': '#4D4D4D', 'sticky': '#08306B', 'bayes_month': '#4292C6', 'mccall30_stock': '#C2A5CF',
          'mccall_all_stock': '#F1B6DA', 'planner_fwd_stock': '#FDAE6B'}


def _combined_figure():
    """The paper figure's panels and style (_shock_exposure_delta_figure, paper=True), one line per rule."""
    plt, np_ = ns['plt'], ns['np']
    fig, axes = plt.subplots(2, 2, figsize=(ns['TEXTWIDTH'], ns['ROW_HEIGHT'] * 2))
    ts_axes, ax_le = list(axes.flat[:3]), axes.flat[3]
    zero_kw = dict(color='black', linewidth=0.8, linestyle='--', alpha=0.6)
    ts_panels = [(ns['_uer_ts'], 100, "Δ UER (pp)", "Δ Unemployment Rate\nTop-Quartile Exposure"),
                 (ns['_economy_wage_ratio_ts'], 1, "Δ Wage Ratio", "Δ Wage Ratio\nTop-Quartile Exposure"),
                 (ns['_economy_wage_level_ts'], 1, "Δ Wage ($)", "Δ Wage Level\nTop-Quartile Exposure")]
    for ax, (ts_fn, scale, ylab, title) in zip(ts_axes, ts_panels):
        for mc in RULES:
            ts = ns['_cm_delta_ts'](mc, ts_fn, occ_ids=ns['HIGH_EXPOSURE_IDS'])
            x, v, e = ts['Time Step'] / 12, ts['mean'] * scale, ts['sem'] * scale
            ax.plot(x, v, color=COLORS[mc], linewidth=1.0)
            ax.fill_between(x, v - 1.96 * e, v + 1.96 * e, alpha=0.12, color=COLORS[mc])
        ax.axhline(0, **zero_kw)
        ax.set_ylabel(ylab)
        ax.set_xlabel("Years since shock onset")
        ax.set_title(title, fontweight='normal')
        ax.grid(alpha=0.3)
    for mc in RULES:
        ts = ns['_cm_lifetime_earnings_delta_ts'](mc, 'cum_dollars')
        ts = ts[ts['years_since_entry'] >= ns['LE_DISPLAY_MIN_YEAR']]
        ax_le.plot(ts['years_since_entry'], ts['mean'], color=COLORS[mc], linewidth=1.0, marker='o',
                   markersize=ns['SUMMARY_MS'])
        ax_le.fill_between(ts['years_since_entry'], ts['mean'] - 1.96 * ts['sem'], ts['mean'] + 1.96 * ts['sem'],
                           alpha=0.12, color=COLORS[mc])
    ax_le.axhline(0, **zero_kw)
    ax_le.set_ylabel("Δ Cumulative Earnings ($)")
    ax_le.set_xlabel("Years since entry")
    ax_le.set_title("Δ Cumulative Earnings\nof New Entrants", fontweight='normal')
    ax_le.set_xticks(range(ns['LE_DISPLAY_MIN_YEAR'], ns['MAX_FOLLOWUP_YEARS'] + 1, ns['_le_tick_step']))
    ax_le.grid(alpha=0.3)
    fig.suptitle("Labor Demand Shock: LLM-Exposed Occupations", fontweight='bold')
    plt.tight_layout()
    ns['add_suptitle_spacing'](fig)
    ns['add_shared_legend'](fig, {LABELS[mc]: COLORS[mc] for mc in RULES}, ncol=3)
    fname = "fig_exposure_shock_rules_summary_delta_paper.png"
    for ext in ('.png', '.pdf'):
        ns['save_plot_standard'](fig, os.path.join(OUT_DIR, fname.replace('.png', ext)),
                                 aspect_ratio=(ns['ROW_HEIGHT'] * 2) / ns['TEXTWIDTH'])
    print(f"Saved: {fname} (PNG + PDF)")


if MODE == 'combined':
    _combined_figure()
else:
    for mc in todo:
        print(f"--- {mc}: {CM_RES[mc][ns['BASE_SCEN']][1]['sim_id'].nunique()} warm starts", flush=True)
        ns['_shock_exposure_delta_figure'](mc, paper=True)
print(f"Done. Output in {OUT_DIR}")
