"""
opt_search_eloundou_diag.py  (2026-12-07)

Diagnostic for the Eloundou (v2, shock vs no shock) gap: the paper model's entry-level UER rises ~2.9 pp under the
shock, the stock-offer McCall / planner variants only ~0.4-0.55 pp (policy_scenarios_stock/). Candidate cause:
gamma_u, which scales separations when an occupation employs more than its target demand
(abm_funs separate_workers, sep_prob_base: d_u + (1 - d_u) gamma_u max(0, emp - target x shock) / (emp + 1)) -- the
variants' ABC put it at 0.05-0.08 against the paper's 0.53.

Swap gamma_u, keeping each rule's own d_u (and everything else):
  paper_gamma_mccall30    paper rule, gamma_u = mccall30_stock's
  mccall30_stock_gamma_paper   mccall30_stock rule, gamma_u = the paper's
If gamma_u drives the gap, the first falls towards the variants and the second rises towards the paper.

Runs opt_search_policy_scenarios' own Eloundou job (same setup, warm start, shock construction) with these two
extra rules; 5 warm starts each (N_WS_SIMS). Writes ONLY to opt_search_benchmark/policy_scenarios_stock_diag/.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_eloundou_diag.py
"""
import os
os.environ.setdefault('POLICY_OUT_SUBDIR', 'policy_scenarios_stock_diag')
os.environ.setdefault('POLICY_RECAL_SUBDIR', 'recalibration_otj_disc_stock')
os.environ.setdefault('POLICY_RULES', 'paper,mccall30_stock')
os.environ.setdefault('POLICY_EXERCISES', 'eloundou')
os.environ.setdefault('N_WS_SIMS', '5')
import multiprocessing as mp
from copy import deepcopy

import opt_search_policy_scenarios as ps

assert ps.OUT_DIR.rstrip('/').endswith('policy_scenarios_stock_diag'), ps.OUT_DIR
G_PAPER = ps.RULES['paper']['gamma_u']
G_MC30 = ps.RULES['mccall30_stock']['gamma_u']
ps.RULES['paper_gamma_mccall30'] = {**deepcopy(ps.RULES['paper']), 'gamma_u': G_MC30}
ps.RULES['mccall30_stock_gamma_paper'] = {**deepcopy(ps.RULES['mccall30_stock']), 'gamma_u': G_PAPER}
DIAG = ['paper_gamma_mccall30', 'mccall30_stock_gamma_paper']
ps.LABELS.update({'paper_gamma_mccall30': f'Paper Model, gamma_u = {G_MC30:.3f}',
                  'mccall30_stock_gamma_paper': f'McCall (30), Stock Offers, gamma_u = {G_PAPER:.3f}'})
ps.COLORS.update({'paper_gamma_mccall30': '#A6A6A6', 'mccall30_stock_gamma_paper': '#40004B'})
# only the two swapped rules are run here; the unswapped references are the N10 runs in policy_scenarios_stock/
for _n in list(ps.RULES):
    if _n not in DIAG:
        ps.RULES.pop(_n)

if __name__ == "__main__":
    for n in DIAG:
        r = ps.RULES[n]
        print(f"  {n}: {r['u_search_rule']}, d_u={r['d_u']:.5f}, gamma_u={r['gamma_u']:.4f}, "
              f"kappa={(r['opt_search_params'] or {}).get('kappa')}", flush=True)
    os.makedirs(ps._out(ps.ELO_DIR), exist_ok=True)
    ps.NS['eloundou'] = ps._elo_setup()
    with mp.get_context('fork').Pool(len(DIAG)) as pool:
        for kind, name in pool.imap_unordered(ps._job, [('eloundou', n) for n in DIAG]):
            print(f"✓ {kind} {name}", flush=True)
    ps._elo_summary()
    print(f"Done. Outputs in {ps.OUT_DIR}", flush=True)
