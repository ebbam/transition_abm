"""
opt_search_posteriors.py  (2026-12-07)

Posterior distributions of d_u and gamma_u (final ABC-SMC generation, weighted) across models:
  paper model   output/calib_final/full_omn/exog_vac/otj_disc_exog_wage_update_True.db, ABC run 3 (its weighted
                posterior mean is the paper's d_u = 0.013567, gamma_u = 0.528228; checked below)
  McCall-30, McCall-all, planner (stock offers)   opt_search_benchmark/recalibration_otj_disc_stock/<rule>.db
Databases are opened read-only (sqlite mode=ro). Priors differ: paper U(0.00001, 0.9) for both; stock variants d_u U(0.001, 0.1), gamma_u U(0.0001, 0.75).

Writes ONLY to opt_search_benchmark/posteriors_stock/: posteriors_d_u_gamma_u.png/.pdf, posterior_summary.csv.

From calibration_remote/:
    ~/.venvs/transition_abm/bin/python opt_search_posteriors.py
"""
import os
import sqlite3

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde

import plot_style as ps

HERE = os.path.dirname(os.path.abspath(__file__))
CAL = os.path.join(HERE, "output/calib_final/full_omn/exog_vac/")
BENCH = os.path.join(CAL, "figures/covid_oos/opt_search_benchmark/")
OUT = os.path.join(BENCH, "posteriors_stock/")

# (label, db, abc run id or None for the latest, colour, dashed)
MODELS = {
    'paper':             ('CPS Schedule (Paper Model); also used for Sticky and Bayesian',
                          CAL + "otj_disc_exog_wage_update_True.db", 3, '#4D4D4D', False),
    'mccall30_stock':    ('McCall (30 Vacancies), Stock Offers',
                          BENCH + "recalibration_otj_disc_stock/mccall30_stock.db", None, '#C2A5CF', False),
    'mccall_all_stock':  ('McCall (All Vacancies), Stock Offers',
                          BENCH + "recalibration_otj_disc_stock/mccall_all_stock.db", None, '#F1B6DA', False),
    'planner_fwd_stock': ('Forward-Looking Planner, Stock Offers',
                          BENCH + "recalibration_otj_disc_stock/planner_fwd_stock.db", None, '#FDAE6B', False),
}


def final_population(db, run_id):
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    if run_id is None:
        run_id = con.execute("select max(id) from abc_smc").fetchone()[0]
    t = con.execute("select max(t) from populations where abc_smc_id=?", (run_id,)).fetchone()[0]
    df = pd.read_sql_query(
        """select pa.id pid, pa.w w, par.name name, par.value value
           from populations pop join models m on m.population_id = pop.id
           join particles pa on pa.model_id = m.id join parameters par on par.particle_id = pa.id
           where pop.abc_smc_id = ? and pop.t = ?""", con, params=(run_id, t))
    con.close()
    wide = df.pivot(index='pid', columns='name', values='value')
    w = df.drop_duplicates('pid').set_index('pid')['w'].reindex(wide.index)
    return wide, (w / w.sum()).to_numpy(), run_id, t


def main():
    os.makedirs(OUT, exist_ok=True)
    assert os.path.abspath(OUT).startswith(os.path.abspath(BENCH))
    pops, rows = {}, []
    for k, (lab, db, rid, col, dash) in MODELS.items():
        wide, w, rid, t = final_population(db, rid)
        pops[k] = (wide, w)
        r = {'model': k, 'db': os.path.relpath(db, CAL), 'abc_run': rid, 'final_t': t, 'particles': len(w)}
        for p in ('d_u', 'gamma_u'):
            m = float(np.sum(wide[p] * w))
            r[p] = m
            r[p + '_sd'] = float(np.sqrt(np.sum(w * (wide[p] - m) ** 2)))
        rows.append(r)
    summ = pd.DataFrame(rows).set_index('model')
    # the paper run must be the one behind the paper's parameters
    assert abs(summ.loc['paper', 'd_u'] - 0.0135665358283023) < 1e-9, summ.loc['paper']
    assert abs(summ.loc['paper', 'gamma_u'] - 0.5282270762543533) < 1e-9, summ.loc['paper']
    summ.to_csv(os.path.join(OUT, "posterior_summary.csv"))
    print(summ.round(5).to_string())

    fig, axes = plt.subplots(1, 2, figsize=(ps.TEXTWIDTH, ps.TEXTWIDTH * 0.55))
    for ax, p, title, lo, hi in ((axes[0], 'd_u', r'$d_u$ (baseline separation rate)', 0.0, 0.02),
                                 (axes[1], 'gamma_u', r'$\gamma_u$ (excess-employment separations)', 0.0, 0.9)):
        grid = np.linspace(lo, hi, 600)
        for k, (lab, db, rid, col, dash) in MODELS.items():
            wide, w = pops[k]
            x = wide[p].to_numpy()
            dens = gaussian_kde(x, weights=w)(grid)
            ax.plot(grid, dens, color=col, lw=1.6, ls='--' if dash else '-')
            ax.fill_between(grid, dens, color=col, alpha=0.12 if not dash else 0.0)
            ax.axvline(summ.loc[k, p], color=col, lw=0.8, ls=':')
        ax.set_title(title)
        ax.set_xlim(lo, hi)
        ax.set_ylim(bottom=0)
        ax.set_yticks([])
    axes[0].set_ylabel('Posterior density')
    ps.add_shared_legend(fig, {MODELS[k][0]: MODELS[k][3] for k in MODELS},
                         extra_handles=[Line2D([], [], color='black', ls=':', lw=0.8, label='Posterior mean')],
                         ncol=2)
    for ext in ('png', 'pdf'):
        ps.save_plot_standard(fig, os.path.join(OUT, f"posteriors_d_u_gamma_u.{ext}"), aspect_ratio=0.55)
    print(f"Done. Outputs in {OUT}")


if __name__ == "__main__":
    main()
