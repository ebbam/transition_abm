"""E->U and U->E monthly rates (2001-01..2019-05) from the N25 benchmark caches (sticky, bayes_month: their N5 caches in overnight_N5_otj_disc/, same settings) vs CPS; writes flow_rates_vs_cps.csv next to this file. E->U = (Separations - Retirees) / Employment_{t-1}; U->E = UE_Transitions / Unemployment_{t-1}. Read-only otherwise."""
import glob, os, pickle
import numpy as np, pandas as pd

ROOT = "/Users/ebbamark/Documents/Documents - Nuff-Malham/GitHub/transition_abm"
RUN = f"{ROOT}/calibration_remote/output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/overnight_N25_otj_disc/"
cps = pd.read_csv(f"{ROOT}/data/behav_params/Eeckhout_Replication/cps_data/transition_rates_96_24.csv", parse_dates=['date'])
cps = cps[(cps['date'] >= '2001-01-01') & (cps['date'] <= '2019-05-01')].set_index('date')[['eu', 'ue']]
print(f"CPS 2001-01..2019-05: EU mean {cps.eu.mean():.4f} (min {cps.eu.min():.4f}, max {cps.eu.max():.4f}), "
      f"UE mean {cps.ue.mean():.4f} (min {cps.ue.min():.4f}, max {cps.ue.max():.4f})\n")

rows = []
N5 = {'sticky': RUN.replace('overnight_N25_otj_disc', 'overnight_N5_otj_disc') + 'sticky_b862bdaf_N5.pkl',
      'bayes_month': RUN.replace('overnight_N25_otj_disc', 'overnight_N5_otj_disc') + 'bayes_month_b8f4ec6e_N5.pkl'}
for name in ['empirical','sticky','bayes_month','mccall30_stock','mccall_all_stock','planner_fwd_stock']:
    f = [N5[name]] if name in N5 else sorted(p for p in glob.glob(f"{RUN}{name}_*_N25.pkl") if not os.path.basename(p)[len(name)+1:].startswith("stock"))
    if not f:
        print(f"{name}: no cache yet"); continue
    res = pickle.load(open(f[0], 'rb'))
    per = []
    for g in res['grouped']:
        g = g.set_index('DATE')
        # 'Separations' = occ.separated + retirees (employed and unemployed retirees); E->U is the first part only
        eu = (g['Separations'] - g['Retirees']) / g['Employment'].shift(1)
        ue = g['UE_Transitions'] / g['Unemployment'].shift(1)
        m = pd.DataFrame({'eu': eu, 'ue': ue, 'uer': g['UER']}).join(cps, rsuffix='_cps', how='inner').dropna()
        per.append({'EU': m.eu.mean(), 'UE': m.ue.mean(), 'UER': m.uer.mean(),
                    'EU sd/cps': m.eu.std() / m.eu_cps.std(), 'UE sd/cps': m.ue.std() / m.ue_cps.std(),
                    'corr EU': m.eu.corr(m.eu_cps), 'corr UE': m.ue.corr(m.ue_cps)})
    p = pd.DataFrame(per)
    abd = res['apps_by_duration']
    rw = abd['Reservation Wage Ratio'].sum() / abd['Reservation Wage Count'].sum() if abd['Reservation Wage Count'].sum() else np.nan
    rows.append({'scenario': name, 'runs': len(p), **p.mean().to_dict(),
                 'apps/seeker': abd['Applications Sent'].sum() / abd['Unemployed Seekers'].sum(),
                 'zero-app share': abd['Zero-Application Seekers'].sum() / abd['Unemployed Seekers'].sum(),
                 'R/prev': rw})
out = pd.DataFrame(rows).set_index('scenario')
pd.set_option('display.width', 200)
print(out.round(4).to_string())
cps_row = pd.DataFrame([{'scenario': 'CPS', 'runs': None, 'EU': cps.eu.mean(), 'UE': cps.ue.mean()}]).set_index('scenario')
pd.concat([cps_row, out]).to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "flow_rates_vs_cps.csv"))
