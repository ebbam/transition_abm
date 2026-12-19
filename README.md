# transition_abm

An agent-based model (ABM) of the US labour market in which workers move between occupations along an
occupational mobility network. The model is calibrated to US data for 2001–2019, tested out of sample on
2020–2024, and used for policy exercises.

> **Paper:** _[title, authors and link to be added]_

This README is written for co-authors. It has three parts:

1. [The core model](#1-the-core-model): the code every result runs on.
2. [Policy exercises](#2-policy-exercises): long-term unemployment, new entrants and the AI-exposure shock.
3. [Optimizing-search benchmark](#3-optimizing-search-benchmark): the referee response comparing behavioural
   and rational search.

Almost everything lives in `calibration_remote/`; run scripts from inside that folder.

## Repository layout

```
calibration_remote/     Model code, calibration, analysis and figure scripts (main working folder)
  output/               Calibration results and figures (simulation caches *.pkl are not tracked)
  data/                 Model inputs
data/                   Data preparation (mostly R): CPS/IPUMS, JOLTS, OEWS, Lightcast, replications
paper_edits/            Draft text revisions for the paper
code/, occupation_similarity/, model_solution_mdrc/   Earlier and supporting work
```

---

## 1. The core model

### What happens each month

1. **Search.** Unemployed workers apply to vacancies in occupations connected to their own on the mobility
   network. In the behavioural variants, the number of applications follows the CPS schedule by unemployment
   duration, and workers apply only above a duration-dependent reservation wage (estimated from the Displaced
   Worker Supplement). Employed workers can search on the job.
2. **Separations.** Workers are separated at a baseline rate `d_u`, raised by `gamma_u` when an occupation's
   employment is above its target demand.
3. **Hiring.** Each vacancy hires one of its applicants.
4. **Vacancies.** New vacancies open to match the observed vacancy rate.
5. **Ageing.** Workers age, retire at 65 and are replaced by new entrants into entry-level occupations.

`d_u` and `gamma_u` are calibrated by Approximate Bayesian Computation (ABC-SMC, pyABC) to the unemployment and
vacancy rates.

### Files

| File | Role |
|---|---|
| **Build files** | |
| `network_input_builder.py` | Builds the occupational network (`full_omn`, `onet`, ...) and the initial agents |
| `collate_macro_vars.py` | Loads the observed series the model is compared with (unemployment, vacancy rate, JOLTS) |
| **Run files** | |
| `abm_funs.py` | The agent classes (`worker`, `occupation`, `vac`) and the behavioural functions: search effort, reservation wages, applications, separations, hiring |
| `model_fun.py` | `run_single_local()`: one full simulation, month by month; returns the economy-wide, occupation-level and worker-level records |
| `auto_run_model_modified.py` | Main driver: runs every model variant with its calibrated parameters, caches the results and makes the main figures |
| **Plotting and summary files** | |
| `plot_funs.py` | All figure functions used by the driver and the diagnostic scripts |
| `plot_style.py` | Shared figure style (matches the R `common_theme`): sizes, fonts, legends, out-of-sample shading |
| `model_colors.py` | One colour per model variant, used in every figure |
| `auto_calibration_summary.py` | Summarises the calibration results (posteriors, parameter tables) |
| `analyze_ltuer_ts_fit.py`, `diagnose_wages.py`, `diagnose_wasserstein.py` | Fit diagnostics: unemployment and long-term unemployment over time, wages, unemployment-duration distributions |

### Model variants

| Code name | In the paper |
|---|---|
| `nonbehav` | Non-behavioural |
| `otj_nonbehav` | Non-behavioural w. OTJ |
| `otj_disc` | Behavioural w.o. Cyc. OTJ w. RW |
| `otj_disc_no_rw` | Behavioural w.o. Cyc. OTJ w.o RW |
| `otj_cyclical_e_disc` | Behavioural w. Cyc. OTJ w. RW |
| `otj_cyclical_e_disc_no_rw` | Behavioural w. Cyc. OTJ w.o RW |

Networks: `full_omn` (main), `onet`, `onet_wage_asym`, `single_node`.
Run modes: `base` (2001–2019), `covid_oos` (2001–2024, out of sample), `steady_state`.

### Calibration

_[To be filled in.]_

- **Method:** _[e.g. ABC-SMC with pyABC: priors, distance, number of particles and generations]_
- **Targets:** _[e.g. unemployment and vacancy rates, 2001–2019]_
- **Script(s):** _[which file runs the calibration, and where it was run (cluster or local)]_
- **Outputs:** _[where the posteriors and `calibrated_params_all*.csv` are saved, and how
  `auto_run_model_modified.py` reads them]_
- **Re-running:** _[how long it takes and any settings to change]_

### Where results live

- **Calibrated parameters:** `output/calib_final/<network>/exog_vac/`
- **Figures and cached simulations:** `output/calib_final/<network>/exog_vac/figures/<run mode>/`
- **Main multi-simulation cache:** `.../full_omn/exog_vac/figures/covid_oos/cached_results/model_results_N25.pkl`.
  It is built by `combine_caches()` in `auto_run_model_modified.py` from `model_results_N10.pkl` and
  `model_results_N15.pkl`, so keep those two files.

Simulation caches (`*.pkl`) and calibration databases (`*.db`) are too large for git and are not tracked.

---

## 2. Policy exercises

> **Note:** the code in this section was mainly written with Claude Code.

| File | Exercise |
|---|---|
| `entry_policy_exercise.py` | Hiring preference for the long-term unemployed or for new entrants; job guarantee for new entrants |
| `ltu_cross_model_hirefix.py` | The long-term-unemployed hiring preference across models (paper figure) |
| `entry_bias_cross_model_hirefix.py` | The new-entrant hiring preference across models |
| `exposure_entry_policy_exercise.py` | AI-exposure demand shock (Eloundou et al. 2024) to exposed occupations, with and without a new-entrant hiring preference. Warm-started from the calibrated state in 2024 |

The exposure scores are matched to the model's occupations in R
(`data/occ_macro_vars/eloundou_exposure/`).

### Current results

Under `output/calib_final/full_omn/exog_vac/figures/covid_oos/`:

| Folder | Contents |
|---|---|
| `entry_policy_hirefix/ltu_bias_7pct_flagfix/` | Long-term-unemployed hiring preference (paper figure) |
| `entry_policy_hirefix/entry_bias_7pct/` | New-entrant hiring preference |
| `exposure_entry_policy/eloundou_v2_shock_scenarios/` | AI-exposure shock (paper figure) |

### Fixes behind these results

Results made before these fixes are wrong and have been removed or excluded from git:

1. **Hiring rule (Aug and Oct 2026).** Under a hiring preference, `hire()` first dropped the preference for new
   entrants who were also long-term unemployed. It then used a different matching rule from the baseline, so
   matching was too efficient. A hiring preference now changes only the weights, never the rule.
2. **On-the-job search share.** An unintended change set it to 3% between 12 and 23 Oct 2026; the calibrated
   value is 7%.
3. **Long-term-unemployed flag.** It was not cleared when a worker was hired, so some employed workers kept the
   hiring preference when searching on the job (`_flagfix`).

---

## 3. Optimizing-search benchmark

> **Note:** the code in this section was mainly written with Claude Code.

Referees asked whether the results hold when workers optimize. This benchmark replaces the paper model's
application rule with rules derived from a job-search model, and compares two groups:

- **Behavioural:** the paper model (CPS schedule); sticky beliefs (the appendix agent); Bayesian beliefs.
- **Rational:** McCall with a 30-vacancy sample (`mccall30`); McCall seeing every reachable vacancy
  (`mccall_all`); a forward-looking limited planner (`planner_fwd`).

The McCall and planner variants form expectations from the stock of open vacancies they can reach (`*_stock`
in the code).

All of this code is kept apart from the core model: `model_fun.py` and `abm_funs.py` are unchanged, and the
optimizing rules run through their own simulation function.

**Summary for supervisors (7 Dec 2026):**
`output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/overnight_N10/supervisor_summary/opt_search_summary_2026_12_07.pdf`

### Pipeline

| Step | File |
|---|---|
| Search rules (beliefs, McCall, planner) | `opt_search_funs.py` |
| Simulation with the optimizing rules: `run_single_opt()` | `model_fun_opt.py` |
| The variants kept for the paper, defined once | `opt_search_variants.py` |
| 1. Cost per application, set once from a data month | `opt_search_kappa_data.py` |
| 2. ABC recalibration of `d_u` / `gamma_u` for each rule | `opt_search_recalibrate.py` |
| 3. Benchmark runs and fit diagnostics | `opt_search_benchmark.py` |
| 4. Every rule through the policy exercises | `opt_search_policy_scenarios.py` |
| Paper-format policy figures for every rule | `opt_search_paper_ltu_figure.py`, `opt_search_paper_exposure_figure.py` |
| Other figures and diagnostics | other `opt_search_*.py` |
| Theory and calibration of the decision rules | `job_search_notebook.ipynb` |

`opt_search_benchmark.py` reads environment variables, e.g. `OPT_SCENARIOS` (which rules to run),
`OPT_OUT_SUBDIR` (output folder) and `OPT_PARALLEL` (number of processes).

### Current results

Under `output/calib_final/full_omn/exog_vac/figures/covid_oos/opt_search_benchmark/`:

| Folder | Contents |
|---|---|
| `kappa_data_month/stock/` | Cost per application for each rule |
| `recalibration_otj_disc_stock/` | ABC estimates for each rule (vacancy-stock expectations; current) |
| `recalibration_otj_disc/` | Earlier ABC estimates with lognormal offer expectations (kept for reference) |
| `posteriors_stock/` | Posterior figures |
| `overnight_N25_otj_disc/variants_stock_all/` | Benchmark fit, all six rules |
| `policy_scenarios_stock_all/` | Policy exercises, all six rules |
| `policy_scenarios_stock_diag/` | Separation-parameter swap diagnostic for the AI-exposure exercise |
| `cps_hazard/` | Job-finding hazard by unemployment duration from linked CPS microdata |

Earlier benchmark runs (November designs that were dropped, smoke tests, duplicates) are kept locally but excluded
in `.gitignore`.

---

## Running the code

Python 3.13:

```bash
cd calibration_remote
python -m venv ~/.venvs/transition_abm
source ~/.venvs/transition_abm/bin/activate
pip install -r requirements.txt
pip install networkx pyabc   # not yet in requirements.txt
```

Then, from `calibration_remote/`:

```bash
python auto_run_model_modified.py        # core model: all variants and the main figures
python entry_policy_exercise.py          # policy exercises
python opt_search_benchmark.py           # optimizing-search benchmark
```

Settings (networks, variants, number of simulations, whether to use cached results) are set at the top of each
script. A full multi-simulation run takes several hours.

---

## Data

Data preparation is mostly in R under `data/`. Not all raw data are in the repository, because of size or
licence. Main sources:

- **CPS / IPUMS** monthly microdata (flows, unemployment duration, wages), the Displaced Worker Supplement
  (reservation wages) and the CPS job-search supplement (applications)
- **JOLTS** (vacancies, hires, separations)
- **OEWS** (occupational wage distributions)
- **Lightcast** online job postings
- **Eloundou et al. (2024)** (AI exposure by occupation)
- Replication packages: Mueller, Spinnewijn & Topa (2021), Mukoyama et al., Eeckhout et al., Kroft et al.

Large IPUMS extracts (`cps_000xx.dat`) are not tracked; re-download them from IPUMS with the `.xml` codebook in
the same folder (most folders also keep a `.dat.gz` copy).
