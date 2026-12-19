# transition_abm

An agent-based model (ABM) of the US labour market in which workers move between occupations along an
occupational mobility network. The model is calibrated to US data for 2001–2019, tested out of sample on
2020–2024, and used for policy exercises on long-term unemployment and on AI-driven demand shocks to
entry-level occupations.

> **Paper:** _[title, authors and link to be added]_

---

## The model in brief

Each month, in this order:

1. **Search.** Unemployed workers apply to vacancies in occupations connected to their own on the mobility
   network. In the behavioural variants, application effort follows the CPS schedule by unemployment duration
   and workers apply only above a duration-dependent reservation wage (Displaced Worker Supplement estimates).
   Employed workers can search on the job.
2. **Separations.** Workers are separated at a baseline rate `d_u`, raised by `gamma_u` when an occupation's
   employment is above its target demand.
3. **Hiring.** Each vacancy hires one of its applicants.
4. **Vacancies.** New vacancies open to match the observed vacancy rate (exogenous) or in response to demand.
5. **Ageing.** Workers age, retire at 65 and are replaced by new entrants into entry-level occupations.

`d_u` and `gamma_u` are calibrated by Approximate Bayesian Computation (ABC-SMC, pyABC) to the unemployment and
vacancy rates.

### Model variants

| Code name | Description |
|---|---|
| `nonbehav` | No on-the-job search, no behavioural search |
| `otj_nonbehav` | On-the-job search, no behavioural search |
| `otj_disc` | On-the-job search and reservation wages ("Behavioural w.o. Cyc. OTJ w. RW") |
| `otj_disc_no_rw` | On-the-job search, no reservation wages |
| `otj_cyclical_e_disc` | Cyclical on-the-job search (responds to competition) and reservation wages |
| `otj_cyclical_e_disc_no_rw` | Cyclical on-the-job search, no reservation wages |

Networks: `full_omn` (main), `onet`, `onet_wage_asym`, `single_node`.
Run modes: `base` (2001–2019), `covid_oos` (2001–2024, out of sample), `steady_state`.

### Optimizing-search benchmark

A separate track compares the paper's behavioural search with optimizing ("rational") searchers:

- **Behavioural:** the paper model (CPS schedule); sticky beliefs; Bayesian beliefs.
- **Rational:** McCall with a 30-vacancy sample (`mccall30`); McCall seeing every reachable vacancy
  (`mccall_all`); a forward-looking limited planner (`planner_fwd`).

Each rule has its own cost per application, set once from a data month, and its own ABC recalibration of
`d_u` and `gamma_u`. The rules are run through the same policy exercises as the paper model. This code lives
in its own files (`opt_search_*.py`, `model_fun_opt.py`) so that the main model code stays unchanged.

---

## Repository layout

```
calibration_remote/     Model code, calibration, analysis and figure scripts (main working folder)
  output/               Calibration results and figures (simulation caches *.pkl are not tracked)
  data/                 Model inputs
data/                   Data preparation (mostly R): CPS/IPUMS, JOLTS, OEWS, Lightcast, replications
paper_edits/            Draft text revisions for the paper
code/, occupation_similarity/, model_solution_mdrc/   Earlier and supporting work
```

### Core model files (`calibration_remote/`)

| File | Role |
|---|---|
| `abm_funs.py` | Classes (`worker`, `occupation`, `vac`) and behavioural functions (search, reservation wages, hiring) |
| `model_fun.py` | `run_single_local()`: the monthly simulation loop |
| `network_input_builder.py` | Builds the occupational network and initial agents |
| `collate_macro_vars.py` | Loads observed macro series (unemployment, vacancy rate, JOLTS) |
| `auto_run_model_modified.py` | Runs all variants with calibrated parameters, caches results, makes the main figures |
| `plot_funs.py`, `plot_style.py` | Figure functions and shared style (matches the R `common_theme`) |

### Policy exercises

| File | Exercise |
|---|---|
| `entry_policy_exercise.py` | Hiring preference for long-term unemployed or new entrants; job guarantee |
| `exposure_entry_policy_exercise.py` | AI-exposure demand shock (Eloundou et al. 2024) to entry-level occupations, warm-started from the calibrated 2024 state |
| `ltu_cross_model_hirefix.py`, `entry_bias_cross_model_hirefix.py` | Cross-model runs of the two hiring-preference policies |

### Optimizing-search benchmark

| File | Role |
|---|---|
| `opt_search_funs.py`, `model_fun_opt.py` | Search rules (beliefs, McCall, planner) and `run_single_opt()` |
| `opt_search_variants.py` | The rule variants used in the paper, defined once |
| `opt_search_kappa_data.py` | Cost per application from a data month |
| `opt_search_recalibrate.py` | ABC recalibration of `d_u` / `gamma_u` per rule |
| `opt_search_benchmark.py` | Benchmark runs and fit diagnostics |
| `opt_search_policy_scenarios.py` | Runs every rule through the policy exercises |
| `opt_search_paper_*_figure.py`, other `opt_search_*.py` | Paper-format figures and diagnostics |
| `job_search_notebook.ipynb` | Theoretical job-search model behind the decision rules |

---

## Running the model

Python 3.13. Install the pinned packages:

```bash
cd calibration_remote
python -m venv ~/.venvs/transition_abm
source ~/.venvs/transition_abm/bin/activate
pip install -r requirements.txt
pip install networkx pyabc   # if not already installed
```

Then, from `calibration_remote/`:

```bash
python auto_run_model_modified.py        # main model variants and figures
python entry_policy_exercise.py          # policy exercises
python opt_search_benchmark.py           # optimizing-search benchmark
```

Settings (networks, variants, number of simulations, whether to use cached results) are set at the top of each
script. A full multi-simulation run takes several hours; results are cached as `.pkl` files, which are not
tracked in git because of their size.

---

## Data

Raw data are not all included because of size or licence. Main sources:

- **CPS / IPUMS** monthly microdata (flows, unemployment duration, wages), Displaced Worker Supplement
  (reservation wages), and the CPS job-search supplement (applications)
- **JOLTS** (vacancies, hires, separations)
- **OEWS** (occupational wage distributions)
- **Lightcast** online job postings
- **Eloundou et al. (2024)** and the Anthropic Economic Index (AI exposure by occupation)
- Replication packages for Mueller, Spinnewijn & Topa (2021), Mukoyama et al., Eeckhout et al. and Kroft et al.

Large IPUMS extracts (`cps_000xx.dat`) are excluded by `.gitignore`; re-download them from IPUMS using the
matching `.xml` codebook in the same folder.

---

## License

_[to be added]_
