"""
opt_search_funs.py

Optimizing-search benchmark track (referee response), kept apart from the data-driven model:
  - marginal-benefit application rules for unemployed workers ("sticky", "bayes", "bayes_month",
    "fixed", "rational"; see job_search_notebook.ipynb / "Formalizing the Behavioral Mechanisms")
  - the central-planner benchmark ("planner")
  - opt_search_and_apply: worker search with these rules (the data-driven worker.search_and_apply in
    abm_funs.py plus the optimizing branch and search diagnostics)
Used by model_fun_opt.run_single_opt. The data-driven model (abm_funs.py, model_fun.run_single_local)
does not import this module.
"""

import math
import random
import heapq
from collections import deque, defaultdict

import numpy as np

from abm_funs import reservation_wage, res_wage_dat, applications_sent, util


#### Optimizing search benchmark (unemployed workers) ####
# Replaces the empirical applications_sent() draw with the marginal-benefit rule
# from job_search_notebook.ipynb / "Formalizing the Behavioral Mechanisms":
#   p_t     = beta_t * p_bar                     (subjective; no market-tightness signal)
#   dV_a    = (w_a - R_tau) * rho_tilde_a        (surplus over the reservation wage)
#   MB_a    = (1 - p_t)^(a-1) * p_t * dV_a       (vacancies ranked by dV, descending)
#   A*      = max{a <= A_bar : MB_a >= c},  c = kappa * w_i,  floored at a_min
# Two belief rules, both driven only by the worker's own failed applications:
#   "sticky": eq. (10) with h = 0, one update per month of unemployment
#   "bayes":  Beta-Bernoulli posterior mean after n failed applications this spell
#   "bayes_month": same, but one failure per month unemployed (N0 then in pseudo-months)
# Non-behavioural benchmarks (usually with use_res_wage=False):
#   "fixed":    beliefs never erode;  "rational": full information on last period's competition

OPT_SEARCH_DEFAULTS = {
    'p_bar': 0.10,   # subjective per-application success probability at full confidence
    'kappa': 0.005,  # per-application cost as a fraction of the worker's last wage
    'beta0': 1.0,    # "sticky": initial confidence
    'omega': 0.10,   # "sticky": decay of the learning rate alpha_tau = exp(-omega*tau)
    'r': 0.065,      # "sticky": reference outcome; erosion per failed month
    'N0': 20.0,      # "bayes": prior strength, in pseudo-applications
    'A_bar': 30,     # application ceiling (matches MAX_VACS sampled vacancies)
    'a_min': 1,      # minimum applications per month (UI search requirement)
    'use_res_wage': True,  # False: no reservation-wage filter, surplus measured from zero
    'planner_objective': 'surplus',  # "planner" rule: 'matches' or 'surplus' (over the previous wage)
    'mccall_b': 0.4,        # "mccall": flow value of unemployment as a share of the previous wage (UI replacement)
    'mccall_beta': 0.996,   # "mccall": monthly discount factor (about 5% a year)
    'mccall_m': 5.0,        # "mccall": pseudo-observations shrinking an occupation's job-finding rate to the economy's
    'mccall_lambda0': 0.25, # "mccall": job-finding rate before the first month is observed
    'mccall_delta0': 0.02,  # "mccall": separation rate before the first month is observed
    'mccall_pick_weighted': False,
    'mccall_fixed_ratio': None,
    'mccall_soft': False,
    'mccall_fixed_p': False,
    'rank_weight': 'percentile',    # opt rules: 'raw' = value vacancies with raw network weights (as the paper model)        # "mccall" diagnostic: rank and count applications with p = beta0 * p_bar, not competition
    'mccall_delta_override': None,  # "mccall" diagnostic: separation rate used in the R formula only
    'mccall_offer_compress': None,  # "mccall" diagnostic: share by which offers are pulled to their mean for R           # "mccall": True = also apply to each below-R vacancy with prob 0.15, as the paper model     # "mccall" diagnostic: R = this x previous wage instead of the McCall solution  # "mccall": weight offers by the chance of getting each vacancy
    'full_offer_set': False,  # opt rules: True = consider every vacancy in connected occupations (no 30-draw sample)
    'planner_apps_per_u': 5.34,      # "planner_limited": budget per unemployed seeker (paper model's mean)
    'planner_apps_per_e': 1.0,       # "planner_limited": budget per employed seeker (emp_apps)
    # "mccall" / "planner_fwd": source of the reservation wage (see McCallRealised below)
    #   'offers'   : R from this month's vacancy wages and last month's job-finding rate (earlier benchmark)
    #   'realised' : R = r_o x previous wage, r_o the McCall ratio from what workers unemployed from the same
    #                occupation o found in the last mccall_window months (re-employment wage / previous wage and
    #                job-finding rate), shrunk to the economy's with mccall_m pseudo-observations
    'mccall_r_source': 'offers',   # also 'offer_dist': R in pounds from the vacancy wage distribution (mccall_offer_R)
    # 'offer_dist': which offers enter E[max(W - R, 0)]. 'lognormal' = the OEWS lognormal of each reachable occupation
    # (what new vacancies are drawn from); 'stock' = the wages of the vacancies open at the start of the month in the
    # reachable occupations (the pool workers sample: survivors with their 1%/month drift plus new draws). Both use the
    # same mixing weights (network weight x open vacancies). 'stock' keeps expectations right when the search rule
    # changes which vacancies survive (McCall: above-R vacancies fill, below-R ones stay open), 2026-12-05.
    'mccall_offer_src': 'lognormal',
    'mccall_window': 3,      # months pooled for the 'realised' reservation wage
    'mccall_r0': 1.0,        # 'realised': reservation-wage ratio before any re-employment is observed (month 1)
    'mccall_n_quantiles': 100,  # 'realised': economy-wide ratios summarised by this many quantiles (prior part)
    'planner_fwd_sweeps': 3,    # "planner_fwd": rounds of one-worker-at-a-time improvement per month
    # Unit of the application cost, the unit of the gains: 'share' -> c = kappa x previous wage (rules whose
    # reservation wage, and so gains, scale with the previous wage: sticky, Bayesian); 'pounds' -> c = kappa
    # (McCall / planner with R from the offer distribution in pounds, independent of the previous wage)
    'cost_unit': 'share',
}


def app_cost(prm, w_prev):
    """Cost of one application in the units of the gains (see 'cost_unit')."""
    return prm['kappa'] if prm.get('cost_unit', 'share') == 'pounds' else prm['kappa'] * w_prev


def _ln_call(R, mu, sg):
    """E[max(W - R, 0)] for W ~ lognormal(mu, sg), elementwise."""
    from scipy.special import ndtr
    lnR = np.log(R)
    d2 = (mu - lnR) / sg
    return np.exp(mu + 0.5 * sg ** 2) * ndtr(d2 + sg) - R * ndtr(d2)


def mccall_offer_R(net, vac_counts, prm, iters=60, vac_wages=None):
    """McCall reservation wage in pounds for each occupation of origin, with expectations about offers the
    wage distribution vacancies are drawn from: offers come from the reachable occupations d, each a
    lognormal(wage_mu_d, wage_sigma_d) (OEWS, as new vacancies draw their wages), mixed with weights
    network weight(o -> d) x open vacancies in d this month (the chance a sampled vacancy is from d). R_o solves
        R - b = k_o * sum_d pi_od E[max(W_d - R, 0)],   k_o = beta lambda_o / (1 - beta (1 - delta)),  b = 0,
    lambda_o / delta from McCallRealised (job-finding out of unemployment by origin, pooled and shrunk) or the
    starting values. Solved for all occupations at once by bisection in log R. Sets occ.mccall_R (np.nan when
    no vacancy is reachable).
    With prm['mccall_offer_src'] == 'stock', E[max(W_d - R, 0)] is the mean over the open vacancies of d
    (vac_wages: {occupation: [wages]}) instead of the lognormal; the mixing weights pi_od are unchanged, so each
    open vacancy v in a reachable d gets weight network weight(o -> d)."""
    edges = getattr(mccall_offer_R, '_edges', None)
    if edges is None or edges[0] is not net:
        src, dst, wt = [], [], []
        for o in net:
            for d, w in o.neigh_nonzero:
                src.append(o.occupation_id); dst.append(d); wt.append(w)
        mu = np.array([o.wage_mu for o in net], dtype=float)
        sg = np.array([o.wage_sigma for o in net], dtype=float)
        edges = (net, np.array(src), np.array(dst), np.array(wt, dtype=float), mu, sg)
        mccall_offer_R._edges = edges
    _, src, dst, wt, mu, sg = edges
    n = len(net)
    cnt = np.array([vac_counts.get(d, 0) for d in range(n)], dtype=float)
    pw = wt * cnt[dst]
    tot = np.bincount(src, weights=pw, minlength=n)
    pi = np.where(tot[src] > 0, pw / np.where(tot[src] > 0, tot[src], 1.0), 0.0)
    beta = prm['mccall_beta']
    lam = np.array([getattr(o, 'mccall_lambda', prm['mccall_lambda0']) for o in net], dtype=float)
    dlt = np.array([getattr(o, 'mccall_delta', prm['mccall_delta0']) for o in net], dtype=float)
    k = beta * lam / (1.0 - beta * (1.0 - dlt))
    keep = pi > 0
    s_, d_, p_ = src[keep], dst[keep], pi[keep]
    stock = prm.get('mccall_offer_src', 'lognormal') == 'stock'
    if stock:
        # one row per (edge o -> d, open vacancy in d); weight pi_od / n_d, so the rows of o sum to 1
        assert vac_wages is not None, "mccall_offer_src 'stock' needs vac_wages"
        n_d = cnt[d_].astype(int)
        assert np.all(n_d > 0)
        wages_by_d = [np.asarray(vac_wages.get(d, []), dtype=float) for d in range(n)]
        assert all(len(wages_by_d[d]) == cnt[d] for d in range(n)), "vac_wages and vac_counts disagree"
        flat = np.concatenate([w for w in wages_by_d if len(w)]) if cnt.sum() > 0 else np.zeros(0)
        start = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(int)   # where d's wages start in flat
        rows = np.repeat(np.arange(len(d_)), n_d)
        within = np.arange(rows.size) - np.repeat(np.cumsum(n_d) - n_d, n_d)
        pr_src = s_[rows]
        pr_w = flat[start[d_[rows]] + within]
        pr_p = (p_ / n_d)[rows]
        hi_w = float(np.max(flat)) if flat.size else 1.0
    lo = np.full(n, np.log(1.0))
    hi = np.full(n, float(np.max(mu + 6 * sg)) if not stock else np.log(max(hi_w, 1.0)) + 1.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        R = np.exp(mid)
        if stock:
            opt = np.bincount(pr_src, weights=pr_p * np.maximum(pr_w - R[pr_src], 0.0), minlength=n)
        else:
            opt = np.bincount(s_, weights=p_ * _ln_call(R[s_], mu[d_], sg[d_]), minlength=n)
        up = R - k * opt > 0          # R too high: the option value of waiting is below R
        hi = np.where(up, mid, hi)
        lo = np.where(up, lo, mid)
    R = np.exp(0.5 * (lo + hi))
    for o in net:
        o.mccall_R = float(R[o.occupation_id]) if tot[o.occupation_id] > 0 else np.nan


def mccall_R_for(occ, wrkr, prm):
    """A worker's McCall reservation wage in pounds under the 'realised' or 'offer_dist' source."""
    if prm['mccall_r_source'] == 'offer_dist':
        R = getattr(occ, 'mccall_R', np.nan)
        return 0.0 if not np.isfinite(R) else R
    return getattr(occ, 'mccall_r', prm['mccall_r0']) * wrkr.wage

def belief_sticky(tau, beta0, omega, r):
    """Eq. (10) iterated from beta0 with h = 0 for tau months:
    beta_tau = clip(beta0 - r * sum_{s=1..tau} exp(-omega*s), 0, 1)."""
    if tau <= 0:
        return float(np.clip(beta0, 0.0, 1.0))
    q = math.exp(-omega)
    geom = q * (1.0 - q**tau) / (1.0 - q) if q < 1.0 else float(tau)
    return float(np.clip(beta0 - r * geom, 0.0, 1.0))

def belief_bayes(n_fail, N0):
    """Posterior mean of per-application success relative to the prior mean
    after n_fail failures under a Beta prior of strength N0: N0 / (N0 + n_fail)."""
    return N0 / (N0 + n_fail)

def mccall_reservation_wage(w_prev, offer_wages, lam, delta, prm, weights=None):
    """McCall reservation wage under rational expectations (stationary within the month):
        R - b = beta * lam / (1 - beta * (1 - delta)) * E[max(w - R, 0)],   b = mccall_b * w_prev,
    with the offer distribution F the wages of the vacancies the worker found this month (empirical
    distribution; weighted by weights when given, e.g. network weights over all reachable vacancies), lam the job-finding rate and delta the separation rate. The right-hand side is piecewise
    linear in R, so R is solved exactly: with the top m offers above R, R = (b + k/n * sum_top_m) / (1 + k m / n)."""
    b = prm['mccall_b'] * w_prev
    w = np.asarray(offer_wages, dtype=float)
    q = np.ones_like(w) if weights is None else np.asarray(weights, dtype=float)
    if w.size == 0 or w.max() <= b or q.sum() <= 0:
        return b
    o = np.argsort(w)[::-1]
    w, q = w[o], q[o] / q.sum()
    k = prm['mccall_beta'] * lam / (1.0 - prm['mccall_beta'] * (1.0 - delta))
    # with the top m offers above R: R = (b + k * sum_top_m q w) / (1 + k * sum_top_m q)
    R = (b + k * np.cumsum(q * w)) / (1.0 + k * np.cumsum(q))
    nxt = np.append(w[1:], -np.inf)
    ok = np.flatnonzero((R <= w) & (R >= nxt))
    return float(R[ok[0]]) if ok.size else float(max(b, R[-1]))


class McCallRealised:
    """Reservation-wage ratios for the 'realised' McCall rule and the forward-looking planner.

    Each month the model records, by occupation of origin o (the occupation a worker was unemployed from):
    the unemployed who searched, the hires out of unemployment, and those hires' wage ratios (accepted wage /
    wage before the spell; new entrants, who had no job before, are left out of the ratios). With the last
    `mccall_window` months pooled:
        lambda_o = (H_o + m * lambda) / (U_o + m)        lambda = H / U economy-wide
        F_o      = the occupation's own ratios (weight 1 each) plus the economy's ratios with total weight m
                   (the worker combines own-occupation evidence with the economy-wide picture, leaning on the
                   latter the fewer hires o had; the economy's ratios are summarised by mccall_n_quantiles
                   quantiles, for speed)
        delta    = separations / employment economy-wide
        r_o      solves  r - b = k * E_F[max(x - r, 0)],  k = beta lambda_o / (1 - beta (1 - delta)),
                   b = mccall_b (a share of the previous wage; 0 in the benchmark)
    and a worker from o with previous wage w has R = r_o * w. Stored on the occupation as mccall_r (also
    mccall_lambda, mccall_delta). Before any month is recorded, r_o = mccall_r0."""

    def __init__(self, prm):
        self.prm = prm
        self.hist = deque(maxlen=int(prm['mccall_window']))

    def record(self, net, ue_by_origin, ratios_by_origin):
        n_u = {o.occupation_id: getattr(o, 'n_u_search', 0) for o in net}
        seps = sum(o.separated for o in net)
        emp = sum(len(o.list_of_employed) for o in net)
        self.hist.append((n_u, dict(ue_by_origin), {k: list(v) for k, v in ratios_by_origin.items()}, seps, emp))

    def update(self, net):
        prm = self.prm
        if not self.hist:
            for o in net:
                o.mccall_r = prm['mccall_r0']
            return
        U, H, R = defaultdict(int), defaultdict(int), defaultdict(list)
        S = E = 0
        for n_u, h, r, s, e in self.hist:
            for k, v in n_u.items():
                U[k] += v
            for k, v in h.items():
                H[k] += v
            for k, v in r.items():
                R[k].extend(v)
            S += s
            E += e
        U_tot, H_tot = sum(U.values()), sum(H.values())
        lam = H_tot / U_tot if U_tot else prm['mccall_lambda0']
        delta = S / E if E else prm['mccall_delta0']
        all_r = np.concatenate([np.asarray(v, dtype=float) for v in R.values()]) if R else np.empty(0)
        m = prm['mccall_m']
        if all_r.size:
            nq = int(prm['mccall_n_quantiles'])
            econ = np.quantile(all_r, (np.arange(nq) + 0.5) / nq)
            econ_w = np.full(nq, m / nq)
        for o in net:
            k = o.occupation_id
            lam_o = (H.get(k, 0) + m * lam) / (U.get(k, 0) + m) if (U.get(k, 0) + m) > 0 else lam
            o.mccall_lambda, o.mccall_delta = lam_o, delta
            own = np.asarray(R.get(k, []), dtype=float)
            if all_r.size == 0 and own.size == 0:
                o.mccall_r = prm['mccall_r0']
                continue
            if all_r.size and m > 0:
                x = np.concatenate([own, econ])
                wts = np.concatenate([np.ones(own.size), econ_w])
            else:
                x, wts = own, np.ones(own.size)
            o.mccall_r = mccall_reservation_wage(1.0, x, lam_o, delta, prm, weights=wts)


def optimal_apps(p, dV_ranked, c, a_min=1, A_bar=None):
    """A* for a list ranked best-first, capped at A_bar and floored at min(a_min, len(dV_ranked)).
    Scalar p (common success probability, list ranked by dV): A* = max{a : (1-p)^(a-1) p dV_a >= c}.
    Vector p (one probability per ranked vacancy): MB_a = prod_{k<a}(1-p_k) p_a dV_a, and the worker
    keeps applying while MB_a >= c (stops at the first application that is not worth its cost)."""
    dV = np.asarray(dV_ranked, dtype=float)
    if A_bar is not None:
        dV = dV[:A_bar]
    n = len(dV)
    if n == 0:
        return 0
    if np.ndim(p) == 0:
        mb = (1.0 - p) ** np.arange(n) * p * dV
        ok = np.nonzero(mb >= c)[0]
        a_star = int(ok[-1]) + 1 if ok.size else 0
    else:
        pv = np.asarray(p, dtype=float)[:n]
        survive = np.concatenate(([1.0], np.cumprod(1.0 - pv)[:-1]))
        fail = np.nonzero(survive * pv * dV < c)[0]
        a_star = int(fail[0]) if fail.size else n
    return max(a_star, min(a_min, n))

def rho_tilde_row(neigh_weights, own_id):
    """Within-row percentile rescaling of occupational similarity.
    Neighbours (weight > 0, excluding own) get rank/n in (0, 1] (ties share the
    upper rank); the worker's own occupation is set to 1."""
    w = np.asarray(neigh_weights, dtype=float)
    out = np.zeros_like(w)
    mask = w > 0
    mask[own_id] = False
    n = int(mask.sum())
    if n > 0:
        vals = w[mask]
        # rank with ties -> max rank: count of neighbour weights <= each value
        out[mask] = np.searchsorted(np.sort(vals), vals, side='right') / n
    out[own_id] = 1.0
    return out

def _get_rho_tilde(occ):
    # Computed lazily and cached so existing (pickled/warm-started) networks work unchanged
    rt = getattr(occ, 'rho_tilde', None)
    if rt is None:
        rt = rho_tilde_row(occ.list_of_neigh_weights, occ.occupation_id)
        occ.rho_tilde = rt
    return rt

def _rank_weights(occ, prm):
    """Occupational weights used to value vacancies in optimal_application_set.
    'percentile' (default): rho_tilde, the within-row percentile rank of similarity (own occupation = 1).
    'raw': the raw network transition weights as in the paper model's util(), scaled so the row maximum = 1
           (keeps the application cost comparable); cached on the occupation."""
    if prm.get('rank_weight', 'percentile') != 'raw':
        return _get_rho_tilde(occ)
    rw = getattr(occ, 'raw_rank_w', None)
    if rw is None:
        w = np.asarray(occ.list_of_neigh_weights, dtype=float)
        rw = w / w.max() if w.max() > 0 else w
        occ.raw_rank_w = rw
    return rw


def optimal_application_set(wrkr, candidates, rho_tilde, res_wage, rule, prm, net=None):
    """Rank candidate vacancies by expected surplus and choose the top A*.
    Returns (chosen_vacancies, A_star, belief).

    res_wage=None means no reservation wage: candidates are all sampled vacancies and the
    surplus is measured from zero (dV_a = w_a * rho_a); otherwise dV_a = (w_a - R) * rho_a.
    Rules:
      "sticky" / "bayes" / "bayes_month": subjective beliefs eroded by own failures (see above)
      "fixed":    non-behavioural benchmark, beliefs never erode (p = beta0 * p_bar)
      "rational": non-behavioural benchmark, full information: p for each vacancy is last
                  period's mean chance of being picked in its occupation (competition_last),
                  so this rule DOES use market tightness (a deliberate contrast)
    """
    if rule == 'sticky':
        belief = belief_sticky(max(wrkr.time_unemployed - 1, 0),
                               prm['beta0'], prm['omega'], prm['r'])
    elif rule == 'bayes':
        belief = belief_bayes(getattr(wrkr, 'n_fail', 0), prm['N0'])
    elif rule == 'bayes_month':
        # One failure per month still unemployed, regardless of applications sent
        belief = belief_bayes(max(wrkr.time_unemployed - 1, 0), prm['N0'])
    elif rule == 'fixed':
        belief = prm['beta0']
    elif rule in ('rational', 'mccall'):
        # diagnostic: McCall with a fixed believed success chance (as "fixed") instead of true competition
        belief = prm['beta0'] if (rule == 'mccall' and prm.get('mccall_fixed_p', False)) else np.nan
    else:
        raise ValueError(f"Unknown u_search_rule '{rule}'")

    if not candidates:
        return [], 0, belief
    if res_wage is None:
        dV = np.array([v.wage * rho_tilde[v.occupation_id] for v in candidates])
    else:
        dV = np.array([(v.wage - res_wage) * rho_tilde[v.occupation_id] for v in candidates])

    if rule == 'rational' or (rule == 'mccall' and not prm.get('mccall_fixed_p', False)):
        p_all = np.array([getattr(net[v.occupation_id], 'competition_last', np.nan) for v in candidates],
                         dtype=float)
        p_all = np.where(np.isfinite(p_all) & (p_all > 0), np.clip(p_all, 0.0, 1.0), prm['p_bar'])
        order = np.argsort(p_all * dV)[::-1]          # highest expected value first
        p = p_all[order]
    else:
        p = belief * prm['p_bar']
        order = np.argsort(dV)[::-1]
    a_star = optimal_apps(p, dV[order], app_cost(prm, wrkr.wage),
                          a_min=prm['a_min'], A_bar=prm['A_bar'])
    # Perceived probability that all a_star applications fail (read by model_fun_opt's duration record)
    wrkr.perceived_fail = float(np.prod(1.0 - np.broadcast_to(p, (len(order),))[:a_star]))
    return [candidates[k] for k in order[:a_star]], a_star, belief


#### Central-planner benchmark (u_search_rule = "planner") ####
# Each month the planner allocates the applications of every seeker: the unemployed and the employed
# who decided to search (OTJ search at the fixed 7% share, see model_fun_opt). With random hiring from
# the applicant pool (dumb_hire=False) a second application to a vacancy cannot raise its fill probability
# and a worker who wins two vacancies leaves one unfilled, so the efficient allocation is a one-to-one
# assignment: each seeker sends at most one application, each vacancy receives at most one.
# No reservation wages and no duration dependence: the planner values a match against the worker's
# previous wage (the wage of the last job held; for a new entrant, the entry wage draw).
#   feasible pair (i, v): rho_tilde_i[occ(v)] > 0 (any vacancy in a connected occupation); an employed
#                         seeker only moves for a raise (w_v > current wage)
#   'matches': priorities are the number of matches, then the unemployed win ties (wages play no role).
#              Weight 1 - e * employed, e < 1 / (min(rows, cols) + 1).
#   'surplus': priorities are the number of matches, then the number of unemployed matched, then total
#              surplus s = (w_v - w_prev_i) * rho_tilde_i[occ(v)]. An unemployed seeker can be matched below
#              the previous wage (negative surplus). Weight C1 + C2 * unemployed + s scaled to [0, 1].
# Solved as a maximum-weight assignment (scipy linear_sum_assignment), ties broken at random.
# Earlier versions with duration-dependent reservation wages as a hard constraint broke down in the ABM
# (wage ratchet: vacancies below every seeker's reservation wage went unfilled and, under the exogenous
# vacancy rule, blocked new ones; smoke test 2026-11-09: mean UER 14% / 49%), and surplus over the
# reservation wage without the unemployed priority gave vacancies to EE movers (mean UER 21%).

def planner_seeker(wrkr, employed, prm):
    """(worker, employed, previous wage) recorded when the worker searches (before separations that month).
    Clears this month's search outputs, which the occupation loop reads before the assignment."""
    wrkr.apps_sent = 0
    wrkr.d_wage_offer = np.nan
    return (wrkr, employed, wrkr.wage)

def planner_assign(seekers, vacancies_by_occ, net, prm):
    """Assign seekers to open vacancies one-to-one (see above) and submit the applications.
    Returns (applications from unemployed, applications from employed)."""
    from scipy.optimize import linear_sum_assignment
    for wrkr, _, _ in seekers:
        wrkr.apps_sent = 0
        wrkr.n_acceptable = 0
        wrkr.perceived_fail = np.nan
        wrkr.d_wage_offer = np.nan
    vac_list = [v for vs in vacancies_by_occ.values() for v in vs]
    if not seekers or not vac_list:
        return 0, 0
    wages = np.array([v.wage for v in vac_list], dtype=float)
    vocc = np.array([v.occupation_id for v in vac_list])
    order = random.sample(range(len(seekers)), len(seekers))   # random tie-breaking between seekers
    shape = (len(seekers), len(vac_list))
    F = np.zeros(shape, dtype=bool)        # feasible pairs
    S = np.zeros(shape)                    # surplus over the previous wage, (w_v - w_prev) * rho_tilde
    emp_row = np.zeros(shape[0], dtype=bool)
    for r, k in enumerate(order):
        wrkr, employed, w_prev = seekers[k]
        emp_row[r] = employed
        rho = _get_rho_tilde(net[wrkr.occupation_id])[vocc]
        F[r] = rho > 0
        if employed:
            F[r] &= wages > w_prev
        wrkr.n_acceptable = int((F[r] & (wages >= w_prev)).sum())   # feasible vacancies with no wage cut
        S[r] = (wages - w_prev) * rho
    n_max = min(shape)
    if prm['planner_objective'] == 'matches':
        W = F * (1.0 - (0.5 / (n_max + 1)) * emp_row[:, None])
    elif prm['planner_objective'] == 'surplus':
        s = S[F]
        lo, span = (s.min(), max(s.max() - s.min(), 1e-12)) if s.size else (0.0, 1.0)
        s01 = (S - lo) / span                    # feasible pairs' surplus scaled to [0, 1]
        # Lexicographic: total scaled surplus <= n_max < C2, so one more unemployed match always wins;
        # n_max * (C2 + 1) < C1, so one more match always wins
        C2 = n_max + 1.0
        C1 = (n_max + 1.0) * (C2 + 1.0)
        W = np.where(F, C1 + C2 * ~emp_row[:, None] + s01, 0.0)
    else:
        raise ValueError(f"Unknown planner_objective '{prm['planner_objective']}'")
    rows, cols = linear_sum_assignment(W, maximize=True)
    n_u = n_e = 0
    for r, c in zip(rows, cols):
        if W[r, c] <= 0:
            continue
        wrkr, employed, _ = seekers[order[r]]
        vac_list[c].applicants.append(wrkr)
        if employed:
            n_e += 1
        else:
            wrkr.apps_sent = 1
            n_u += 1
    return n_u, n_e


#### Limited planner (u_search_rule = "planner_limited") ####
# The planner sets how many applications each seeker sends and to which occupations, but not to which
# vacancy and not who is hired: within an occupation each application goes to a vacancy drawn at random
# (without replacement per seeker), and hiring is the model's own rule (each vacancy draws one applicant at
# random and fails if that applicant was already hired elsewhere this month). Directing applications to
# single vacancies would let the planner rebuild the one-to-one assignment, i.e. the full planner.
# Same seekers, feasibility and OTJ settings as the full planner: unemployed plus the fixed 7% share of
# employed; occupation o is feasible if rho_tilde_i[o] > 0; no reservation wages; an employed seeker only
# applies to vacancies paying more than the current wage.
# Budgets each month, kept separate so the planner cannot move effort between the unemployed and the employed
# (with one pooled budget the max-matches planner gave most applications to employed seekers):
# round(planner_apps_per_u * #unemployed seekers) for the unemployed, placed first, then
# round(planner_apps_per_e * #employed seekers) for the employed. 5.34 is the mean applications per unemployed
# seeker of the paper model (empirical_wg, fit_summary mean_apps_per_u); 1 is emp_apps.
# Objective: expected matches. Under urn-ball hiring an occupation with V vacancies and A applications fills
# F(A) = V (1 - exp(-A / V)) in expectation, and a match is lost when the drawn applicant was already hired
# elsewhere. The planner places the budget one application at a time where it adds the most expected
# matches, gain(i, o) = (1 - P_i) * [F_o(A_o + 1) - F_o(A_o)], with P_i the probability that seeker i already
# has an offer (updated with the per-application offer probability F_o(A_o) / A_o); unemployed seekers win
# ties. Gains only fall as applications are placed, so the greedy is solved with lazy evaluation; a re-checked
# gain within planner_lazy_tol (2%) of the best queued gain is accepted, which keeps the month's allocation
# to a few seconds at a cost of at most 2% in the gain of any single placement.
# The planner's model ignores that adding an application lowers the offer odds of earlier ones (P_i is not
# revised), which is the usual greedy approximation.

def planner_limited_assign(seekers, vacancies_by_occ, net, prm):
    """Allocate the month's application budget across seekers and occupations (see above) and submit the
    applications. Returns (applications from unemployed, applications from employed)."""
    for wrkr, _, _ in seekers:
        wrkr.apps_sent = 0
        wrkr.n_acceptable = 0
        wrkr.perceived_fail = np.nan
        wrkr.d_wage_offer = np.nan
    occ_ids = np.array(sorted(o for o, vs in vacancies_by_occ.items() if vs))
    if not seekers or occ_ids.size == 0:
        return 0, 0
    vac_by_col = [vacancies_by_occ[o] for o in occ_ids]
    wage_by_col = [np.array([v.wage for v in vs], dtype=float) for vs in vac_by_col]
    V = np.array([len(vs) for vs in vac_by_col], dtype=float)
    A = np.zeros_like(V)
    n_emp = sum(1 for _, e, _ in seekers if e)
    budgets = {False: int(round(prm['planner_apps_per_u'] * (len(seekers) - n_emp))),
               True: int(round(prm['planner_apps_per_e'] * n_emp))}
    tol = 1.0 - prm.get('planner_lazy_tol', 0.02)

    def dF(cols):
        Vc = V[cols]
        return Vc * np.exp(-A[cols] / Vc) * (1.0 - np.exp(-1.0 / Vc))

    # per seeker: feasible columns and the number of eligible vacancies in each (the per-occupation cap)
    feas, cap, cnt = [], [], []
    for wrkr, employed, w_prev in seekers:
        rho = _get_rho_tilde(net[wrkr.occupation_id])[occ_ids]
        cols = np.flatnonzero(rho > 0)
        if employed:
            c = np.array([int((wage_by_col[j] > w_prev).sum()) for j in cols], dtype=int)
        else:
            c = V[cols].astype(int)
            wrkr.n_acceptable = int(sum((wage_by_col[j] >= w_prev).sum() for j in cols))
        keep = c > 0
        feas.append(cols[keep])
        cap.append(c[keep])
        cnt.append(np.zeros(int(keep.sum()), dtype=int))
    weight = np.ones(len(seekers))
    P = np.zeros(len(seekers))

    def best(i):
        open_ = cnt[i] < cap[i]
        if not open_.any():
            return -1.0, -1
        k = np.flatnonzero(open_)
        g = dF(feas[i][k])
        top = np.flatnonzero(g >= g.max() * (1 - 1e-12))
        j = k[top[random.randrange(top.size)]]
        return weight[i] * (1.0 - P[i]) * g.max(), j

    for group in (False, True):              # unemployed first, then employed (they see the queues left)
        heap = []
        for i, (_, e, _) in enumerate(seekers):
            if e != group:
                continue
            g, j = best(i)
            if j >= 0:
                heapq.heappush(heap, (-g, random.random(), i))
        placed = 0
        while placed < budgets[group] and heap:
            _, _, i = heapq.heappop(heap)
            g, j = best(i)
            if j < 0:
                continue
            if heap and g < tol * -heap[0][0]:
                heapq.heappush(heap, (-g, random.random(), i))   # stale entry: re-queue with the current gain
                continue
            col = feas[i][j]
            A[col] += 1
            cnt[i][j] += 1
            P[i] = 1.0 - (1.0 - P[i]) * (1.0 - min(1.0, V[col] * (1.0 - np.exp(-A[col] / V[col])) / A[col]))
            placed += 1
            g, j = best(i)
            if j >= 0:
                heapq.heappush(heap, (-g, random.random(), i))

    n_u = n_e = 0
    for i, (wrkr, employed, w_prev) in enumerate(seekers):
        sent = 0
        for j, c in zip(feas[i], cnt[i]):
            if c == 0:
                continue
            pool = vac_by_col[j] if not employed else [v for v in vac_by_col[j] if v.wage > w_prev]
            for v in random.sample(pool, int(c)):
                v.applicants.append(wrkr)
            sent += int(c)
        if employed:
            n_e += sent
        else:
            wrkr.apps_sent = sent
            n_u += sent
    return n_u, n_e


#### Forward-looking limited planner (u_search_rule = "planner_fwd") ####
# The planner decides, for every unemployed worker, where to apply and how many applications to send; it does
# not decide who is hired (random hiring, the model's own rule) and does not act for the employed, whose
# search is unchanged and taken as given. Its values are McCall's: a job at wage w is worth (w - R_i) to
# worker i, scaled by the network weight of the job's occupation as in the McCall rule (rank_weight 'raw'),
# with R_i = r_o * previous wage from the 'realised' reservation wage (McCallRealised): expectations of future
# jobs are the recent past, with no foresight of demand. Negative values are never applied to, so a cutoff
# emerges without being imposed. What differs from McCall is the chance of being picked, which the planner
# knows from the applications it directs: at vacancy v, p_iv = 1 / (e_v + n_v + 1), with n_v the planner's
# other applications there and e_v the employed applicants expected from last month (mean per vacancy in the
# occupation). Each worker's expected value is McCall's calculation, applications ranked by p * value:
#     EV_i = sum_k s_k p_k g_k - c_i * #applications,   s_k = prod_{j<k} (1 - p_j),   c_i = kappa * w_i.
# The planner maximises the sum over the unemployed. Adding i at v lowers the chance of the others at v from
# 1/(e_v + n_v) to 1/(e_v + n_v + 1); EV_j is linear in p_jv, so the loss is exactly
#     L_v = sum_{j at v} s_jv (g_jv - B_jv) * [1/(e_v + n_v) - 1/(e_v + n_v + 1)],
# B_jv the value of j's later applications. Solved one worker at a time (others fixed, in random order),
# planner_fwd_sweeps rounds a month; worker i takes vacancy v (scanning by p * g) when s * p * g - L_v >= c_i,
# up to A_bar applications, at least a_min. The others' s and B are updated when they are next re-optimised.
# The 10% mistake rate applies when applications are submitted, as for every other rule.
# Below-R applications (planner_below_prob, the paper model's 15%): as McCall-all, each worker also applies to each
# vacancy below their break-even wage R in a random 30-draw sample (network-weighted, with replacement, as the
# paper model samples) with this probability. They are outside the planner's choice and not in its calculation, so
# McCall-all and the planner differ only in how the above-R applications are chosen.

def planner_fwd_assign(seekers, vacancies_by_occ, net, prm, mis_rate=0.0, gpool=None, submit=True):
    """Choose the unemployed seekers' applications (see above). Returns the number of applications.
    submit=False only chooses (data-month calibration); the sets are left on each worker as fwd_choice."""
    vac_list = [v for vs in vacancies_by_occ.values() for v in vs]
    for w in seekers:
        w.apps_sent = 0
        w.n_acceptable = 0
        w.perceived_fail = 1.0
        w.d_wage_offer = np.nan
        w.fwd_choice = []
    if not seekers or not vac_list:
        return 0
    W = np.array([v.wage for v in vac_list], dtype=float)
    O = np.array([v.occupation_id for v in vac_list])
    e = np.array([getattr(net[o], 'emp_apps_per_vac_last', 0.0) for o in O], dtype=float)
    n = np.zeros(W.size)
    D = np.zeros(W.size)
    cand = []
    for w in seekers:
        rw = _rank_weights(net[w.occupation_id], prm)
        R = mccall_R_for(net[w.occupation_id], w, prm)
        g = (W - R) * rw[O]
        idx = np.flatnonzero(g > 0)
        cand.append((idx, g[idx]))
        w.n_acceptable = int(idx.size)
        w.res_ratio = R / w.wage if w.wage > 0 else np.nan
    chosen = [None] * len(seekers)
    A_bar, a_min = prm['A_bar'], prm['a_min']
    for _ in range(int(prm['planner_fwd_sweeps'])):
        for i in random.sample(range(len(seekers)), len(seekers)):
            idx, g = cand[i]
            if idx.size == 0:
                continue
            if chosen[i] is not None:
                sel, d = chosen[i]
                n[sel] -= 1
                D[sel] -= d
            base = e[idx] + n[idx]
            p = 1.0 / (base + 1.0)
            with np.errstate(divide='ignore', invalid='ignore'):
                L = np.where(n[idx] > 0, D[idx] * (1.0 / np.maximum(base, 1e-12) - p), 0.0)
            pg = p * g
            order = np.argsort(-pg)
            c = app_cost(prm, seekers[i].wage)
            surv, pick = 1.0, []
            for k in order:
                if surv * pg[k] < c:
                    break                       # p * g only falls down the list and L >= 0
                if surv * pg[k] - L[k] >= c:
                    pick.append(k)
                    surv *= 1.0 - p[k]
                    if len(pick) >= A_bar:
                        break
            if not pick and a_min > 0:
                pick = [order[0]]
            pick = np.array(pick, dtype=int)
            pp, gg = p[pick], g[pick]
            s = np.concatenate(([1.0], np.cumprod(1.0 - pp)[:-1]))
            V = np.zeros(pick.size + 1)                # value from position k onward
            for k in range(pick.size - 1, -1, -1):
                V[k] = pp[k] * gg[k] + (1.0 - pp[k]) * V[k + 1]
            d = s * (gg - V[1:])
            sel = idx[pick]
            n[sel] += 1
            D[sel] += d
            chosen[i] = (sel, d)
    total = 0
    below_prob = prm.get('planner_below_prob', 0.0)
    pools = {}
    for i, w in enumerate(seekers):
        extra = []
        if below_prob > 0:
            o = w.occupation_id
            if o not in pools:
                pool, wts = [], []
                for d, wt in net[o].neigh_nonzero:
                    vs = vacancies_by_occ.get(d, [])
                    pool.extend(vs)
                    wts.extend([wt] * len(vs))
                pools[o] = (pool, wts)
            pool, wts = pools[o]
            if pool:
                R = mccall_R_for(net[o], w, prm)
                extra = [v for v in random.choices(pool, weights=wts, k=min(30, len(pool)))
                         if v.wage < R and random.random() < below_prob]
        sel = chosen[i][0] if chosen[i] is not None else np.empty(0, dtype=int)
        w.fwd_choice = [vac_list[j] for j in sel] + extra
        w.n_below_sent = len(extra)
        w.apps_sent = len(w.fwd_choice)
        if sel.size:
            w.perceived_fail = float(np.prod(1.0 - 1.0 / (e[sel] + n[sel])))
        total += w.apps_sent
        if submit:
            for v in w.fwd_choice:
                if mis_rate > 0 and gpool and random.random() < mis_rate:
                    random.choice(gpool).applicants.append(w)
                else:
                    v.applicants.append(w)
    return total


#### Worker search with the optimizing rules ####
def opt_search_and_apply(
    wrkr,
    net,
    vacancies_by_occ,
    disc,
    app_effort,
    wage_prefs,
    mis_rate: float = 0.10,
    unique_random: bool = False,
    global_pool_override=None,
    strict_reservation_wage: bool = False,
    below_resw_prob: float = 0.15,
    u_search_rule: str = 'empirical',
    opt_params=None
):
    MAX_VACS = 30
    wrkr_occ = wrkr.occupation_id

    # local-bindings for speed
    rand = random.random
    r_choice = random.choice
    r_sample = random.sample
    #neigh_probs = net[wrkr_occ].list_of_neigh_weights
    #occ_count = len(neigh_probs)

    # Build (vacancy, weight) pairs in one pass
    all_vacs = []
    weights = []
    
    # Compute reservation wage once if needed
    if wage_prefs:
        res_wage = wrkr.wage * reservation_wage(wrkr.time_unemployed, res_wage_dat)
    else:
        res_wage = np.nan


    for occ_id, occ_prob in net[wrkr_occ].neigh_nonzero:
        vacs = vacancies_by_occ.get(occ_id)
        if not vacs:
            continue
        all_vacs.extend(vacs)
        weights.extend([occ_prob] * len(vacs))

    # for occ_id, occ_prob in enumerate(neigh_probs):
    #     if occ_prob == 0:
    #         continue
    #     vacs = vacancies_by_occ.get(occ_id)
    #     if not vacs:
    #         continue
        
    #     # Include all vacancies (no filtering here yet)
    #     all_vacs.extend(vacs)
    #     weights.extend([occ_prob] * len(vacs))

    # Diagnostics: distinct vacancies found / acceptable this month (read by model_fun_opt's duration record)
    wrkr.n_found = 0
    wrkr.n_acceptable = 0
    wrkr.res_ratio = np.nan
    wrkr.n_below_sent = 0   # diagnostic: applications sent to below-reservation vacancies (the 15% rule)
    # Optimizing rules only: perceived probability that this month's applications all fail (set in
    # optimal_application_set; 1 if none are sent). NaN under the empirical rule, which has no beliefs.
    wrkr.perceived_fail = np.nan if u_search_rule == 'empirical' else 1.0
    if not all_vacs:
        wrkr.apps_sent = 0
        wrkr.d_wage_offer = np.nan
        return 0

    n_to_sample = min(MAX_VACS, len(all_vacs))

    # Sampling logic
    use_weights = not net[wrkr_occ].uniform_weights
    #use_weights = any(w != weights[0] for w in weights) if weights else False

    if use_weights:
        found_vacs = random.choices(all_vacs, weights=weights, k=n_to_sample)
    else:
        if n_to_sample == len(all_vacs):
            found_vacs = list(all_vacs)
        else:
            found_vacs = r_sample(all_vacs, k=n_to_sample)

    # Full information on offers (opt rules with full_offer_set=True, e.g. "mccall"): every vacancy in the
    # connected occupations instead of the 30-draw sample; found_w are their network weights, so the offer
    # distribution is the sample's expectation
    found_w = None
    sampled_vacs = found_vacs   # the 30-draw sample; McCall-all draws its below-R extras from it
    if u_search_rule != 'empirical' and (opt_params or {}).get('full_offer_set', False):
        found_vacs = list(all_vacs)
        found_w = weights

    wrkr.n_found = len({id(v) for v in found_vacs})
    wrkr.n_acceptable = wrkr.n_found

    if u_search_rule == 'mccall':
        # Rational-expectations benchmark: McCall reservation wage from this month's offers, last month's
        # job-finding rate in the worker's occupation and last month's separation rate (set in model_fun_opt)
        _prm = OPT_SEARCH_DEFAULTS if opt_params is None else {**OPT_SEARCH_DEFAULTS, **opt_params}
        _occ = net[wrkr_occ]
    if u_search_rule == 'mccall' and _prm['mccall_r_source'] in ('realised', 'offer_dist'):
        # 'offer_dist': R in pounds from the vacancy wage distribution of reachable occupations (mccall_offer_R);
        # 'realised': R = r_o x previous wage (McCallRealised). Set in model_fun_opt; the vacancies seen play no
        # part in R
        res_wage = mccall_R_for(_occ, wrkr, _prm)
    elif u_search_rule == 'mccall':
        if _prm.get('mccall_pick_weighted', False):
            # Offers weighted by the chance of actually getting each vacancy (last month's pick probability in
            # its occupation, as the "rational" rule uses), so hard-to-get vacancies count for less
            _pk = np.array([getattr(net[v.occupation_id], 'competition_last', np.nan) for v in found_vacs], dtype=float)
            _pk = np.where(np.isfinite(_pk) & (_pk > 0), np.clip(_pk, 0.0, 1.0), _prm['p_bar'])
            found_w = (np.ones(len(found_vacs)) if found_w is None else np.asarray(found_w, dtype=float)) * _pk
        _offers = np.array([v.wage for v in found_vacs], dtype=float)
        if _prm.get('mccall_offer_compress') is not None and _offers.size:
            # diagnostic: offers pulled toward their (weighted) mean by this share when computing R only
            _wq = np.ones(_offers.size) if found_w is None else np.asarray(found_w, dtype=float)
            _m = np.average(_offers, weights=_wq) if _wq.sum() > 0 else _offers.mean()
            _offers = _m + (1.0 - _prm['mccall_offer_compress']) * (_offers - _m)
        _delta = (_prm['mccall_delta_override'] if _prm.get('mccall_delta_override') is not None
                  else getattr(_occ, 'mccall_delta', _prm['mccall_delta0']))   # diagnostic override: R only
        res_wage = mccall_reservation_wage(wrkr.wage, _offers,
                                           getattr(_occ, 'mccall_lambda', _prm['mccall_lambda0']),
                                           _delta, _prm, weights=found_w)
        if _prm.get('mccall_fixed_ratio') is not None:
            # diagnostic: same search machinery, R fixed at a multiple of the previous wage
            res_wage = _prm['mccall_fixed_ratio'] * wrkr.wage
    # recorded only for rules that use a reservation wage (not the optimizing rules with use_res_wage=False)
    _uses_rw = u_search_rule == 'empirical' or (opt_params or {}).get('use_res_wage', True)
    wrkr.res_ratio = res_wage / wrkr.wage if wage_prefs and _uses_rw and wrkr.wage > 0 else np.nan

    # *** APPLY STRICT RESERVATION WAGE FILTER IF REQUESTED ***
    if wage_prefs and not np.isnan(res_wage) and strict_reservation_wage:
        found_vacs = [v for v in found_vacs if v.wage >= res_wage]
        
        # If no vacancies pass the filter, return early
        if not found_vacs:
            wrkr.apps_sent = 0
            wrkr.d_wage_offer = np.nan
            return 0

    # mean wage of sampled pool (after potential filtering)
    wages_iter = (v.wage for v in found_vacs)
    try:
        mean_wage_sampled = float(np.mean(list(wages_iter))) if found_vacs else 0.0
    except Exception:
        mean_wage_sampled = 0.0

    vsent = 0

    if disc:
        # *** Split vacancies into above/below reservation wage ***
        if wage_prefs and not np.isnan(res_wage) and not strict_reservation_wage:
            above_resw = []
            below_resw = []
            for v in found_vacs:
                v_wage = v.wage #getattr(v, "wage", 0.0)
                if v_wage >= res_wage:
                    above_resw.append(v)
                else:
                    below_resw.append(v)
        else:
            above_resw = found_vacs
            below_resw = []
        wrkr.n_acceptable = len({id(v) for v in above_resw})

        if u_search_rule != 'empirical':
            # *** OPTIMIZING BENCHMARK: A* from the marginal-benefit rule ***
            # Replaces the empirical effort draw and the risk-aversion offset.
            prm = OPT_SEARCH_DEFAULTS if opt_params is None else {**OPT_SEARCH_DEFAULTS, **opt_params}
            use_rw = prm.get('use_res_wage', True)
            if use_rw:
                assert wage_prefs and not np.isnan(res_wage), \
                    "optimizing search rules with use_res_wage need wage_prefs=True"
            # Weighted sampling is with replacement; never apply twice to one vacancy
            seen = set()
            pool = above_resw if use_rw else found_vacs
            candidates = [v for v in pool if not (id(v) in seen or seen.add(id(v)))]
            wrkr.n_acceptable = len(candidates)
            chosen_vacs, wrkr.A_star, wrkr.belief = optimal_application_set(
                wrkr, candidates, _rank_weights(net[wrkr_occ], prm), res_wage if use_rw else None,
                u_search_rule, prm, net=net)
        else:
            # Get neighbor weights for utility calculation
            neigh_weights = net[wrkr_occ].list_of_neigh_weights

            n_apps = applications_sent(wrkr.time_unemployed, app_effort, expectation=False)

            # *** MAIN APPLICATIONS: Only consider above-reservation vacancies ***
            available = len(above_resw)

            # Risk aversion adjustment
            if available < wrkr.risk_aversion + n_apps:
                if available <= wrkr.risk_aversion:
                    adjusted_start = 0
                    adjusted_n_apps = min(n_apps, available)
                else:
                    adjusted_start = max(0, available - n_apps)
                    adjusted_n_apps = min(n_apps, available - adjusted_start)
            else:
                adjusted_start = wrkr.risk_aversion
                adjusted_n_apps = n_apps

            want_k = adjusted_start + adjusted_n_apps

            # Rank and select from ABOVE reservation wage vacancies using util()
            # Use lambda to call util() with the right parameters
            len_neigh_weights = len(neigh_weights)
            def utility_key(v):
                v_wage = v.wage #getattr(v, "wage", 0.0)
                occ_w = neigh_weights[v.occupation_id] if v.occupation_id < len_neigh_weights else 0.0
                return util(wrkr.wage, v_wage, occ_w)

            top_k = heapq.nlargest(want_k, above_resw, key=utility_key) if want_k > 0 else []
            chosen_vacs = top_k[adjusted_start:adjusted_start + adjusted_n_apps]

        # *** Probabilistically add some below-reservation vacancies ***
        # (not for optimizing rules without a reservation wage: every vacancy was already a candidate)
        no_rw_rule = u_search_rule != 'empirical' and not (opt_params or {}).get('use_res_wage', True)
        # a McCall searcher never applies below R, unless mccall_soft (the paper model's 15% below-R applications)
        no_rw_rule = no_rw_rule or (u_search_rule == 'mccall' and not (opt_params or {}).get('mccall_soft', False))
        if (u_search_rule == 'mccall' and (opt_params or {}).get('full_offer_set', False)
                and wage_prefs and not np.isnan(res_wage)):
            # McCall-all sees every reachable vacancy; its below-R extras are drawn from the below-R vacancies of
            # the 30-draw sample, so the expected number of extras is the paper model's and does not grow with
            # the number of reachable vacancies
            below_resw = [v for v in sampled_vacs if v.wage < res_wage]
        if below_resw and wage_prefs and not np.isnan(res_wage) and not strict_reservation_wage and not no_rw_rule:
            # Each below-reservation vacancy has below_resw_prob chance of being applied to
            _n_main = len(chosen_vacs)
            for v in below_resw:
                if rand() < below_resw_prob:
                    chosen_vacs.append(v)
            wrkr.n_below_sent = len(chosen_vacs) - _n_main
        
        # apply to chosen vacancies
        gpool = global_pool_override
        append_to_applicants = lambda vac: vac.applicants.append(wrkr)

        for v in chosen_vacs:
            if mis_rate > 0 and rand() < mis_rate and gpool:
                random_vac = r_choice(gpool)
                append_to_applicants(random_vac)
            else:
                append_to_applicants(v)
            vsent += 1

    else:
        # when not disc, choose up to 4 random vacancies - median of data
        n_choice = min(len(found_vacs), 4)
        chosen_sample = found_vacs if n_choice == len(found_vacs) else r_sample(found_vacs, k=n_choice)
        
        gpool = global_pool_override
        append_to_applicants = lambda vac: vac.applicants.append(wrkr)

        for v in chosen_sample:
            if mis_rate > 0 and rand() < mis_rate and gpool:
                random_vac = r_choice(gpool)
                append_to_applicants(random_vac)
            else:
                append_to_applicants(v)
            vsent += 1

    # Set wrkr outputs
    wrkr.d_wage_offer = (mean_wage_sampled - res_wage) if disc else np.nan
    wrkr.apps_sent = vsent

    return vsent
