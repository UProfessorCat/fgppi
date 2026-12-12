"""Experiment 1. Simulation study over three estimand classes.

Six blocks. Block A sweeps the parameter gamma for the mean estimand.
Block B sweeps the anchor size. Block C sweeps the labeled sample
size. Block D covers win rates. Block E covers the regression slope.
Block F is one row, fg_t25, which the paper does not use. Blocks A
to D include the comparator arm ppi_anchor; A, B, and D also include
anchor_only.

Output goes to results/simulations.csv.
Run from the fgppi folder: python3 exp1_simulations.py
"""
import csv
import time
from pathlib import Path

import numpy as np

from estimators import (
    Z, draw_mean, draw_binary, draw_ols,
    est_gold_only, est_anchor_only, est_ppi, est_ppi_anchor, est_ppi_pp,
    est_calib, est_rg, est_rg_anchor, est_fg, est_fg_l21, est_fg_full,
    est_fg_full3, est_ppi_anchor_tuned, ols_gold, ols_ppi, ols_fg,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20260707
rng = np.random.default_rng(SEED)
rows = []
t0 = time.time()

MEAN_ESTS = {
    "gold_only": est_gold_only, "anchor_only": est_anchor_only,
    "ppi": est_ppi, "ppi_anchor": est_ppi_anchor, "ppi_pp": est_ppi_pp,
    "calib": est_calib, "fg": est_fg, "fg_l21": est_fg_l21,
    "fg_full": est_fg_full, "fg_full3": est_fg_full3,
    "ppi_anchor_tuned": est_ppi_anchor_tuned,
}
BIN_ESTS = dict(MEAN_ESTS, rg=est_rg, rg_anchor=est_rg_anchor)
OLS_ESTS = {"ols_gold": ols_gold, "ols_ppi": ols_ppi, "ols_fg": ols_fg}


def run_cell(block, drawer, ests, S, theta, meta):
    acc = {k: np.zeros(5) for k in ests}
    for _ in range(S):
        d = drawer()
        for k, fn in ests.items():
            th, se = fn(d)
            if not (np.isfinite(th) and np.isfinite(se)):
                continue
            a = acc[k]
            a[0] += th
            a[1] += th * th
            a[2] += Z * se
            a[3] += abs(th - theta) <= Z * se
            a[4] += 1
    for k, a in acc.items():
        n_ok = max(a[4], 1)
        mean_th = a[0] / n_ok
        sd = np.sqrt(max(a[1] / n_ok - mean_th ** 2, 0))
        cover = a[3] / n_ok
        rows.append(dict(meta, block=block, estimator=k,
                         bias=round(mean_th - theta, 4), sd=round(sd, 4),
                         hw=round(a[2] / n_ok, 4), coverage=round(cover, 4),
                         mc_se=round(np.sqrt(cover * (1 - cover) / n_ok), 4),
                         n_ok=int(a[4])))


def mean_drawer(gam, N, n, m0):
    def _d():
        f_u, _ = draw_mean(N, gam, rng)
        f_l, g_l = draw_mean(n, gam, rng)
        f_a, g_a, Y_a = draw_mean(m0, gam, rng, truth=True)
        return dict(f_u=f_u, f_l=f_l, g_l=g_l, f_a=f_a, g_a=g_a, a_a=Y_a)
    return _d


def bin_drawer(gam, N, n, m0):
    def _d():
        f_u, _ = draw_binary(N, gam, rng)
        f_l, g_l = draw_binary(n, gam, rng)
        f_a, g_a, Y_a = draw_binary(m0, gam, rng, truth=True)
        return dict(f_u=f_u, f_l=f_l, g_l=g_l, f_a=f_a, g_a=g_a, a_a=Y_a)
    return _d


def ols_drawer(gam, N, n, m0):
    def _d():
        x_u, f_u, _ = draw_ols(N, gam, rng)
        x_l, f_l, g_l = draw_ols(n, gam, rng)
        x_a, f_a, g_a, Y_a = draw_ols(m0, gam, rng, truth=True)
        return dict(x_u=x_u, f_u=f_u, x_l=x_l, f_l=f_l, g_l=g_l,
                    x_a=x_a, f_a=f_a, g_a=g_a, a_a=Y_a)
    return _d


N, n, m0, S = 5000, 500, 100, 2000

print("block A, mean estimand, co-error sweep")
for gam in [0.0, 0.25, 0.5, 0.75, 1.0]:
    run_cell("A", mean_drawer(gam, N, n, m0), MEAN_ESTS, S, 0.0,
             dict(estimand="mean", gamma=gam, N=N, n=n, m0=m0, S=S))

print("block B, anchor size sweep at gamma 0.5")
for m0_ in [25, 50, 100, 200, 400]:
    run_cell("B", mean_drawer(0.5, N, n, m0_),
             {k: MEAN_ESTS[k] for k in
              ("anchor_only", "ppi_anchor", "fg", "fg_l21", "fg_full", "fg_full3")},
             1500, 0.0, dict(estimand="mean", gamma=0.5, N=N, n=n, m0=m0_, S=1500))

print("block C, labeled size sweep at gamma 0.5")
for n_ in [200, 1000]:
    run_cell("C", mean_drawer(0.5, N, n_, 100),
             {k: MEAN_ESTS[k] for k in
              ("gold_only", "ppi", "ppi_anchor", "fg", "fg_full", "fg_full3")},
             1500, 0.0, dict(estimand="mean", gamma=0.5, N=N, n=n_, m0=100, S=1500))

print("block D, win rate, co-error sweep")
for gam in [0.0, 0.25, 0.5, 0.75, 1.0]:
    run_cell("D", bin_drawer(gam, N, n, m0), BIN_ESTS, S, 0.3,
             dict(estimand="winrate", gamma=gam, N=N, n=n, m0=m0, S=S))

print("block F, t quantile at anchor size 25")
from scipy.stats import t as tdist
TQ = tdist.ppf(0.975, 24)
drawer_f = mean_drawer(0.5, N, n, 25)
hit = np.zeros(3)
for _ in range(1500):
    d = drawer_f()
    th, se = est_fg(d)
    hit[0] += abs(th) <= TQ * se
    hit[1] += TQ * se
    hit[2] += 1
cov_f = hit[0] / hit[2]
rows.append(dict(estimand="mean", block="F", gamma=0.5, N=N, n=n, m0=25,
                 S=1500, estimator="fg_t25",
                 hw=round(hit[1] / hit[2], 4), coverage=round(cov_f, 4),
                 mc_se=round(np.sqrt(cov_f * (1 - cov_f) / hit[2]), 4),
                 n_ok=1500))

print("block E, regression slope, co-error sweep")
for gam in [0.0, 0.25, 0.5, 0.75, 1.0]:
    run_cell("E", ols_drawer(gam, N, n, m0), OLS_ESTS, 1500, 0.5,
             dict(estimand="ols_slope", gamma=gam, N=N, n=n, m0=m0, S=1500))

keys = ["estimand", "block", "gamma", "N", "n", "m0", "S", "estimator",
        "bias", "sd", "hw", "coverage", "mc_se", "n_ok"]
with open(OUT / "simulations.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k, "") for k in keys})
print(f"wrote {len(rows)} rows in {time.time() - t0:.0f} seconds")
