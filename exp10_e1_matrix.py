"""Experiment 10. E1 simulation matrix.

Runs the 82-cell E1 list. 77 cells
are Monte
Carlo with S = 10000; the 5 B1 cells are EXACT binomial enumeration of
the two-point law (shared radius r = 2/5) and the known-SE
corollary (z pinned at 49/25), with an S-replication Monte Carlo
cross-check riding inside the n = 16 cell.

Casting. One output row per (cell, arm, interval_variant). The default
interval variant is z. In every mean or binary cell with m0 in
{25, 50} the arms fg, fg_ridge and fg_composite additionally report
the t-quantile variants: tprim with df = m0/2 - 1
(PRIMARY for the primary decision, which itself is read only from the
core factorial and B5 rows at analysis time), tws with a
Welch-Satterthwaite df over the three variance components (component
dfs N-1, n-1, m0-1), and tm1 with df = m0 - 1 (both named sensitivity
variants). In the B6 cells the arms fg and fg_ridge additionally
report the bias-aware basic interval theta_hat +/- (z se + B) and
the sharper calibrated variant
bias_aware_sharp: theta_hat +/- se cv_alpha(B / se), the sharp
interval calibration, where cv_alpha(beta) is the unique c > 0 solving
Phi(c - beta) - Phi(-c - beta) = 1 - alpha (alpha =
0.05), found by monotone bisection on [z, z + 2 beta]. Both
bias-aware variants are bookkeeping on the same per-replication
theta_hat and se, so they add no random draws. All t quantiles come from
estimators.t_quantile (the pinned Cornish-Fisher rule).

Arms: gold_only, anchor_only, ppi, ppi_anchor,
ppi_pp, calib, rg and rg_anchor (binary cells only), fg, fg_l21,
fg_full, fg_ridge (PRIMARY tuned solve), fg_guard (the
est_fg_full3 min-of-four guard, a post-selection guard,
comparison only), fg_split (weights on
fold 1, estimate on fold 2), fg_crossfit (crossfit sharp
variance), fg_composite (composite selection rule with selection margin
n^(-1/4)), and fg_oracle (population-moment oracle weights from the
closed-form DGP moments, labeled oracle_reference). The OLS cells of
B9 use the ols_gold, ols_ppi, ols_fg sandwich estimators; the
mean-family arms are undefined there and are skipped.

Seeding, parallel-execution design. The
master seed is 20260707. Derived streams are pinned to
numpy default_rng(20260707) in the order the script constructs
them; for parallel execution over cells this script reads that rule
as numpy SeedSequence(20260707).spawn(82) with the 82 children
assigned to the cells in the fixed listing order (core factorial
first, then B1..B12 in listing order), one child
generator per cell. Cell results are therefore identical whatever the
value of --procs and whatever subset --cells selects. The B1 EXACT
cells consume their child seeds too; only the n = 16 child is used
(for the riding MC cross-check).

Outputs. results/e1_matrix.csv (full run) plus the sidecar
results/e1_matrix_header.txt with the reproducibility header: script
SHA-256, estimators.py SHA-256, seed, timestamp, S and
cell count. --smoke writes e1_matrix_smoke.csv, a --cells subset
writes e1_matrix_cells_<first>-<last>.csv, each with a matching
header sidecar, so partial runs never clobber the full-run file.
Per-row metrics: bias, coverage, MC standard error, median and max
half-width, tail ratio (max/median half-width), n_ok, and the
flags flag_coverage (coverage < 0.94) and flag_stability
(tail ratio > 5).

Flags: --smoke (S = 50, first cell of each slice), --cells i,j,k
(run the named cell ids), --procs P (multiprocessing over cells).

Run from the fgppi folder: python3 exp10_e1_matrix.py
"""
import csv
import hashlib
import sys
import time
from datetime import datetime, timezone
from fractions import Fraction
from math import comb, erf, exp, sqrt
from pathlib import Path

import numpy as np

from estimators import (
    Z, BOX_L, draw_mean_2knob, draw_binary, draw_ols,
    est_gold_only, est_anchor_only, est_ppi, est_ppi_anchor, est_ppi_pp,
    est_calib, est_rg, est_rg_anchor, est_fg, est_fg_l21, est_fg_full,
    est_fg_full3, est_fg_ridge, est_fg_crossfit, est_fg_composite,
    ols_gold, ols_ppi, ols_fg, t_quantile, _fg_Ab, _fg_ridge_solve,
    _fg_fold,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

MASTER_SEED = 20260707
S_FULL = 10000
S_SMOKE = 50
DESIGN = ("E1 simulation matrix, 82 cells "
          "(77 Monte Carlo, 5 exact enumeration)")

Q = 0.4
LN_SIGMA = 0.75
LN_MEAN = exp(LN_SIGMA ** 2 / 2.0)
LN_VAR = (exp(LN_SIGMA ** 2) - 1.0) * exp(LN_SIGMA ** 2)
Z_B1 = 1.96  # the corollary pins z = 49/25 exactly

VY = {"gauss": 1.0, "t3": 3.0, "lognormal": LN_VAR, "bern002": 0.02 * 0.98}
THETA_LAW = {"gauss": 0.0, "t3": 0.0, "lognormal": 0.0, "bern002": 0.02}

TVAR_ARMS = ("fg", "fg_ridge", "fg_crossfit", "fg_composite")
# fg_crossfit: the fold rule is crossfit plus t.
BA_ARMS = ("fg", "fg_ridge")
ARM_NOTE = {"fg_ridge": "primary_tuned_solve",
            "fg_guard": "post_selection_guard_comparison_only",
            "fg_oracle": "oracle_reference"}

FIELDS = ["cell_id", "cell_name", "slice", "kind", "law", "delta", "rho",
          "gam", "m0", "N", "n", "anchor", "anchor_sa", "anchor_bias",
          "kappa", "b_n", "bias_B", "mode", "sampling", "theta", "S",
          "exact", "arm", "arm_note", "interval_variant", "bias",
          "coverage", "mc_se", "hw_median", "hw_max", "tail_ratio",
          "n_ok", "flag_coverage", "flag_stability"]


# ------------------------------------------------------------------
# Closed-form population moments of the pinned DGP.
# draw_mean_2knob with q = 0.4, s_g = 1.0: Y ~ law, hard ~ Bern(q),
# B ~ Bern(q), w ~ N(0,1), eps ~ N(0,1), all independent,
# f = Y + hard (1.5 + w), g = Y + delta B + rho hard w + eps.
# Var(hard (1.5 + w)) = q (1.5^2 + 1) - (1.5 q)^2 = 3.25 q - 2.25 q^2.
# Var(rho hard w) = rho^2 q. Cov(f, g) = Var(Y) + rho q.
# ------------------------------------------------------------------

def mean_pop_moments(cell):
    vY = VY[cell["law"]]
    delta, rho = cell["delta"], cell["rho"]
    s_g2 = 1.0 + (LN_VAR if cell.get("g_lognormal") else 0.0)
    vf = vY + 3.25 * Q - 2.25 * Q * Q
    mode = cell.get("mode", "")
    if mode in ("singular", "g_eq_f"):
        vg, cfg = vf, vf
    elif mode == "near_singular":
        vg, cfg = vf + 0.01 ** 2, vf
    else:
        vg = vY + delta * delta * Q * (1.0 - Q) + rho * rho * Q + s_g2
        cfg = vY + rho * Q
    cag, caf, va = vY, vY, vY
    if cell.get("anchor") == "noisy":
        va = vY + cell["anchor_sa"] ** 2
    if mode == "a_eq_g":
        cag, caf, va = vg, cfg, vg
    return dict(vY=vY, vf=vf, vg=vg, cfg=cfg, cag=cag, caf=caf, va=va)


def binary_pop_moments(gam, theta0=0.3, q=0.4, p_g_hard=0.15,
                       p_g_easy=0.02, p_f_hard=0.30, p_f_easy=0.05):
    """Exact moments of draw_binary by enumerating the discrete atoms."""
    Ef = Eg = Efg = Eyf = Eyg = 0.0
    for y, py in ((0, 1.0 - theta0), (1, theta0)):
        for h, ph in ((0, 1.0 - q), (1, q)):
            pw1 = gam if h else 0.0
            flip_g = p_g_hard if h else p_g_easy
            flip_f = p_f_hard if h else p_f_easy
            # W = 1 branch: f = g = 1
            p = py * ph * pw1
            Ef += p
            Eg += p
            Efg += p
            Eyf += p * y
            Eyg += p * y
            # W = 0 branch: independent flips
            p0 = py * ph * (1.0 - pw1)
            ef = flip_f * (1 - y) + (1.0 - flip_f) * y
            eg = flip_g * (1 - y) + (1.0 - flip_g) * y
            Ef += p0 * ef
            Eg += p0 * eg
            Efg += p0 * ef * eg
            Eyf += p0 * y * ef
            Eyg += p0 * y * eg
    Ey = theta0
    return dict(vY=theta0 * (1.0 - theta0),
                vf=Ef * (1.0 - Ef), vg=Eg * (1.0 - Eg),
                cfg=Efg - Ef * Eg, cag=Eyg - Ey * Eg,
                caf=Eyf - Ey * Ef, va=theta0 * (1.0 - theta0))


def telescope_sd(mom, N, n, m0):
    """Population sd of the untuned telescope fg at the given sizes."""
    v_gf = mom["vf"] + mom["vg"] - 2.0 * mom["cfg"]
    v_ga = mom["vg"] + mom["va"] - 2.0 * mom["cag"]
    return sqrt(mom["vf"] / N + v_gf / n + v_ga / m0)


def oracle_lam(mom, N, n, m0):
    """Population-moment oracle weights of the three-contrast family.

    Population version of the plug-in system in estimators._fg_Ab. On
    a singular population system (the B3 and B4 degeneracies) the
    min-norm pseudoinverse solution is used and the arm stays a
    labeled reference.
    """
    vf, vg = mom["vf"], mom["vg"]
    cfg, cag, caf = mom["cfg"], mom["cag"], mom["caf"]
    A = np.array([
        [vf * (1.0 / N + 1.0 / n), -cfg / n, vf / N],
        [-cfg / n, vg * (1.0 / n + 1.0 / m0), cfg / m0],
        [vf / N, cfg / m0, vf * (1.0 / N + 1.0 / m0)],
    ])
    b = np.array([0.0, cag / m0, caf / m0])
    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > 1e12:
        return np.linalg.pinv(A, rcond=1e-10) @ b
    return np.linalg.solve(A, b)


# B2 pin: sigma_ref is the untuned telescope sd from the population
# moments at the B2 cell (base cell, N = 5000, n = 500, m0 = 100).
_B2_BASE = dict(law="gauss", delta=0.0, rho=1.25, anchor="exact")
SIGMA_REF = telescope_sd(mean_pop_moments(_B2_BASE), 5000, 500, 100)


# ------------------------------------------------------------------
# Fixed cell list in the canonical listing order. 82 cells total:
# 24 core + 5 B1 EXACT + 3 B2 + 4 B3 + 4 B4 + 12 B5 + 6 B6 + 4 B7
# + 2 B8 + 8 B9 + 8 B11 + 2 B12. gamma {0, 0.5, 1} means
# rho {0, 1.25, 2.5} everywhere except B9 (native gam carve-out).
# ------------------------------------------------------------------

def build_cells():
    base = dict(slice="", kind="mean", law="gauss", delta=0.0, rho=1.25,
                m0=100, N=5000, n=500, anchor="exact", sampling="disjoint",
                theta=0.0)
    cells = []

    def add(name, **kw):
        c = dict(base)
        c.update(kw)
        c["id"] = len(cells)
        c["name"] = name
        cells.append(c)

    # core factorial, 24 cells
    for delta in (0.0, 0.125):
        for rho in (0.0, 1.25, 2.5):
            for m0 in (25, 50, 100, 400):
                add(f"core_d{delta}_rho{rho}_m{m0}", slice="core",
                    delta=delta, rho=rho, m0=m0)
    # B1, 5 EXACT cells (two-point law, shared radius and known SE)
    for n1 in (6, 8, 10, 16, 25):
        add(f"B1_n{n1}", slice="B1", kind="b1", law="", delta="", rho="",
            m0="", N="", n=n1, anchor="", sampling="", theta=0.0)
    # B2, 3 cells, local bias b_n = kappa sigma_ref added to g
    for kappa in (0, 1, 2):
        add(f"B2_kappa{kappa}", slice="B2", kappa=kappa,
            b_n=kappa * SIGMA_REF)
    # B3, 4 cells, singular and near-singular tuning system, gamma 0
    for mode in ("singular", "near_singular"):
        for m0 in (25, 100):
            add(f"B3_{mode}_m{m0}", slice="B3", mode=mode, rho=0.0, m0=m0)
    # B4, 4 cells, zero variance components
    for mode in ("a_eq_g", "g_eq_f"):
        for m0 in (25, 100):
            add(f"B4_{mode}_m{m0}", slice="B4", mode=mode, m0=m0)
    # B5, 12 cells, outcome laws under heavy tails and skew
    for law in ("t3", "lognormal", "bern002"):
        for rho in (0.0, 2.5):
            for m0 in (25, 100):
                add(f"B5_{law}_rho{rho}_m{m0}", slice="B5", law=law,
                    rho=rho, m0=m0, theta=THETA_LAW[law])
    # B6, 6 cells, biased anchor with bias-aware intervals
    for da in (0.01, 0.05):
        for bb in (0.01, 0.02, 0.05):
            add(f"B6_da{da}_B{bb}", slice="B6", anchor="biased",
                anchor_bias=da, bias_B=bb)
    # B7, 4 cells, index-nested sampling
    for rho in (0.0, 2.5):
        for m0 in (25, 400):
            add(f"B7_rho{rho}_m{m0}", slice="B7", sampling="nested",
                rho=rho, m0=m0)
    # B8, 2 cells, N much smaller than n
    for rho in (0.0, 2.5):
        add(f"B8_rho{rho}", slice="B8", rho=rho, N=200, n=2000)
    # B9, 8 cells, win rate and OLS with the NATIVE gam (carve-out)
    for model in ("binary", "ols"):
        for gam in (0.0, 1.0):
            for m0 in (50, 400):
                add(f"B9_{model}_gam{gam}_m{m0}", slice="B9", kind=model,
                    law="", delta="", rho="", gam=gam, m0=m0,
                    theta=0.3 if model == "binary" else 0.5)
    # B11, 8 cells, unbiased noisy anchor
    for sa in (0.5, 1.0):
        for rho in (0.0, 2.5):
            for m0 in (25, 100):
                add(f"B11_sa{sa}_rho{rho}_m{m0}", slice="B11",
                    anchor="noisy", anchor_sa=sa, rho=rho, m0=m0)
    # B12, 2 cells, skewed gold error (centered lognormal added to eps_g)
    for m0 in (25, 100):
        add(f"B12_m{m0}", slice="B12", g_lognormal=True,
            mode="eps_g_lognormal", rho=0.0, m0=m0)

    assert len(cells) == 82, len(cells)
    return cells


CELLS = build_cells()
N_CELLS = len(CELLS)


# ------------------------------------------------------------------
# B1 exact enumeration. Two-point base construction: truth theta = 0,
# X in {-1/2 wp 4/5, 2 wp 1/5} (Var 1), R in {-1 wp 1/10, 1/9 wp 9/10}
# (Var 1/9), gold theta1 = 1 + Xbar, ppi theta2 = 1 + Rbar =
# 10(n - K)/(9n) with K = #(R = -1) ~ Binomial(n, 1/10).
# Shared radius r = 2/5; known-SE intervals theta_j +/- z sigma_j with
# z = 49/25 exactly, sigma1 = 1/sqrt(n), sigma2 = 1/(3 sqrt(n)).
# ------------------------------------------------------------------

def _binom_tail(n, k0, p):
    return sum(comb(n, k) * p ** k * (1 - p) ** (n - k)
               for k in range(max(k0, 0), n + 1))


def b1_exact_table():
    pR = Fraction(1, 10)
    pX2 = Fraction(1, 5)
    tab = {}
    for n in (6, 8, 10, 16, 25):
        # shared radius r = 2/5. Gold: |1 + Xbar| <= 2/5 needs
        # Xbar <= -3/5 < -1/2 = min Xbar, so coverage is 0 exactly.
        tab[(n, "shared_radius", "gold_only")] = Fraction(0)
        # PPI: theta2 <= 2/5 iff n - K <= floor(9n/25).
        k0 = n - (9 * n) // 25
        tab[(n, "shared_radius", "ppi")] = _binom_tail(n, k0, pR)
        # known SE. Gold covers iff 5k + n <= 2 z sqrt(n) with
        # k = #(X = 2); squared integer form 625 (5k+n)^2 <= 9604 n.
        cov_g = sum(comb(n, k) * pX2 ** k * (1 - pX2) ** (n - k)
                    for k in range(n + 1)
                    if 625 * (5 * k + n) ** 2 <= 9604 * n)
        tab[(n, "known_se", "gold_only")] = cov_g
        # PPI covers iff K >= n - floor(3 z sqrt(n)/10); the floor m
        # satisfies 62500 m^2 <= 21609 n in integer form.
        m = 0
        while 62500 * (m + 1) ** 2 <= 21609 * n:
            m += 1
        tab[(n, "known_se", "ppi")] = _binom_tail(n, n - m, pR)
    # pinned exact values (two-point triple and the known-SE corollary)
    assert tab[(6, "shared_radius", "ppi")] == Fraction(1270, 10 ** 6)
    assert tab[(8, "shared_radius", "ppi")] == Fraction(2341, 10 ** 8)
    assert tab[(10, "shared_radius", "ppi")] == Fraction(91216, 10 ** 10)
    assert tab[(16, "known_se", "ppi")] == Fraction(9865, 10 ** 16)
    assert tab[(16, "known_se", "gold_only")] == 0
    assert tab[(25, "known_se", "gold_only")] == 0
    return tab


def b1_cell_rows(cell, S, rng):
    tab = b1_exact_table()
    n1 = cell["n"]
    hw_of = {("shared_radius", "gold_only"): 0.4,
             ("shared_radius", "ppi"): 0.4,
             ("known_se", "gold_only"): Z_B1 / sqrt(n1),
             ("known_se", "ppi"): Z_B1 / (3.0 * sqrt(n1))}
    rows = []
    for mode in ("shared_radius", "known_se"):
        for arm in ("gold_only", "ppi"):
            cov = float(tab[(n1, mode, arm)])
            hw = hw_of[(mode, arm)]
            rows.append(make_row(cell, arm, "exact", bias=1.0,
                                 coverage=cov, mc_se=0.0, hw_median=hw,
                                 hw_max=hw, tail_ratio=1.0, n_ok=0,
                                 S=0, exact=1, mode=mode))
    if n1 == 16:
        # riding MC cross-check (S = 10000 at n = 16)
        X = np.where(rng.random((S, n1)) < 0.2, 2.0, -0.5)
        R = np.where(rng.random((S, n1)) < 0.1, -1.0, 1.0 / 9.0)
        th = {"gold_only": 1.0 + X.mean(axis=1),
              "ppi": 1.0 + R.mean(axis=1)}
        for mode in ("shared_radius", "known_se"):
            for arm in ("gold_only", "ppi"):
                hw = hw_of[(mode, arm)]
                covered = np.abs(th[arm]) <= hw
                cov = float(covered.mean())
                rows.append(make_row(cell, arm, "mc_check",
                                     bias=float(th[arm].mean()),
                                     coverage=cov,
                                     mc_se=sqrt(cov * (1 - cov) / S),
                                     hw_median=hw, hw_max=hw,
                                     tail_ratio=1.0, n_ok=S, S=S,
                                     exact=0, mode=mode))
    return rows


# ------------------------------------------------------------------
# Data generation. Core Gaussian cells call the pinned
# draw_mean_2knob directly; the B5/B12 law changes reproduce its draw
# order (hard, B, Y, w, eps) with Y or eps_g replaced as named.
# ------------------------------------------------------------------

def _law_draw(law, size, rng):
    if law == "gauss":
        return rng.standard_normal(size)
    if law == "t3":
        return rng.standard_t(3.0, size)
    if law == "lognormal":
        return rng.lognormal(0.0, LN_SIGMA, size) - LN_MEAN
    if law == "bern002":
        return (rng.random(size) < 0.02).astype(float)
    raise ValueError(law)


def draw_one(size, cell, rng):
    if cell["law"] == "gauss" and not cell.get("g_lognormal"):
        f, g, Y = draw_mean_2knob(size, cell["delta"], cell["rho"], rng,
                                  truth=True)
    else:
        hard = (rng.random(size) < Q).astype(float)
        Bc = (rng.random(size) < Q).astype(float)
        Y = _law_draw(cell["law"], size, rng)
        w = rng.standard_normal(size)
        f = Y + hard * (1.5 + w)
        g = (Y + cell["delta"] * Bc + cell["rho"] * hard * w
             + rng.normal(0.0, 1.0, size))
        if cell.get("g_lognormal"):
            g = g + rng.lognormal(0.0, LN_SIGMA, size) - LN_MEAN
    mode = cell.get("mode", "")
    if mode in ("singular", "g_eq_f"):
        g = f.copy()
    elif mode == "near_singular":
        g = f + rng.normal(0.0, 0.01, size)
    if cell.get("b_n"):
        g = g + cell["b_n"]
    return f, g, Y


def make_anchor(Y_a, g_a, cell, rng):
    if cell.get("mode") == "a_eq_g":
        return g_a.copy()
    if cell.get("anchor") == "biased":
        return Y_a + cell["anchor_bias"]
    if cell.get("anchor") == "noisy":
        return Y_a + rng.normal(0.0, cell["anchor_sa"], Y_a.size)
    return Y_a.copy()


def gen_mean(cell, rng):
    N, n, m0 = cell["N"], cell["n"], cell["m0"]
    if cell.get("sampling") == "nested":
        # index-nested: one pool of size N; L = first n of U,
        # A = first m0 of L
        f, g, Y = draw_one(N, cell, rng)
        a = make_anchor(Y[:m0], g[:m0], cell, rng)
        return dict(f_u=f, f_l=f[:n], g_l=g[:n],
                    f_a=f[:m0], g_a=g[:m0], a_a=a)
    f_u, _, _ = draw_one(N, cell, rng)
    f_l, g_l, _ = draw_one(n, cell, rng)
    f_a, g_a, Y_a = draw_one(m0, cell, rng)
    a = make_anchor(Y_a, g_a, cell, rng)
    return dict(f_u=f_u, f_l=f_l, g_l=g_l, f_a=f_a, g_a=g_a, a_a=a)


def gen_binary(cell, rng):
    N, n, m0, gam = cell["N"], cell["n"], cell["m0"], cell["gam"]
    f_u, _ = draw_binary(N, gam, rng)
    f_l, g_l = draw_binary(n, gam, rng)
    f_a, g_a, Y_a = draw_binary(m0, gam, rng, truth=True)
    return dict(f_u=f_u, f_l=f_l, g_l=g_l, f_a=f_a, g_a=g_a, a_a=Y_a)


def gen_ols(cell, rng):
    N, n, m0, gam = cell["N"], cell["n"], cell["m0"], cell["gam"]
    x_u, f_u, _ = draw_ols(N, gam, rng)
    x_l, f_l, g_l = draw_ols(n, gam, rng)
    x_a, f_a, g_a, Y_a = draw_ols(m0, gam, rng, truth=True)
    return dict(x_u=x_u, f_u=f_u, x_l=x_l, f_l=f_l, g_l=g_l,
                x_a=x_a, f_a=f_a, g_a=g_a, a_a=Y_a)


# ------------------------------------------------------------------
# Instrumented tuned arms. These reproduce estimators.py step for
# step (same helper calls in the same order, so the same floating
# point results) and additionally expose the three variance
# components (U, L, A) needed by the Welch-Satterthwaite variant.
# self_checks() asserts equality with the library entry points.
# ------------------------------------------------------------------

def _lam_parts(lam, f_u, f_l, g_l, f_a, g_a, a_a):
    l1, l2, l3 = lam
    t1 = f_l.mean() - f_u.mean()
    t2 = g_a.mean() - g_l.mean()
    t3 = f_a.mean() - f_u.mean()
    th = a_a.mean() - l1 * t1 - l2 * t2 - l3 * t3
    cU = (l1 + l3) ** 2 * f_u.var(ddof=1) / f_u.size
    cL = np.var(l2 * g_l - l1 * f_l, ddof=1) / f_l.size
    cA = np.var(a_a - l2 * g_a - l3 * f_a, ddof=1) / a_a.size
    var = max(cU + cL + cA, 1e-12)
    return th, np.sqrt(var), (cU, cL, cA)


def fg_parts(d):
    th, se = est_fg(d)
    cU = d["f_u"].var(ddof=1) / d["f_u"].size
    cL = np.var(d["g_l"] - d["f_l"], ddof=1) / d["f_l"].size
    cA = np.var(d["g_a"] - d["a_a"], ddof=1) / d["a_a"].size
    return th, se, (cU, cL, cA)


def ridge_parts(d):
    A, b = _fg_Ab(d)
    lam = np.clip(_fg_ridge_solve(A, b), -BOX_L, BOX_L)
    return _lam_parts(lam, d["f_u"], d["f_l"], d["g_l"],
                      d["f_a"], d["g_a"], d["a_a"])


def _fold_parts(d, first):
    n, m0 = d["f_l"].size, d["a_a"].size
    hl, ha = n // 2, m0 // 2
    if first:
        wl, wa = slice(0, hl), slice(0, ha)
        el, ea = slice(hl, None), slice(ha, None)
    else:
        wl, wa = slice(hl, None), slice(ha, None)
        el, ea = slice(0, hl), slice(0, ha)
    dw = dict(f_u=d["f_u"], f_l=d["f_l"][wl], g_l=d["g_l"][wl],
              f_a=d["f_a"][wa], g_a=d["g_a"][wa], a_a=d["a_a"][wa])
    A, b = _fg_Ab(dw, vf_from=d["f_l"][wl])
    lam = np.clip(_fg_ridge_solve(A, b), -BOX_L, BOX_L)
    th, se, comps = _lam_parts(lam, d["f_u"], d["f_l"][el], d["g_l"][el],
                               d["f_a"][ea], d["g_a"][ea], d["a_a"][ea])
    return th, se * se, comps, lam


def crossfit_parts(d):
    th1, v1, c1, lam1 = _fold_parts(d, True)
    th2, v2, c2, lam2 = _fold_parts(d, False)
    th = 0.5 * (th1 + th2)
    c12 = ((lam1[0] + lam1[2]) * (lam2[0] + lam2[2])
           * d["f_u"].var(ddof=1) / d["f_u"].size)
    var = 0.25 * (v1 + v2 + 2.0 * c12)
    # regroup by sample source for the Welch-Satterthwaite variant;
    # the shared-pool covariance rides in the U component
    compU = 0.25 * (c1[0] + c2[0] + 2.0 * c12)
    compL = 0.25 * (c1[1] + c2[1])
    compA = 0.25 * (c1[2] + c2[2])
    return th, np.sqrt(max(var, 1e-12)), (compU, compL, compA)


def composite_parts(d):
    A, b = _fg_Ab(d)
    lam_u = _fg_ridge_solve(A, b)
    rho = d["f_l"].size ** -0.25  # selection margin rho = n^(-1/4), full labeled sample
    if np.max(np.abs(lam_u)) + rho < BOX_L:
        lam = np.clip(lam_u, -BOX_L, BOX_L)
        return _lam_parts(lam, d["f_u"], d["f_l"], d["g_l"],
                          d["f_a"], d["g_a"], d["a_a"])
    return crossfit_parts(d)


def est_fg_split(d):
    th, var, _ = _fg_fold(d, True)
    return th, np.sqrt(var)


def ws_df(comps, N, n, m0):
    cU, cL, cA = comps
    tot = cU + cL + cA
    den = (cU * cU / (N - 1) + cL * cL / (n - 1) + cA * cA / (m0 - 1))
    if not np.isfinite(den) or den <= 0.0 or tot <= 0.0:
        return 1e12
    return tot * tot / den


def _phi(x):
    """Standard normal cdf."""
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def cv_alpha(beta):
    """Calibrated bias-aware critical value for the sharp interval.

    cv_alpha(beta) is the unique c > 0 solving
    H(c, beta) = Phi(c - beta) - Phi(-c - beta) = 1 - alpha at
    alpha = 0.05. H is strictly increasing in c, and the root is
    bracketed by z <= cv <= beta + z <= z + 2 beta, so a
    monotone bisection on [z, z + 2 beta] converges. cv_alpha(0) = z.
    Deterministic bookkeeping only; no random draws.
    """
    target = 0.95
    lo, hi = Z, Z + 2.0 * beta
    if beta <= 0.0:
        return Z
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _phi(mid - beta) - _phi(-mid - beta) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12:
            break
    return 0.5 * (lo + hi)


# ------------------------------------------------------------------
# Cell runner.
# ------------------------------------------------------------------

SIMPLE_MEAN_ARMS = [
    ("gold_only", est_gold_only), ("anchor_only", est_anchor_only),
    ("ppi", est_ppi), ("ppi_anchor", est_ppi_anchor),
    ("ppi_pp", est_ppi_pp), ("calib", est_calib),
    ("fg_l21", est_fg_l21), ("fg_full", est_fg_full),
    ("fg_guard", est_fg_full3), ("fg_split", est_fg_split),
]
BIN_EXTRA_ARMS = [("rg", est_rg), ("rg_anchor", est_rg_anchor)]
INSTR_ARMS = [("fg", fg_parts), ("fg_ridge", ridge_parts),
              ("fg_crossfit", crossfit_parts),
              ("fg_composite", composite_parts)]
OLS_ARMS = [("ols_gold", ols_gold), ("ols_ppi", ols_ppi),
            ("ols_fg", ols_fg)]


def make_row(cell, arm, variant, bias, coverage, mc_se, hw_median,
             hw_max, tail_ratio, n_ok, S, exact, mode=None):
    assert coverage == "" or 0.0 <= coverage <= 1.0
    return dict(
        cell_id=cell["id"], cell_name=cell["name"], slice=cell["slice"],
        kind=cell["kind"], law=cell.get("law", ""),
        delta=cell.get("delta", ""), rho=cell.get("rho", ""),
        gam=cell.get("gam", ""), m0=cell.get("m0", ""),
        N=cell.get("N", ""), n=cell.get("n", ""),
        anchor=cell.get("anchor", ""), anchor_sa=cell.get("anchor_sa", ""),
        anchor_bias=cell.get("anchor_bias", ""),
        kappa=cell.get("kappa", ""), b_n=cell.get("b_n", ""),
        bias_B=cell.get("bias_B", ""),
        mode=mode if mode is not None else cell.get("mode", ""),
        sampling=cell.get("sampling", ""), theta=cell.get("theta", ""),
        S=S, exact=exact, arm=arm, arm_note=ARM_NOTE.get(arm, ""),
        interval_variant=variant, bias=bias, coverage=coverage,
        mc_se=mc_se, hw_median=hw_median, hw_max=hw_max,
        tail_ratio=tail_ratio, n_ok=n_ok,
        flag_coverage="" if coverage == "" else int(coverage < 0.94),
        flag_stability="" if tail_ratio == "" else int(tail_ratio > 5.0))


def run_cell(cell, S):
    ss = np.random.SeedSequence(MASTER_SEED).spawn(N_CELLS)[cell["id"]]
    rng = np.random.default_rng(ss)
    if cell["kind"] == "b1":
        return b1_cell_rows(cell, S, rng)

    theta = cell["theta"]
    kind = cell["kind"]
    if kind == "ols":
        gen, simple, instr = gen_ols, OLS_ARMS, []
        or_lam = None
    else:
        gen = gen_binary if kind == "binary" else gen_mean
        simple = list(SIMPLE_MEAN_ARMS)
        if kind == "binary":
            simple = simple + BIN_EXTRA_ARMS
        instr = INSTR_ARMS
        mom = (binary_pop_moments(cell["gam"]) if kind == "binary"
               else mean_pop_moments(cell))
        or_lam = oracle_lam(mom, cell["N"], cell["n"], cell["m0"])

    tvar = kind in ("mean", "binary") and cell["m0"] in (25, 50)
    if tvar:
        tq_prim = t_quantile(cell["m0"] / 2.0 - 1.0)
        tq_m1 = t_quantile(cell["m0"] - 1.0)
    ba = cell["slice"] == "B6"

    keys = [(a, "z") for a, _ in simple + instr]
    if or_lam is not None:
        keys.append(("fg_oracle", "z"))
    if tvar:
        for a in TVAR_ARMS:
            keys += [(a, "tprim"), (a, "tws"), (a, "tm1")]
    if ba:
        keys += [(a, "bias_aware") for a in BA_ARMS]
        # sharper cv column for the bias-aware arms
        keys += [(a, "bias_aware_sharp") for a in BA_ARMS]
    acc = {k: [0.0, 0, 0, np.empty(S)] for k in keys}

    def rec(key, th, hw):
        if not (np.isfinite(th) and np.isfinite(hw)):
            return
        a = acc[key]
        a[3][a[2]] = hw
        a[0] += th
        a[1] += abs(th - theta) <= hw
        a[2] += 1

    for _ in range(S):
        d = gen(cell, rng)
        for name, fn in simple:
            th, se = fn(d)
            rec((name, "z"), th, Z * se)
        for name, fn in instr:
            th, se, comps = fn(d)
            rec((name, "z"), th, Z * se)
            if tvar and name in TVAR_ARMS:
                rec((name, "tprim"), th, tq_prim * se)
                rec((name, "tws"), th,
                    t_quantile(ws_df(comps, cell["N"], cell["n"],
                                     cell["m0"])) * se)
                rec((name, "tm1"), th, tq_m1 * se)
            if ba and name in BA_ARMS:
                rec((name, "bias_aware"), th, Z * se + cell["bias_B"])
                # sharp interval on the same estimates
                rec((name, "bias_aware_sharp"), th,
                    se * cv_alpha(cell["bias_B"] / se))
        if or_lam is not None:
            th, se, _ = _lam_parts(or_lam, d["f_u"], d["f_l"], d["g_l"],
                                   d["f_a"], d["g_a"], d["a_a"])
            rec(("fg_oracle", "z"), th, Z * se)

    rows = []
    for key in keys:
        arm, variant = key
        sum_th, covers, n_ok, hws = acc[key]
        if n_ok == 0:
            rows.append(make_row(cell, arm, variant, bias="", coverage="",
                                 mc_se="", hw_median="", hw_max="",
                                 tail_ratio="", n_ok=0, S=S, exact=0))
            continue
        cov = covers / n_ok
        hws = hws[:n_ok]
        med = float(np.median(hws))
        mx = float(hws.max())
        tail = mx / med if med > 0 else float("inf")
        rows.append(make_row(
            cell, arm, variant, bias=sum_th / n_ok - theta, coverage=cov,
            mc_se=sqrt(cov * (1.0 - cov) / n_ok), hw_median=med,
            hw_max=mx, tail_ratio=tail, n_ok=int(n_ok), S=S, exact=0))
    return rows


def _worker(args):
    idx, S = args
    t0 = time.time()
    rows = run_cell(CELLS[idx], S)
    return idx, rows, time.time() - t0


# ------------------------------------------------------------------
# Self checks, run before any cell: the B2 sigma_ref pin, the B1
# exact table pins, and exact agreement of the instrumented arms
# with the estimators.py entry points.
# ------------------------------------------------------------------

def self_checks():
    assert abs(SIGMA_REF - 0.14060) < 5e-6, SIGMA_REF
    b1_exact_table()
    rng = np.random.default_rng(12345)
    pairs = [(fg_parts, est_fg), (ridge_parts, est_fg_ridge),
             (crossfit_parts, est_fg_crossfit),
             (composite_parts, est_fg_composite)]
    for N, n, m0 in ((300, 80, 25), (200, 101, 24), (150, 60, 50)):
        for _ in range(20):
            f_u, _ = draw_mean_2knob(N, 0.125, 1.25, rng)
            f_l, g_l = draw_mean_2knob(n, 0.125, 1.25, rng)
            f_a, g_a, Y_a = draw_mean_2knob(m0, 0.125, 1.25, rng,
                                            truth=True)
            d = dict(f_u=f_u, f_l=f_l, g_l=g_l, f_a=f_a, g_a=g_a, a_a=Y_a)
            for wrap, lib in pairs:
                th_w, se_w, comps = wrap(d)
                th_l, se_l = lib(d)
                assert abs(th_w - th_l) <= 1e-10, (wrap, th_w, th_l)
                assert abs(se_w - se_l) <= 1e-10, (wrap, se_w, se_l)
                assert all(c >= 0.0 for c in comps)
    # the cv solver hits the calibration equation and bounds
    assert cv_alpha(0.0) == Z
    prev = Z
    for beta in (0.01, 0.1, 0.3562, 1.0, 3.0, 20.0):
        c = cv_alpha(beta)
        assert abs(_phi(c - beta) - _phi(-c - beta) - 0.95) < 1e-9, beta
        assert prev < c <= beta + Z + 1e-12, (beta, c)
        prev = c
    print("self checks passed: sigma_ref pin, B1 exact pins, "
          "instrumented arms match estimators.py, cv_alpha solves "
          "the calibration equation")


# ------------------------------------------------------------------
# Driver.
# ------------------------------------------------------------------

def parse_args(argv):
    smoke = "--smoke" in argv
    procs = 1
    cells = None
    for i, a in enumerate(argv):
        if a == "--procs":
            procs = int(argv[i + 1])
        if a == "--cells":
            cells = [int(x) for x in argv[i + 1].split(",")]
    return smoke, procs, cells


def smoke_subset():
    seen, ids = set(), []
    for c in CELLS:
        if c["slice"] not in seen:
            seen.add(c["slice"])
            ids.append(c["id"])
    return ids


def main(argv):
    smoke, procs, cells = parse_args(argv)
    S = S_SMOKE if smoke else S_FULL
    if cells is not None:
        subset = cells
        tag = f"_cells_{subset[0]}-{subset[-1]}"
    elif smoke:
        subset = smoke_subset()
        tag = "_smoke"
    else:
        subset = list(range(N_CELLS))
        tag = ""
    self_checks()

    t0 = time.time()
    done = {}
    jobs = [(i, S) for i in subset]
    if procs > 1:
        from multiprocessing import get_context
        with get_context("spawn").Pool(procs) as pool:
            for idx, rows, dt in pool.imap_unordered(_worker, jobs):
                done[idx] = rows
                print(f"cell {idx:2d} {CELLS[idx]['name']:28s} "
                      f"rows={len(rows):3d} {dt:6.1f}s")
    else:
        for job in jobs:
            idx, rows, dt = _worker(job)
            done[idx] = rows
            print(f"cell {idx:2d} {CELLS[idx]['name']:28s} "
                  f"rows={len(rows):3d} {dt:6.1f}s")

    all_rows = []
    for i in subset:
        all_rows.extend(done[i])

    def fmt(x):
        return f"{x:.10g}" if isinstance(x, float) else x

    csv_path = OUT / f"e1_matrix{tag}.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in all_rows:
            w.writerow({k: fmt(r[k]) for k in FIELDS})

    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est_sha = hashlib.sha256(
        (HERE / "estimators.py").read_bytes()).hexdigest()
    hdr_path = OUT / f"e1_matrix{tag}_header.txt"
    with open(hdr_path, "w") as fh:
        fh.write(
            f"script: {Path(__file__).name}\n"
            f"script_sha256: {sha}\n"
            f"estimators_py_sha256: {est_sha}\n"
            f"design: {DESIGN}\n"
            f"master_seed: {MASTER_SEED}\n"
            "seeding: numpy SeedSequence(20260707).spawn(82), one child "
            "per cell in the fixed cell-listing order\n"
            f"S: {S} (B1 cells EXACT enumeration; MC cross-check rides "
            f"in the B1 n=16 cell at the same S)\n"
            f"cells_total: {N_CELLS} (77 Monte Carlo + 5 B1 EXACT)\n"
            f"cells_run: {len(subset)} ids={subset}\n"
            f"sigma_ref_B2: {SIGMA_REF:.10g} (pin 0.14060)\n"
            f"rows: {len(all_rows)}\n"
            f"timestamp_utc: {datetime.now(timezone.utc).isoformat()}\n"
            f"numpy: {np.__version__}\n"
            f"python: {sys.version.split()[0]}\n")
    print(f"wrote {len(all_rows)} rows to {csv_path.name} and header "
          f"{hdr_path.name} in {time.time() - t0:.0f} seconds")


if __name__ == "__main__":
    main(sys.argv[1:])
