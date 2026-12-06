"""Estimators and data generators for the fallible gold PPI paper.

This file is the single library used by every experiment script.
All estimators share one interface. Each takes a dict of arrays and
returns a point estimate and a standard error.

Data dict keys:
  f_u  proxy values on the unlabeled pool, size N
  f_l  proxy values on the labeled sample, size n
  g_l  fallible gold labels on the labeled sample, size n
  f_a  proxy values on the anchor, size m0
  g_a  fallible gold labels on the anchor, size m0
  a_a  anchor labels, size m0

Naming used in the paper:
  gold_only    mean of g on the labeled sample
  anchor_only  mean of a on the anchor
  ppi          standard prediction powered inference, treats g as truth
  ppi_pp       PPI with the tuned power parameter lambda
  ppi_anchor   standard PPI that uses the anchor as its clean labeled
               sample and does not use g.
  calib        regression calibration of g on f, a common baseline
  rg           Rogan and Gladen correction with error rates measured
               against g. Binary data only.
  rg_anchor    Rogan and Gladen correction with error rates measured
               against a on the anchor. Binary data only.
  fg           fallible gold PPI, our simple estimator
  fg_l21       tuned version with lambda2 fixed at one
  fg_full      tuned version with both lambda parameters estimated
"""
import numpy as np

Z = 1.959963984540054


def draw_mean(size, gam, rng, q=0.4, m=1.5, s_g=1.0, truth=False):
    """Continuous mean model. The true mean is zero.

    A share q of items is hard. On hard items a shared shock w moves
    both the proxy and the gold label in the same direction. The knob
    gam sets how much of the shock the gold label inherits.
    """
    hard = (rng.random(size) < q).astype(float)
    Y = rng.standard_normal(size)
    w = rng.normal(m, 1.0, size)
    f = Y + hard * w
    g = Y + hard * (gam * w + rng.normal(0.0, s_g, size))
    return (f, g, Y) if truth else (f, g)


def draw_mean_2knob(size, delta, rho, rng, q=0.4, s_g=1.0, truth=False):
    """Mean model with two separate knobs.

    delta sets the directional bias of the gold label. rho sets the
    covariance between gold and proxy errors. The bias enters through
    a coin B that is independent of the difficulty indicator, so the
    two knobs are exactly orthogonal. The gold bias is q times delta
    and the error covariance is q times rho. The gold error variance
    still grows with both knobs, and the paper says so.
    """
    hard = (rng.random(size) < q).astype(float)
    B = (rng.random(size) < q).astype(float)
    Y = rng.standard_normal(size)
    w = rng.standard_normal(size)
    f = Y + hard * (1.5 + w)
    g = Y + delta * B + rho * hard * w + rng.normal(0.0, s_g, size)
    return (f, g, Y) if truth else (f, g)


def draw_binary(size, gam, rng, theta0=0.3, q=0.4, p_g_hard=0.15,
                p_g_easy=0.02, p_f_hard=0.30, p_f_easy=0.05, truth=False):
    """Binary model for win rates. The true rate is theta0.

    On hard items, with probability gam, both the annotator and the
    proxy report the same attractive answer one. Otherwise each side
    flips independently, with higher flip rates on hard items.
    """
    Y = (rng.random(size) < theta0).astype(float)
    hard = rng.random(size) < q
    W = (rng.random(size) < gam) & hard
    flip_g = np.where(hard, p_g_hard, p_g_easy)
    g = np.where(rng.random(size) < flip_g, 1.0 - Y, Y)
    g = np.where(W, 1.0, g)
    flip_f = np.where(hard, p_f_hard, p_f_easy)
    f = np.where(rng.random(size) < flip_f, 1.0 - Y, Y)
    f = np.where(W, 1.0, f)
    return (f, g, Y) if truth else (f, g)


def draw_ols(size, gam, rng, m=1.5, s_g=1.0, b0=1.0, b1=0.5, truth=False):
    """Regression model. The estimand is the slope b1.

    The chance that an item is hard grows with the covariate x, so the
    gold error is related to the regressor. This is the case where the
    slope estimate becomes biased.
    """
    x = rng.standard_normal(size)
    p_hard = 1.0 / (1.0 + np.exp(-x))
    hard = (rng.random(size) < p_hard).astype(float)
    Y = b0 + b1 * x + rng.standard_normal(size)
    w = rng.normal(m, 1.0, size)
    f = Y + hard * w
    g = Y + hard * (gam * w + rng.normal(0.0, s_g, size))
    return (x, f, g, Y) if truth else (x, f, g)


def est_gold_only(d):
    g = d["g_l"]
    return g.mean(), g.std(ddof=1) / np.sqrt(g.size)


def est_anchor_only(d):
    a = d["a_a"]
    return a.mean(), a.std(ddof=1) / np.sqrt(a.size)


def est_ppi(d):
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    rect = g_l - f_l
    th = f_u.mean() + rect.mean()
    se = np.sqrt(f_u.var(ddof=1) / f_u.size + rect.var(ddof=1) / f_l.size)
    return th, se


def est_ppi_anchor(d):
    """Standard PPI that treats the anchor as its clean labeled set.

    This baseline uses the anchor as its labeled sample and does not
    use the fallible-gold labels. It is valid because the anchor
    labels are trusted.
    """
    f_u, f_a, a_a = d["f_u"], d["f_a"], d["a_a"]
    rect = a_a - f_a
    th = f_u.mean() + rect.mean()
    se = np.sqrt(f_u.var(ddof=1) / f_u.size + rect.var(ddof=1) / f_a.size)
    return th, se


def _lam1_hat(d):
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    N, n = f_u.size, f_l.size
    return float(np.cov(f_l, g_l, ddof=1)[0, 1] / (f_u.var(ddof=1) * (1 + n / N)))


def est_ppi_pp(d):
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    N, n = f_u.size, f_l.size
    lam = _lam1_hat(d)
    r = g_l - lam * f_l
    th = lam * f_u.mean() + r.mean()
    se = np.sqrt(lam * lam * f_u.var(ddof=1) / N + r.var(ddof=1) / n)
    return th, se


def est_calib(d):
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    N, n = f_u.size, f_l.size
    vfl = f_l.var(ddof=1)
    beta = np.cov(f_l, g_l, ddof=1)[0, 1] / vfl
    alpha = g_l.mean() - beta * f_l.mean()
    th = alpha + beta * f_u.mean()
    resid = g_l - alpha - beta * f_l
    se = np.sqrt(resid.var(ddof=1) / n * (1 + (f_u.mean() - f_l.mean()) ** 2 / vfl)
                 + beta * beta * f_u.var(ddof=1) / N)
    return th, se


def est_fg(d):
    """Fallible gold PPI, the three-term telescope estimator. See Method."""
    f_u, f_l, g_l, g_a, a_a = d["f_u"], d["f_l"], d["g_l"], d["g_a"], d["a_a"]
    rect = g_l - f_l
    corr = g_a - a_a
    th = f_u.mean() + rect.mean() - corr.mean()
    se = np.sqrt(f_u.var(ddof=1) / f_u.size + rect.var(ddof=1) / f_l.size
                 + corr.var(ddof=1) / a_a.size)
    return th, se


def _fg_lam(d, l1, l2):
    f_u, f_l, g_l, g_a, a_a = d["f_u"], d["f_l"], d["g_l"], d["g_a"], d["a_a"]
    piece = l2 * g_l - l1 * f_l
    tail = a_a - l2 * g_a
    th = l1 * f_u.mean() + piece.mean() + tail.mean()
    se = np.sqrt(l1 * l1 * f_u.var(ddof=1) / f_u.size
                 + piece.var(ddof=1) / f_l.size + tail.var(ddof=1) / a_a.size)
    return th, se


def est_fg_l21(d):
    """Tuned version with lambda2 fixed at one.

    This version needs no moments from the anchor, which helps when
    the anchor is very small.
    """
    return _fg_lam(d, _lam1_hat(d), 1.0)


def est_fg_full(d):
    """Tuned version with both lambda parameters from plug in moments."""
    f_u, f_l, g_l, g_a, a_a = d["f_u"], d["f_l"], d["g_l"], d["g_a"], d["a_a"]
    N, n, m0 = f_u.size, f_l.size, a_a.size
    vf = f_u.var(ddof=1)
    cfg = np.cov(f_l, g_l, ddof=1)[0, 1]
    vg = g_l.var(ddof=1)
    cag = np.cov(a_a, g_a, ddof=1)[0, 1]
    A = np.array([[vf * (1 / N + 1 / n), -cfg / n],
                  [-cfg / n, vg * (1 / n + 1 / m0)]])
    b = np.array([0.0, cag / m0])
    try:
        l1, l2 = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        l1, l2 = 1.0, 1.0
    return _fg_lam(d, float(l1), float(l2))


def est_ppi_anchor_tuned(d):
    """Tuned PPI on the anchor alone.

    This is the sub family of the three contrast family with the
    first two weights fixed at zero. It uses the proxy as a control
    variate on the anchor but never touches the fallible gold
    sample. Comparing it with the full tuned version isolates how
    much the fallible gold bridge adds.
    """
    f_u, f_a, a_a = d["f_u"], d["f_a"], d["a_a"]
    N, m0 = f_u.size, a_a.size
    vf = f_u.var(ddof=1)
    caf = np.cov(a_a, f_a, ddof=1)[0, 1]
    denom = vf * (1 / N + 1 / m0)
    l3 = caf / m0 / denom if denom > 0 else 0.0
    th = a_a.mean() - l3 * (f_a.mean() - f_u.mean())
    var = (l3 ** 2 * vf / N
           + np.var(a_a - l3 * f_a, ddof=1) / m0)
    return th, np.sqrt(max(var, 1e-12))


def est_fg_full3(d):
    """Tuned version over three control variates.

    The three mean zero contrasts are f on L minus f on U, g on A
    minus g on L, and f on A minus f on U. Every fixed choice of the
    three weights gives a centered estimator; arbitrary same-data
    random weights need not be centered, and fold-local centering is
    a separate construction. Setting all weights to zero gives anchor
    only. Setting the first two to one gives plain FG-PPI. Setting
    only the third to one gives standard PPI run on the anchor. The
    guard selects, among the solved weights and the three fixed
    comparators, the candidate with the smallest estimated variance;
    this selection has no general domination or coverage guarantee.
    """
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    f_a, g_a, a_a = d["f_a"], d["g_a"], d["a_a"]
    N, n, m0 = f_u.size, f_l.size, a_a.size
    vf = f_u.var(ddof=1)
    cfg = np.cov(f_l, g_l, ddof=1)[0, 1]
    vg = g_l.var(ddof=1)
    cag = np.cov(a_a, g_a, ddof=1)[0, 1]
    caf = np.cov(a_a, f_a, ddof=1)[0, 1]
    A = np.array([
        [vf * (1 / N + 1 / n), -cfg / n, vf / N],
        [-cfg / n, vg * (1 / n + 1 / m0), cfg / m0],
        [vf / N, cfg / m0, vf * (1 / N + 1 / m0)],
    ])
    b = np.array([0.0, cag / m0, caf / m0])
    try:
        solved = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        solved = np.array([1.0, 1.0, 0.0])

    def honest_var(lam):
        l1, l2, l3 = lam
        return ((l1 + l3) ** 2 * vf / N
                + np.var(l2 * g_l - l1 * f_l, ddof=1) / n
                + np.var(a_a - l2 * g_a - l3 * f_a, ddof=1) / m0)

    # Guard: pick, among the solved weights and the three special
    # cases, the candidate with the smallest estimated variance. This
    # is a min-estimated-variance selection rule only, not a
    # stability or coverage guarantee.
    cands = [solved, np.array([1.0, 1.0, 0.0]),
             np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])]
    vars_ = [honest_var(c) for c in cands]
    l1, l2, l3 = cands[int(np.argmin(vars_))]
    t1 = f_l.mean() - f_u.mean()
    t2 = g_a.mean() - g_l.mean()
    t3 = f_a.mean() - f_u.mean()
    th = a_a.mean() - l1 * t1 - l2 * t2 - l3 * t3
    return th, np.sqrt(max(min(vars_), 1e-12))


def _rg_core(f_u, f_ref, ref):
    """Shared code for the two Rogan and Gladen corrections.

    The error rates of the proxy are measured against the reference
    labels ref. The corrected estimate uses the classic formula.
    """
    m1 = ref == 1
    n1, n0 = int(m1.sum()), int((~m1).sum())
    if n1 < 5 or n0 < 5:
        return np.nan, np.nan
    se_ = f_ref[m1].mean()
    sp_ = 1.0 - f_ref[~m1].mean()
    D = se_ + sp_ - 1.0
    if abs(D) < 0.05:
        return np.nan, np.nan
    p = f_u.mean()
    u = p + sp_ - 1.0
    th = u / D
    var = (p * (1 - p) / f_u.size) / D ** 2 \
        + ((D - u) / D ** 2) ** 2 * sp_ * (1 - sp_) / n0 \
        + (u / D ** 2) ** 2 * se_ * (1 - se_) / n1
    return th, np.sqrt(var)


def est_rg(d):
    """Correction with error rates measured against the fallible gold."""
    return _rg_core(d["f_u"], d["f_l"], d["g_l"])


def est_rg_anchor(d):
    """Correction with error rates measured against the anchor labels."""
    return _rg_core(d["f_u"], d["f_a"], d["a_a"])


def _design(x):
    return np.column_stack([np.ones_like(x), x])


def _sand_se1(Hinv, omegas):
    V = Hinv @ sum(omegas) @ Hinv
    return np.sqrt(V[1, 1])


def ols_gold(d):
    Xl = _design(d["x_l"])
    g = d["g_l"]
    n = g.size
    H = Xl.T @ Xl / n
    beta = np.linalg.solve(H, Xl.T @ g / n)
    e = g - Xl @ beta
    Om = (Xl * e[:, None]).T @ (Xl * e[:, None]) / n / n
    return beta[1], _sand_se1(np.linalg.inv(H), [Om])


def _ols_ppi_core(d, use_anchor):
    Xu, Xl = _design(d["x_u"]), _design(d["x_l"])
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    N, n = f_u.size, f_l.size
    H = Xu.T @ Xu / N
    b = Xu.T @ f_u / N + Xl.T @ (g_l - f_l) / n
    parts = []
    if use_anchor:
        Xa = _design(d["x_a"])
        g_a, a_a = d["g_a"], d["a_a"]
        m0 = a_a.size
        b = b + Xa.T @ (a_a - g_a) / m0
    beta = np.linalg.solve(H, b)
    e_u = f_u - Xu @ beta
    v1 = Xu * e_u[:, None]
    v1 = v1 - v1.mean(0)
    parts.append(v1.T @ v1 / N / N)
    v2 = Xl * (g_l - f_l)[:, None]
    v2 = v2 - v2.mean(0)
    parts.append(v2.T @ v2 / n / n)
    if use_anchor:
        v3 = Xa * (a_a - g_a)[:, None]
        v3 = v3 - v3.mean(0)
        parts.append(v3.T @ v3 / m0 / m0)
    return beta[1], _sand_se1(np.linalg.inv(H), parts)


def ols_ppi(d):
    return _ols_ppi_core(d, use_anchor=False)


def ols_fg(d):
    return _ols_ppi_core(d, use_anchor=True)


# ---------------------------------------------------------------------
# Tuned family-of-contrasts estimators.
# est_fg_full3 above is preserved verbatim as the post-selection guard,
# comparison only; it is not a recommended method. The
# recommended tuned solves below implement the ridge-plus-box tuned solve
# and the selection-safe composite.

RIDGE_C = 0.05
BOX_L = 2.0


def _fg_Ab(d, vf_from=None):
    """Moment matrix A and vector b of the three-contrast family.

    vf_from selects the sample whose f values estimate Var(f); the
    default is the unlabeled pool. Fold-local solves pass the fold's
    labeled half instead.
    """
    f_u, f_l, g_l = d["f_u"], d["f_l"], d["g_l"]
    f_a, g_a, a_a = d["f_a"], d["g_a"], d["a_a"]
    N, n, m0 = f_u.size, f_l.size, a_a.size
    vf = (f_u if vf_from is None else vf_from).var(ddof=1)
    cfg = np.cov(f_l, g_l, ddof=1)[0, 1]
    vg = g_l.var(ddof=1)
    cag = np.cov(a_a, g_a, ddof=1)[0, 1]
    caf = np.cov(a_a, f_a, ddof=1)[0, 1]
    A = np.array([
        [vf * (1 / N + 1 / n), -cfg / n, vf / N],
        [-cfg / n, vg * (1 / n + 1 / m0), cfg / m0],
        [vf / N, cfg / m0, vf * (1 / N + 1 / m0)],
    ])
    b = np.array([0.0, cag / m0, caf / m0])
    return A, b


def _fg_ridge_solve(A, b, c=RIDGE_C):
    """Fixed-ridge solve, Tikhonov floor c times the mean diagonal."""
    R = A + c * (np.trace(A) / 3.0) * np.eye(3)
    try:
        return np.linalg.solve(R, b)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(R) @ b


def _fg_point(lam, f_u, f_l, g_l, f_a, g_a, a_a):
    """Point estimate and variance of the family member lam on the
    given evaluation samples (the honest_var form)."""
    l1, l2, l3 = lam
    t1 = f_l.mean() - f_u.mean()
    t2 = g_a.mean() - g_l.mean()
    t3 = f_a.mean() - f_u.mean()
    th = a_a.mean() - l1 * t1 - l2 * t2 - l3 * t3
    var = ((l1 + l3) ** 2 * f_u.var(ddof=1) / f_u.size
           + np.var(l2 * g_l - l1 * f_l, ddof=1) / f_l.size
           + np.var(a_a - l2 * g_a - l3 * f_a, ddof=1) / a_a.size)
    return th, max(var, 1e-12)


def est_fg_ridge(d):
    """Primary tuned solve: same-data fixed-ridge plug-in with
    the weights box-projected onto [-BOX_L, BOX_L]^3.
    See Technical Supplement S6."""
    A, b = _fg_Ab(d)
    lam = np.clip(_fg_ridge_solve(A, b), -BOX_L, BOX_L)
    th, var = _fg_point(lam, d["f_u"], d["f_l"], d["g_l"],
                        d["f_a"], d["g_a"], d["a_a"])
    return th, np.sqrt(var)


def _fg_fold(d, first):
    """One cross-fit direction, fold-local:
    weight moments from the weight half of L and A only, Var(f) from f
    on that half of L; U enters the weight solve only as the design
    constant N. Evaluation on the other halves with the full U. The
    fold solve is ridged and boxed."""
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
    th, var = _fg_point(lam, d["f_u"], d["f_l"][el], d["g_l"][el],
                        d["f_a"][ea], d["g_a"][ea], d["a_a"][ea])
    return th, var, lam


def est_fg_crossfit(d):
    """Two-fold fold-local cross-fit with the sharp variance
    (the C12 fold covariance from the shared f mean on the
    unlabeled pool). See Technical Supplement S6."""
    th1, v1, lam1 = _fg_fold(d, True)
    th2, v2, lam2 = _fg_fold(d, False)
    th = 0.5 * (th1 + th2)
    c12 = ((lam1[0] + lam1[2]) * (lam2[0] + lam2[2])
           * d["f_u"].var(ddof=1) / d["f_u"].size)
    var = 0.25 * (v1 + v2 + 2.0 * c12)
    return th, np.sqrt(max(var, 1e-12))


def est_fg_composite(d):
    """Selection-safe composite, with selection
    margin rho = n^(-1/4) on the full labeled sample: PASS iff every
    unclipped ridge weight satisfies abs(weight) + n^(-1/4) < BOX_L,
    with n the full labeled sample
    size; on PASS use the same-data boxed-ridge pair, on FAIL fall
    back to the fold-local boxed cross-fit with the sharp variance.
    See Technical Supplement S6."""
    A, b = _fg_Ab(d)
    lam_u = _fg_ridge_solve(A, b)
    rho = d["f_l"].size ** -0.25
    if np.max(np.abs(lam_u)) + rho < BOX_L:
        lam = np.clip(lam_u, -BOX_L, BOX_L)
        th, var = _fg_point(lam, d["f_u"], d["f_l"], d["g_l"],
                            d["f_a"], d["g_a"], d["a_a"])
        return th, np.sqrt(var)
    return est_fg_crossfit(d)


def t_quantile(df):
    """Two-sided 0.975 t quantile, Cornish-Fisher approximation, for
    the t-interval arms. Runners supply df; E1 uses this rule for its
    prespecified small-anchor primary (t with m0/2 - 1 degrees of
    freedom), while the E2/E7 t variants are exploratory
    sensitivities."""
    g1 = (Z ** 3 + Z) / 4.0
    g2 = (5 * Z ** 5 + 16 * Z ** 3 + 3 * Z) / 96.0
    return Z + g1 / df + g2 / df ** 2
