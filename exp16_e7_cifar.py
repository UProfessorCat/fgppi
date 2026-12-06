"""Experiment 16 (E7). CIFAR-10N runner.

CIFAR-10N gives three independent human labels for every CIFAR-10
training image, plus the official CIFAR-10 label. The official label
is made by the dataset authors, outside the three annotators, so the
scored truth here is outside the crowd votes that form the fallible
gold and the proxy. The anchor is the official label and the estimand
is a share defined by that same official label, so the anchor equals
the estimand truth exactly. This is stated, not tested.

What the design pins, and where it lands in this file:

Role rotation. All six ordered (f, g) annotator pairs from
  {1, 2, 3}. Under a pair, f is the proxy annotator, g is the fallible
  gold annotator, a is the official label. Every pair is reported.

Codings. All ten per-class shares plus the animal share are
  reported; none is selected post hoc. Every per-class share is 0.10
  in balanced CIFAR-10, so all ten are rare cells (share < 0.15); the
  animal share is 0.60. Deer (class 4) is the pre-specified
  rare-class case and its tuned-arm undercoverage is reported.

Rare-outcome intervals. For the reference share arms
  (anchor_only and the gold-share arm gold_only) the Wilson score
  interval is PRIMARY; Clopper-Pearson exact and a nonparametric
  bootstrap (B = 2000, percentile) are named sensitivity columns; the
  normal Wald interval is carried as a comparison column so the
  Wilson-vs-Wald gap at rare cells is visible. The anchored family
  (fg, fg_ridge, fg_crossfit, fg_composite, post_selection_guard =
  est_fg_full3) keeps its telescope/sandwich SE with a Wald z
  interval, plus a t_primary variant at df = m0/2 - 1 = 39 (the
  fold rule), labeled exploratory because the t rule is a
  pre-specified primary only for m0 in {25, 50}.

Stratified-anchor arm. Strata follow the rotation: they are
  the CURRENT proxy annotator's ten label classes. The anchor budget
  m0 = 80 is allocated proportionally to the population stratum shares
  w_k (deterministic floor, remainder to the largest strata). The
  estimator is the inclusion-probability weighted mean
  sum_k w_k ybar_k with the standard stratified-sampling variance
  sum_k w_k^2 s_k^2 / m_{0,k}. Reported next to the simple-random
  anchor arm (anchor_only).

S = 2000 resampling replications; sizes N = 2000, n = 300,
  m0 = 80; per-anchor positive counts reported for every rare cell.

Outputs results/e7_cifar.csv, results/e7_cifar_summary.csv,
  results/e7_cifar_header.txt (the design summary and the
  script and estimators.py SHA-256 hashes).

Determinism. Each (rotation, coding) cell is its own task with its own
keyed streams default_rng([SEED, f_ann, g_ann, coding_id, salt]) so
--procs never changes any result. The bootstrap and stratified draws
use disjoint salts so the choice of B or of --smoke does not perturb
the main resampling stream.

Run from the fgppi folder:
  python3 exp16_e7_cifar.py            full run (6x11 cells, S 2000)
  python3 exp16_e7_cifar.py --smoke    2 rotations, animal/deer/plane, S 300
  python3 exp16_e7_cifar.py --procs 6
"""
import argparse
import csv
import hashlib
import multiprocessing
import sys
import time
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_dist

from estimators import (
    Z, t_quantile,
    est_gold_only, est_anchor_only,
    est_fg, est_fg_ridge, est_fg_crossfit, est_fg_composite, est_fg_full3,
)
from exp4_cifar10n import load_labels, ANIMALS

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

DESIGN = "E7 CIFAR-10N design"
MASTER_SEED = 20260707

N, n, m0 = 2000, 300, 80
S_FULL = 2000
S_SMOKE = 300
BOOT_B_FULL = 2000
BOOT_B_SMOKE = 500
ALPHA = 0.05

# fold t-rule: t with m0/2 - 1 degrees of freedom. At
# m0 = 80 this is t_39; the arm is exploratory because the
# t rule is a pre-specified primary only for m0 in {25, 50}.
T_PRIMARY_DF = m0 // 2 - 1
T_PRIMARY = t_quantile(T_PRIMARY_DF)

ANIMALS_L = sorted(ANIMALS)
CIFAR_CLASSES = ["plane", "auto", "bird", "cat", "deer", "dog", "frog",
                 "horse", "ship", "truck"]
ANIMAL_ID = 10  # coding_id for the animal share
RARE_CUT = 0.15

# all six ordered (proxy f, gold g) pairs from {1, 2, 3}
PAIRS = [(1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2)]

# reference share arms: Wilson primary, CP/bootstrap sensitivity,
# Wald comparison
REF_ARMS = {"anchor_only": est_anchor_only, "gold_only": est_gold_only}
REF_VARIANTS = ("wilson", "clopper_pearson", "bootstrap", "wald")

# anchored family: keeps its own SE, z primary + exploratory t
ANCH_ARMS = {
    "fg": est_fg,
    "fg_ridge": est_fg_ridge,
    "fg_crossfit": est_fg_crossfit,
    "fg_composite": est_fg_composite,
    "post_selection_guard": est_fg_full3,  # guard, comparison only
}
ANCH_VARIANTS = (("z", Z), ("t_primary", T_PRIMARY))

STRAT_ARM = "stratified_anchor"

FIELDS = ["rotation", "coding", "arm", "interval_variant", "coverage",
          "hw", "bias", "per_anchor_positives", "theta", "mc_se",
          "hw_max", "tail_ratio", "per_anchor_pos_min",
          "per_anchor_zero_frac", "n_ok", "S", "rare", "notes"]

SUM_FIELDS = ["coding", "arm", "interval_variant", "n_rotations",
              "cov_med", "cov_min", "cov_max", "hw_med", "bias_med",
              "per_anchor_pos_med", "theta", "rare"]

_LAB = None


def _init_worker():
    global _LAB
    if _LAB is None:
        _LAB = load_labels()


def rd(x, k=6):
    return round(float(x), k)


# ------------------------------------------------------------------
# Interval helpers for the binary reference share arms.
# ------------------------------------------------------------------

def wilson_ci(k, ntr, z=Z):
    """Wilson score interval for k successes out of ntr trials."""
    if ntr == 0:
        return 0.0, 1.0
    phat = k / ntr
    z2 = z * z
    denom = 1.0 + z2 / ntr
    center = (phat + z2 / (2.0 * ntr)) / denom
    half = (z / denom) * sqrt(phat * (1.0 - phat) / ntr
                              + z2 / (4.0 * ntr * ntr))
    return center - half, center + half


def wilson_ci_vec(k, ntr, z=Z):
    """Vectorized Wilson interval over an array of counts k."""
    phat = k / ntr
    z2 = z * z
    denom = 1.0 + z2 / ntr
    center = (phat + z2 / (2.0 * ntr)) / denom
    half = (z / denom) * np.sqrt(phat * (1.0 - phat) / ntr
                                 + z2 / (4.0 * ntr * ntr))
    return center - half, center + half


def cp_ci_vec(k, ntr, alpha=ALPHA):
    """Vectorized Clopper-Pearson exact interval over counts k. Uses
    the Beta-quantile form with the k = 0 and k = ntr endpoints set to
    the hard 0 / 1 bounds."""
    k = np.asarray(k, dtype=float)
    lo = np.where(k == 0, 0.0,
                  beta_dist.ppf(alpha / 2.0, np.maximum(k, 1),
                                ntr - k + 1.0))
    hi = np.where(k == ntr, 1.0,
                  beta_dist.ppf(1.0 - alpha / 2.0, k + 1.0,
                                np.maximum(ntr - k, 1)))
    return lo, hi


def boot_table(rng, ntr, ks, B):
    """Percentile bootstrap CI per distinct count k. For a binary
    sample the nonparametric bootstrap of the mean is exactly
    Binomial(ntr, k/ntr)/ntr, so we draw that directly (identical
    distribution to resampling the sample with replacement) once per
    distinct k and map back."""
    uk = np.unique(ks)
    p = (uk / ntr)[:, None] * np.ones((1, B))
    draws = rng.binomial(ntr, p) / ntr
    lo = np.percentile(draws, 2.5, axis=1)
    hi = np.percentile(draws, 97.5, axis=1)
    return {int(uk[i]): (lo[i], hi[i]) for i in range(uk.size)}


# ------------------------------------------------------------------
# Stratified-anchor design.
# ------------------------------------------------------------------

def proportional_alloc(w, total):
    """Proportional allocation of `total` anchor points to strata with
    shares w: deterministic floor, remainder handed to the largest
    strata (largest share w_k first, ties by lower index). Ambiguity
    resolved here: "largest strata" is read as the strata
    with the largest shares, not the largest fractional remainders."""
    raw = w * total
    base = np.floor(raw).astype(int)
    rem = total - int(base.sum())
    if rem > 0:
        order = np.argsort(-w, kind="stable")
        for i in range(rem):
            base[order[i]] += 1
    return base


def stratified_rep(rng, strata_idx, alloc, w, Yc):
    """One stratified-anchor replication. Strata are the proxy
    annotator's label classes; within stratum k we draw alloc[k] anchor
    points with replacement and read the official-label coding Yc. The
    estimator is sum_k w_k ybar_k with variance sum_k w_k^2 s_k^2 / m0k
    (strata with m0k < 2 cannot estimate s_k^2 and contribute 0 to the
    variance; proportional allocation keeps every CIFAR stratum near 8
    so this guard is not exercised in practice)."""
    est = 0.0
    var = 0.0
    for kk in range(10):
        mk = int(alloc[kk])
        if mk == 0:
            continue
        idx = strata_idx[kk]
        samp = idx[rng.integers(0, idx.size, mk)]
        y = Yc[samp]
        est += w[kk] * y.mean()
        if mk >= 2:
            var += w[kk] * w[kk] * y.var(ddof=1) / mk
    return est, var


# ------------------------------------------------------------------
# One (rotation, coding) cell.
# ------------------------------------------------------------------

def coding_arrays(clean, rf, rg, coding_id):
    if coding_id == ANIMAL_ID:
        Yc = np.isin(clean, ANIMALS_L).astype(float)
        gc = np.isin(rg, ANIMALS_L).astype(float)
        fc = np.isin(rf, ANIMALS_L).astype(float)
        return "animal", Yc, gc, fc
    c = coding_id
    return (CIFAR_CLASSES[c], (clean == c).astype(float),
            (rg == c).astype(float), (rf == c).astype(float))


def run_cell(task):
    """Return the list of output rows for one (rotation, coding) cell."""
    _init_worker()
    f_ann, g_ann, coding_id, S, B = task
    lab = _LAB
    clean = lab["clean_label"]
    rf = lab["random_label%d" % f_ann]   # proxy annotator f
    rg = lab["random_label%d" % g_ann]   # fallible gold annotator g
    U = clean.size
    coding, Yc, gc, fc = coding_arrays(clean, rf, rg, coding_id)
    theta = float(Yc.mean())
    rare = bool(theta < RARE_CUT)
    rotation = "f%d_g%d" % (f_ann, g_ann)

    # stratification follows the rotation: strata = proxy f's classes
    strata_idx = [np.flatnonzero(rf == kk) for kk in range(10)]
    w = np.array([ix.size / U for ix in strata_idx], dtype=float)
    alloc = proportional_alloc(w, m0)

    rng = np.random.default_rng([MASTER_SEED, f_ann, g_ann, coding_id, 0])
    rng_boot = np.random.default_rng(
        [MASTER_SEED, f_ann, g_ann, coding_id, 77])
    rng_strat = np.random.default_rng(
        [MASTER_SEED, f_ann, g_ann, coding_id, 88])

    # per-rep storage
    ref_phat = {name: np.full(S, np.nan) for name in REF_ARMS}
    ref_se = {name: np.full(S, np.nan) for name in REF_ARMS}
    ref_k = {name: np.zeros(S, dtype=int) for name in REF_ARMS}
    ref_ntr = {"anchor_only": m0, "gold_only": n}

    anch_th = {name: np.full(S, np.nan) for name in ANCH_ARMS}
    anch_se = {name: np.full(S, np.nan) for name in ANCH_ARMS}
    strat_th = np.full(S, np.nan)
    strat_se = np.full(S, np.nan)
    anchor_pos = np.zeros(S, dtype=int)

    for s in range(S):
        iu = rng.integers(0, U, N)
        il = rng.integers(0, U, n)
        ia = rng.integers(0, U, m0)
        d = dict(f_u=fc[iu], f_l=fc[il], g_l=gc[il],
                 f_a=fc[ia], g_a=gc[ia], a_a=Yc[ia])
        anchor_pos[s] = int(d["a_a"].sum())

        # reference share arms: store point, native SE, success count
        for name, fn in REF_ARMS.items():
            th, se = fn(d)
            ref_phat[name][s] = th
            ref_se[name][s] = se
        ref_k["anchor_only"][s] = int(d["a_a"].sum())
        ref_k["gold_only"][s] = int(d["g_l"].sum())

        # anchored family: own telescope/sandwich SE
        for name, fn in ANCH_ARMS.items():
            th, se = fn(d)
            if np.isfinite(th) and np.isfinite(se):
                anch_th[name][s] = th
                anch_se[name][s] = se

        # stratified-anchor arm (independent stratified draw)
        est_s, var_s = stratified_rep(rng_strat, strata_idx, alloc, w, Yc)
        strat_th[s] = est_s
        strat_se[s] = sqrt(max(var_s, 0.0))

    # per-anchor positive-count diagnostics for the cell
    pa_mean = float(anchor_pos.mean())
    pa_min = int(anchor_pos.min())
    pa_zero = float((anchor_pos == 0).mean())

    rows = []

    def emit(arm, variant, cover, hw, est_arr):
        cover = np.asarray(cover, dtype=float)
        hw = np.asarray(hw, dtype=float)
        est_arr = np.asarray(est_arr, dtype=float)
        ok = np.isfinite(hw) & np.isfinite(est_arr)
        nok = int(ok.sum())
        if nok == 0:
            return
        cov = float(cover[ok].mean())
        hw_ok = hw[ok]
        hw_med = float(np.median(hw_ok))
        hw_max = float(hw_ok.max())
        tail = float(hw_max / hw_med) if hw_med > 0 else float("nan")
        bias = float(np.mean(est_arr[ok]) - theta)
        mc = sqrt(cov * (1.0 - cov) / nok)
        notes = ""
        if rare and arm in ANCH_ARMS and variant == "z" and tail > 5.0:
            notes = "stability_tail_ratio_gt5"
        if rare and arm in REF_ARMS and variant == "wald" and cov < 0.94:
            notes = ("wald_undercover" if not notes
                     else notes + ";wald_undercover")
        rows.append(dict(
            rotation=rotation, coding=coding, arm=arm,
            interval_variant=variant, coverage=rd(cov, 4),
            hw=rd(hw_med), bias=rd(bias),
            per_anchor_positives=rd(pa_mean, 3), theta=rd(theta),
            mc_se=rd(mc, 4), hw_max=rd(hw_max), tail_ratio=rd(tail, 3),
            per_anchor_pos_min=pa_min, per_anchor_zero_frac=rd(pa_zero, 4),
            n_ok=nok, S=S, rare=int(rare), notes=notes))

    # reference arms: build all four interval variants (vectorized)
    for name in REF_ARMS:
        phat = ref_phat[name]
        se = ref_se[name]
        k = ref_k[name]
        ntr = ref_ntr[name]
        wlo, whi = wilson_ci_vec(k, ntr)
        clo, chi = cp_ci_vec(k, ntr)
        bt = boot_table(rng_boot, ntr, k, B)
        blo = np.array([bt[int(kk)][0] for kk in k])
        bhi = np.array([bt[int(kk)][1] for kk in k])
        dlo, dhi = phat - Z * se, phat + Z * se
        variants = {
            "wilson": (wlo, whi),
            "clopper_pearson": (clo, chi),
            "bootstrap": (blo, bhi),
            "wald": (dlo, dhi),
        }
        for var in REF_VARIANTS:
            lo, hi = variants[var]
            cover = (lo <= theta) & (theta <= hi)
            hw = (hi - lo) / 2.0
            emit(name, var, cover, hw, phat)

    # anchored family: z (primary) and exploratory t_primary
    for name in ANCH_ARMS:
        th = anch_th[name]
        se = anch_se[name]
        for var, crit in ANCH_VARIANTS:
            hw = crit * se
            cover = np.abs(th - theta) <= hw
            emit(name, var, cover, hw, th)

    # stratified-anchor arm: standard stratified variance, z interval
    hw = Z * strat_se
    cover = np.abs(strat_th - theta) <= hw
    emit(STRAT_ARM, "z", cover, hw, strat_th)

    return rows


# ------------------------------------------------------------------
# Summary across the six rotations.
# ------------------------------------------------------------------

def summarize(rows):
    groups = {}
    for r in rows:
        key = (r["coding"], r["arm"], r["interval_variant"])
        groups.setdefault(key, []).append(r)
    out = []
    for (coding, arm, var), sub in groups.items():
        cov = np.array([r["coverage"] for r in sub], dtype=float)
        hw = np.array([r["hw"] for r in sub], dtype=float)
        bias = np.array([r["bias"] for r in sub], dtype=float)
        pa = np.array([r["per_anchor_positives"] for r in sub], dtype=float)
        out.append(dict(
            coding=coding, arm=arm, interval_variant=var,
            n_rotations=len(sub), cov_med=rd(np.median(cov), 4),
            cov_min=rd(cov.min(), 4), cov_max=rd(cov.max(), 4),
            hw_med=rd(np.median(hw)), bias_med=rd(np.median(bias)),
            per_anchor_pos_med=rd(np.median(pa), 3),
            theta=sub[0]["theta"], rare=sub[0]["rare"]))
    order = {name: i for i, name in enumerate(
        list(REF_ARMS) + list(ANCH_ARMS) + [STRAT_ARM])}
    out.sort(key=lambda r: (r["coding"], order.get(r["arm"], 99),
                            r["interval_variant"]))
    return out


def write_header(path, tasks, S, B, procs):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    codings = sorted({t[2] for t in tasks})
    coding_names = [("animal" if c == ANIMAL_ID else CIFAR_CLASSES[c])
                    for c in codings]
    pairs = sorted({(t[0], t[1]) for t in tasks})
    lines = [
        "E7 CIFAR-10N runner, exp16_e7_cifar.py",
        "script sha256 %s" % sha(Path(__file__)),
        "estimators.py sha256 %s" % sha(HERE / "estimators.py"),
        "data CIFAR-10_human.pt sha256 %s"
        % sha(HERE / "data" / "CIFAR-10_human.pt"),
        "design %s" % DESIGN,
        "CIFAR-10N "
        "interval and stratified-variance rules pinned before any E7 run",
        "master seed %d" % MASTER_SEED,
        "sizes: N %d, n %d, m0 %d; S %d resampling replications per cell "
        "(canonical S = 2000); bootstrap B %d percentile" % (N, n, m0, S, B),
        "rotations: all six ordered (proxy f, gold g) pairs "
        "from {1,2,3} %s; anchor a = official label; anchor = estimand "
        "truth, stated not tested" % pairs,
        "codings: all ten per-class shares plus animal; every "
        "per-class share is 0.10 (< %.2f) so all ten are rare cells; "
        "animal is 0.60; deer (class 4) is the pre-specified "
        "rare-class case, its tuned-arm undercoverage reported"
        % RARE_CUT,
        "this run's codings: %s" % ", ".join(coding_names),
        "reference share arms %s: interval variants wilson "
        "(PRIMARY), clopper_pearson (sensitivity, Beta-quantile exact), "
        "bootstrap (sensitivity, B percentile; binary nonparametric "
        "bootstrap of the mean = Binomial(ntr, phat)/ntr, computed "
        "exactly), wald (comparison, phat +/- z*se). anchor_only uses "
        "the m0 anchor draw (ntr = %d), gold_only the labeled g sample "
        "(ntr = %d)" % (list(REF_ARMS), m0, n),
        "anchored family %s: keeps its telescope/sandwich SE; "
        "interval variants z (Wald primary) and t_primary (EXPLORATORY, "
        "t with df = m0/2 - 1 = %d = %.5f, the fold rule; "
        "exploratory because the t rule is a pre-specified primary "
        "only for m0 in {25,50}); "
        "post_selection_guard = est_fg_full3, the min-of-"
        "candidates guard, comparison only"
        % (list(ANCH_ARMS), T_PRIMARY_DF, T_PRIMARY),
        "stratified-anchor arm '%s': strata FOLLOW THE "
        "ROTATION (the current proxy annotator's ten label classes); "
        "anchor m0 allocated proportionally to population stratum shares "
        "w_k (deterministic floor, remainder to the largest strata by "
        "share); estimator sum_k w_k ybar_k with standard stratified "
        "variance sum_k w_k^2 s_k^2 / m0k; reported next to the simple-"
        "random anchor arm anchor_only" % STRAT_ARM,
        "stratified-anchor implementation notes: (1) 'remainder "
        "to the largest strata' read as the strata with the largest "
        "shares w_k (not largest fractional remainders), ties by lower "
        "class index, deterministic; (2) a stratum allocated m0k < 2 "
        "cannot estimate s_k^2 and contributes 0 to the stratified "
        "variance (proportional allocation keeps every CIFAR stratum "
        "near 8, so this is never triggered here); (3) the stratified "
        "estimator uses a z interval on its stratified SE (there is no "
        "standard Wilson form for a stratified mean); (4) the "
        "'stability rule rejects the Wald' fallback to Wilson applies to "
        "proportion arms; the anchored family emits real-valued "
        "estimates, so its Wald tail-ratio (max hw / median hw) is "
        "reported and flagged (note stability_tail_ratio_gt5) rather "
        "than given a Wilson interval",
        "per-anchor positive counts reported for every rare cell: "
        "per_anchor_positives (mean count in the m0 anchor draw), "
        "per_anchor_pos_min, per_anchor_zero_frac",
        "primary outcomes: empirical coverage of "
        "nominal 0.95 intervals, median half-width (column hw), max "
        "half-width (hw_max) and tail_ratio for stability, point bias",
        "determinism: each (rotation, coding) cell keyed by "
        "default_rng([%d, f_ann, g_ann, coding_id, salt]) with salt 0 "
        "(main resampling), 77 (bootstrap), 88 (stratified draw); "
        "--procs %d does not change any result" % (MASTER_SEED, procs),
        "cells this run: %d; numpy %s, scipy present, python %s"
        % (len(tasks), np.__version__, sys.version.split()[0]),
        "timestamp %s" % time.strftime("%Y-%m-%d %H:%M:%S"),
        "argv %s" % " ".join(sys.argv),
    ]
    path.write_text("\n".join(lines) + "\n")


def print_tail(rows):
    """Print the animal and deer codings and the Wilson-vs-Wald and
    stratified-vs-simple-random comparisons at the rare cells."""
    idx = {}
    for r in rows:
        idx[(r["rotation"], r["coding"], r["arm"],
             r["interval_variant"])] = r
    rotations = sorted({r["rotation"] for r in rows})

    for coding in ("animal", "deer"):
        present = [rt for rt in rotations
                   if any(r["coding"] == coding for r in rows
                          if r["rotation"] == rt)]
        if not present:
            continue
        print("\n=== coding %s ===" % coding)
        for rt in present:
            th = next(r["theta"] for r in rows
                      if r["rotation"] == rt and r["coding"] == coding)
            pa = next(r["per_anchor_positives"] for r in rows
                      if r["rotation"] == rt and r["coding"] == coding)
            print("  rotation %s  theta %.4f  per_anchor_positives %.2f"
                  % (rt, th, pa))
            for arm in (list(REF_ARMS) + list(ANCH_ARMS) + [STRAT_ARM]):
                vs = (REF_VARIANTS if arm in REF_ARMS
                      else ("z", "t_primary") if arm in ANCH_ARMS
                      else ("z",))
                parts = []
                for v in vs:
                    r = idx.get((rt, coding, arm, v))
                    if r is not None:
                        parts.append("%s cov %.3f hw %.4f"
                                     % (v, r["coverage"], r["hw"]))
                if parts:
                    print("    %-22s %s" % (arm, " | ".join(parts)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="verification mode: 2 rotations, animal/deer/"
                         "plane codings, S 300")
    ap.add_argument("--procs", type=int, default=1,
                    help="processes over (rotation, coding) cells")
    args = ap.parse_args()

    if args.smoke:
        pairs = [(1, 2), (2, 1)]
        codings = [ANIMAL_ID, 4, 0]  # animal, deer, plane
        S, B = S_SMOKE, BOOT_B_SMOKE
        tag = "_smoke"
    else:
        pairs = PAIRS
        codings = list(range(10)) + [ANIMAL_ID]
        S, B = S_FULL, BOOT_B_FULL
        tag = ""

    tasks = [(f, g, c, S, B) for (f, g) in pairs for c in codings]
    print("E7 CIFAR-10N: %d cells (%d rotations x %d codings), S %d, "
          "boot B %d, procs %d, %s"
          % (len(tasks), len(pairs), len(codings), S, B, args.procs,
             DESIGN))

    t0 = time.time()
    rows = []
    if args.procs > 1:
        with multiprocessing.Pool(args.procs,
                                  initializer=_init_worker) as p:
            for i, r in enumerate(p.imap_unordered(run_cell, tasks), 1):
                rows.extend(r)
                print("  cell %d/%d done (%.1fs)"
                      % (i, len(tasks), time.time() - t0))
    else:
        _init_worker()
        for i, task in enumerate(tasks, 1):
            rows.extend(run_cell(task))
            print("  cell %d/%d f%d_g%d %s done (%.1fs)"
                  % (i, len(tasks), task[0], task[1],
                     ("animal" if task[2] == ANIMAL_ID
                      else CIFAR_CLASSES[task[2]]), time.time() - t0))

    order_arm = {name: i for i, name in enumerate(
        list(REF_ARMS) + list(ANCH_ARMS) + [STRAT_ARM])}
    order_cod = {("animal" if c == ANIMAL_ID else CIFAR_CLASSES[c]): c
                 for c in range(11)}
    rows.sort(key=lambda r: (r["rotation"], order_cod.get(r["coding"], 99),
                             order_arm.get(r["arm"], 99),
                             r["interval_variant"]))

    row_path = OUT / ("e7_cifar%s.csv" % tag)
    with open(row_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    summ = summarize(rows)
    summ_path = OUT / ("e7_cifar_summary%s.csv" % tag)
    with open(summ_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUM_FIELDS)
        w.writeheader()
        w.writerows(summ)

    head_path = OUT / ("e7_cifar_header%s.txt" % tag)
    write_header(head_path, tasks, S, B, args.procs)

    print("\nwrote %s, %s, %s (%d rows, %.1fs)"
          % (row_path.name, summ_path.name, head_path.name, len(rows),
             time.time() - t0))
    print_tail(rows)


if __name__ == "__main__":
    main()
