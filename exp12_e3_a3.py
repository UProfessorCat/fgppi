"""Experiment 12. E3 A3 stress test.

The ChaosNLI split machinery (splitter, tie coin, leakage check, arm
key audit, billing constants) is imported from exp11_e2_strict; the
bias-aware sharp critical value cv_alpha is imported from
exp10_e1_matrix (the sharp interval calibrated solver); the CIFAR-10N
loading and the SummEval loading, judge cache and consensus
definition are imported from exp4_cifar10n and exp9_summeval.

Modules:

(a, b) DELTA MEASUREMENT + TOST. Per dataset, delta = E[a - Y] on the
baseline data; TOST at level 0.05 with the pre-specified
margins (ChaosNLI 0.0252, CIFAR-10N 0.0133, SummEval 0.0153). TOST
bounds reported as the 90 percent two-sided CI
delta_hat +/- z_0.95 se; equivalence passes iff that CI sits inside
[-margin, margin], which is exactly both one-sided level-0.05 tests
rejecting.
  ChaosNLI: delta_hat = mean over the 3113 items of (anchor-half
  majority e-indicator minus scoring-half majority e-indicator), per
  split, both orientations, over the 100 strict splits (split i seeds
  default_rng(20260707 + i), exp11 splitter). SE = item-level
  sd / sqrt(3113) per split. Cross-split median and p05/p95 in the
  summary.
  CIFAR-10N: unit = the 50000 images; anchor-role rotations
  annotator 1, 2, 3 against the official-label truth; the
  anchor = official case is delta = 0 by construction and is STATED,
  not tested (one STATED row). SE = sd / sqrt(50000). Primary coding
  animal share (the exp4 casting); all ten per-class codings
  ride as supplement rows.
  SummEval: unit = the 1600 items; three expert rotations (held-out
  expert binarized at >= 4 as anchor, mean of the remaining two
  >= 4 as Y, the exp9 consensus). Primary SE =
  item-level iid; sensitivity = article-cluster bootstrap B = 2000.

(c) INJECTION. Independent Bernoulli flips of POSITIVE anchor labels
only (1 to 0), flip probability delta_inj / mean(anchor) so the
induced bias is exactly minus delta_inj in expectation, delta_inj in
{0.01, 0.02, 0.05}. Flip stream default_rng([20260707, dataset_id,
delta_code, split_or_rotation]); the same rng
then continues into the resampling index draws of that
configuration, mirroring the exp11 continue-the-stream pattern.
Applied to each dataset's primary casting.

(d) NEGATIVE CONTROLS, exactly one per dataset: the dataset's own
fallible gold relabeled as the anchor (ChaosNLI the old SNLI/MNLI
label; CIFAR-10N annotator 1 as anchor with annotator 2 as proxy;
SummEval the binarized turker mean). Each runs the same TOST and
must FAIL equivalence; a control that passes is printed as
a control surprise and its row is kept, never hidden. The control's
coverage break is reported from the same resampling design with
plain z intervals.

(e) COVERAGE UNDER INJECTION. Arms anchor_only, fg, fg_ridge,
fg_crossfit, fg_composite; interval variants z (plain),
bias_aware_basic (theta_hat +/- (z se + B), the bias-aware basic
interval) and bias_aware_sharp (theta_hat +/- se cv_alpha(B / se),
the sharp interval calibration) with the band B matched to the
injected delta, B = delta_inj in {0.01, 0.02, 0.05}. S = 2000
resampling replications per configuration. Sizes: ChaosNLI N 2000 n
300 m0 80; CIFAR-10N N 2000 n 300 m0 80;
SummEval N 1000 n 300 m0 100. Coverage judged against the
UN-INJECTED estimand theta of the casting.

(f) OUTPUTS: results/e3_a3.csv, results/e3_a3_summary.csv
(cross-split and cross-rotation medians and bands),
results/e3_a3_header.txt with the design summary and the
SHA-256 of this script and of estimators.py.

Seed keys and casting conventions:
 - dataset_id in the seed key: chaosnli 1, cifar10n 2,
    summeval 3; delta_code = round(100 delta_inj) in {1, 2, 5}.
 - ChaosNLI reverse orientation: the exp11 tie coin key
    [split_seed, item_index, half_code] carries the ROLE code
    (0 anchor, 1 scoring) per the exp11 docstring, so the swapped
    orientation recomputes both half majorities with exp11's own
    half_majority under the swapped codes; vote halves and the
    leakage gate are unchanged.
 - The pinned injection rng draws one flip coin per universe item
    (universe order) and applies the flips where the anchor label is
    positive, then continues into the resampling draws.
 - CIFAR-10N injection and negative control use the exp4
    primary casting (proxy annotator 2, gold annotator 1, anchor
    official, animal coding); split_or_rotation = 0 in their seed
    keys. The annotator rotations enter only the (a) delta
    module.
 - ChaosNLI coverage rows use the roberta-large proxy (the paper's
    main-text proxy) as the primary casting; the forward orientation
    (anchor = first half of the split permutation) is the injected
    casting, identical to the exp11 prevalence block.
 - SummEval negative control: ONE control anchor (the binarized
    turker mean), evaluated against each of the three
    rotation estimands; the exp9 missing-judge rule is kept
    (non-parsing judge rows enter f as 0.0; the count is reported).
 - Auxiliary seed tags, disjoint from the delta codes {1, 2, 5}:
    negative-control resampling default_rng([20260707, dataset_id,
    7, split_or_rotation]); SummEval article-cluster bootstrap
    default_rng([20260707, 3, 77, rotation]).
 - Billing (ChaosNLI rows only): an anchor
    label costs its 50 anchor-half votes even after injection
    damage; the old label as control anchor costs 5 votes. Every
    arm in a row is handed the same data dict; the bill is
    recomputed from the arrays handed to each arm at every
    replication and asserted equal across arms and equal to the
    pinned value. The exp11 leakage check runs on every split.

Run from the fgppi folder:
  python3 exp12_e3_a3.py            full run
  python3 exp12_e3_a3.py --smoke    3 splits / 1 rotation, S 100
  python3 exp12_e3_a3.py --procs 6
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

from estimators import (
    Z,
    est_anchor_only, est_fg, est_fg_ridge, est_fg_crossfit,
    est_fg_composite,
)
import exp11_e2_strict as e2
from exp11_e2_strict import require, TrackingDict
from exp10_e1_matrix import cv_alpha
from exp4_cifar10n import load_labels, ANIMALS
import exp9_summeval as e9

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

DESIGN = "E3 A3 stress test design"
MASTER_SEED = 20260707
Z95 = 1.6448536269514722  # one-sided 0.95 normal quantile (TOST)
S_FULL = 2000
S_SMOKE = 100
N_SPLITS = 100
BOOT_B_FULL = 2000
BOOT_B_SMOKE = 200

# equivalence margins
MARGIN = {"chaosnli": 0.0252, "cifar10n": 0.0133, "summeval": 0.0153}
# injection grid; delta_code = round(100 delta_inj)
DELTA_INJ = (0.01, 0.02, 0.05)
# pre-specified band grid for the in-band bias-aware arm.
# B_total per finest-unit config = smallest grid value that is
# >= |delta_total|, delta_total = delta_baseline_hat + inj_realized.
BAND_GRID = (0.02, 0.05, 0.10, 0.20)
# dataset ids of the seed key
DATASET_ID = {"chaosnli": 1, "cifar10n": 2, "summeval": 3}
# auxiliary stream tags, disjoint from the delta codes {1, 2, 5}
CONTROL_TAG = 7
BOOT_TAG = 77

# design sizes per dataset
SIZES = {"chaosnli": (2000, 300, 80),
         "cifar10n": (2000, 300, 80),
         "summeval": (1000, 300, 100)}

# arms
ARMS = {
    "anchor_only": est_anchor_only,
    "fg": est_fg,
    "fg_ridge": est_fg_ridge,
    "fg_crossfit": est_fg_crossfit,
    "fg_composite": est_fg_composite,
}
ARM_NAMES = list(ARMS)
# plain-z coverage rows (negative-control blocks). Injection blocks
# use inj_cov_rows, which emits z plus the in-band/out-of-band
# bias-aware variants.
V_PLAIN = ("z",)

CIFAR_CLASSES = ["plane", "auto", "bird", "cat", "deer", "dog",
                 "frog", "horse", "ship", "truck"]

FIELDS = ["dataset", "block", "coding", "rotation", "split",
          "delta_inj", "B_band", "arm", "interval_variant",
          "delta_hat", "se", "margin", "tost_lo", "tost_hi",
          "tost_pass", "surprise", "inj_realized", "coverage",
          "mc_se", "hw_median", "n_ok", "theta", "S", "notes"]


def rd(x):
    return round(float(x), 6)


def base_row(**kw):
    r = {k: "" for k in FIELDS}
    r.update(kw)
    return r


def tost(delta_hat, se, margin):
    """Two one-sided tests at level 0.05. Returns the 90 percent CI
    (the TOST bounds) and the pass flag: pass iff the CI sits inside
    [-margin, margin], equivalent to both one-sided rejections."""
    lo = delta_hat - Z95 * se
    hi = delta_hat + Z95 * se
    return lo, hi, bool(lo >= -margin and hi <= margin)


def tost_row(dataset, block, coding, rotation, split, diff, theta,
             variant="tost_iid", se=None, notes=""):
    """One delta/TOST row from the item-level difference vector
    diff = a - Y (or a supplied se for the bootstrap sensitivity).
    A negative-control row that PASSES equivalence is flagged
    surprise = 1 and printed, never hidden."""
    diff = np.asarray(diff, dtype=float)
    d_hat = float(diff.mean())
    if se is None:
        se = float(diff.std(ddof=1) / sqrt(diff.size))
    m = MARGIN[dataset]
    lo, hi, ok = tost(d_hat, se, m)
    surprise = ""
    if block == "negative_control" and ok:
        surprise = 1
        print(f"CONTROL SURPRISE: negative control {dataset} "
              f"{rotation} split {split} PASSED equivalence "
              f"(delta_hat {d_hat:+.5f}, 90pct CI [{lo:+.5f}, "
              f"{hi:+.5f}], margin {m}); row kept")
    return base_row(dataset=dataset, block=block, coding=coding,
                    rotation=rotation, split=split,
                    interval_variant=variant, delta_hat=rd(d_hat),
                    se=rd(se), margin=m, tost_lo=rd(lo),
                    tost_hi=rd(hi), tost_pass=int(ok),
                    surprise=surprise, theta=rd(theta), notes=notes)


def bill_votes(d, a_cost):
    """Human votes billed for one ChaosNLI data dict; the anchor key
    costs a_cost per label (50 for an anchor-half majority, damaged
    or not; 5 for an old label used as the control anchor)."""
    per = dict(e2.VOTES_PER, a_a=a_cost)
    return sum(per[k] * d[k].size for k in d)


def coverage_block(rng, U, fb, gb, ab, S, N, n, m0, bill=None):
    """S resampling replications of every arm on one casting.

    Every arm is handed the same data dict. On the first replication
    a TrackingDict verifies each arm's key accesses against the
    exp11 ARM_KEYS declaration. When bill = (a_cost, expected), the
    vote bill is recomputed from the arrays handed to each arm at
    every replication and asserted equal across arms and equal to
    the pinned value (ChaosNLI rows).
    Returns the per-arm point and se arrays.
    """
    th = np.full((len(ARM_NAMES), S), np.nan)
    se = np.full((len(ARM_NAMES), S), np.nan)
    for s in range(S):
        iu = rng.integers(0, U, N)
        il = rng.integers(0, U, n)
        ia = rng.integers(0, U, m0)
        d = dict(f_u=fb[iu], f_l=fb[il], g_l=gb[il],
                 f_a=fb[ia], g_a=gb[ia], a_a=ab[ia])
        billed = []
        for j, name in enumerate(ARM_NAMES):
            if s == 0:
                dd = TrackingDict(d)
                t, e = ARMS[name](dd)
                require(dd.touched == e2.ARM_KEYS[name],
                        f"arm {name} key access drift")
                if bill is not None:
                    billed.append(bill_votes(dd, bill[0]))
            else:
                t, e = ARMS[name](d)
                if bill is not None:
                    billed.append(bill_votes(d, bill[0]))
            th[j, s], se[j, s] = t, e
        if bill is not None:
            require(len(set(billed)) == 1,
                    f"unequal vote bills in one E3 row: {billed}")
            require(billed[0] == bill[1],
                    f"E3 row bill {billed[0]} != pinned {bill[1]}")
    return th, se


def cov_rows(dataset, block, coding, rotation, split, th, se, theta,
             S, variants, dinj="", inj_real="", notes=""):
    """Coverage rows for every (arm, interval variant). The
    bias-aware band is matched to the injected delta, B = dinj."""
    rows = []
    for j, name in enumerate(ARM_NAMES):
        for vname in variants:
            ok = np.isfinite(th[j]) & np.isfinite(se[j])
            n_ok = int(ok.sum())
            if n_ok == 0:
                cover = mc = hw_med = float("nan")
            else:
                th_ok, se_ok = th[j][ok], se[j][ok]
                if vname == "z":
                    hw = Z * se_ok
                elif vname == "bias_aware_basic":
                    hw = Z * se_ok + dinj
                elif vname == "bias_aware_sharp":
                    hw = np.array([s_ * cv_alpha(dinj / s_)
                                   for s_ in se_ok])
                else:
                    raise ValueError(vname)
                cover = float((np.abs(th_ok - theta) <= hw).mean())
                mc = float(np.sqrt(cover * (1 - cover) / n_ok))
                hw_med = float(np.median(hw))
            rows.append(base_row(
                dataset=dataset, block=block, coding=coding,
                rotation=rotation, split=split, delta_inj=dinj,
                B_band=(dinj if vname != "z" and dinj != "" else ""),
                arm=name, interval_variant=vname,
                inj_realized=(rd(inj_real) if inj_real != "" else ""),
                coverage=rd(cover), mc_se=rd(mc),
                hw_median=rd(hw_med), n_ok=n_ok, theta=rd(theta),
                S=S, notes=notes))
    return rows


def _hw_band(kind, se_ok, B):
    """Half-width vector of one interval kind on the se sample. z is
    the plain interval; basic is the bias-aware basic interval
    (z se + B); sharp is the sharp interval calibration
    (se cv_alpha(B / se)). B is the band width."""
    if kind == "z":
        return Z * se_ok
    if kind == "basic":
        return Z * se_ok + B
    if kind == "sharp":
        return np.array([s_ * cv_alpha(B / s_) for s_ in se_ok])
    raise ValueError(kind)


def band_total(delta_total):
    """Smallest pre-specified grid value >= |delta_total|.
    Returns (B_total, in_range). If |delta_total| exceeds the top of
    the grid, returns the top value and in_range False, which the
    caller turns into a hard abort."""
    x = abs(delta_total)
    for b in BAND_GRID:
        if b >= x:
            return b, True
    return BAND_GRID[-1], False


def band_decision(dataset, coding, rotation, split, dinj, delta_base,
                  inj_real):
    """Finest-unit band decision for ONE injection config
    (dataset, coding, rotation, delta_inj, split). delta_total =
    delta_baseline_hat + inj_realized for THIS unit's own
    inj_realized; B_total from the grid; out_of_band iff the injected
    band B = delta_inj is smaller than the true |delta_total|. The
    per-row assertion B_total >= |delta_total| aborts the run on any
    violation (hard guarantee, also catches |delta_total| >
    max grid)."""
    delta_total = float(delta_base) + float(inj_real)
    B_total, in_range = band_total(delta_total)
    require(in_range and B_total + 1e-12 >= abs(delta_total),
            f"in-band violation: {dataset} {coding} {rotation} "
            f"split {split} dinj {dinj}: B_total {B_total} < "
            f"|delta_total| {abs(delta_total)}")
    return dict(dataset=dataset, coding=coding, rotation=rotation,
                split=split, dinj=dinj, delta_base=float(delta_base),
                inj_real=float(inj_real), delta_total=delta_total,
                B_total=B_total,
                out_of_band=bool(abs(delta_total) > dinj))


def inj_cov_rows(dataset, coding, rotation, split, th, se, theta, S,
                 dinj, inj_real, delta_base, notes=""):
    """Injection coverage rows for one finest-unit config.

    Emits, per arm: the plain z row and the B = delta_inj bias-aware
    pair (labeled _OUTOFBAND where |delta_total| > delta_inj, kept
    otherwise); then the in-band pair at B_total
    (bias_aware_basic_INBAND / _sharp_INBAND), whose band provably
    covers the true bias. Returns (rows, decision). ZERO new RNG:
    same th, se draws throughout.
    """
    dec = band_decision(dataset, coding, rotation, split, dinj,
                        delta_base, inj_real)
    B_in = dec["B_total"]
    suf = "_OUTOFBAND" if dec["out_of_band"] else ""
    dt_note = "delta_total=%.6f;B_total=%.2f" % (dec["delta_total"],
                                                 B_in)
    in_note = (notes + ";" if notes else "") + dt_note
    # (kind, B, variant_name, B_band_value, notes)
    specs = [
        ("z", None, "z", "", notes),
        ("basic", dinj, "bias_aware_basic" + suf, dinj, notes),
        ("sharp", dinj, "bias_aware_sharp" + suf, dinj, notes),
        ("basic", B_in, "bias_aware_basic_INBAND", B_in, in_note),
        ("sharp", B_in, "bias_aware_sharp_INBAND", B_in, in_note),
    ]
    rows = []
    for j, name in enumerate(ARM_NAMES):
        ok = np.isfinite(th[j]) & np.isfinite(se[j])
        n_ok = int(ok.sum())
        th_ok, se_ok = th[j][ok], se[j][ok]
        for kind, B, vname, bband, note in specs:
            if n_ok == 0:
                cover = mc = hw_med = float("nan")
            else:
                hw = _hw_band(kind, se_ok, B)
                cover = float((np.abs(th_ok - theta) <= hw).mean())
                mc = float(np.sqrt(cover * (1 - cover) / n_ok))
                hw_med = float(np.median(hw))
            rows.append(base_row(
                dataset=dataset, block="injection", coding=coding,
                rotation=rotation, split=split, delta_inj=dinj,
                B_band=bband, arm=name, interval_variant=vname,
                inj_realized=rd(inj_real), coverage=rd(cover),
                mc_se=rd(mc), hw_median=rd(hw_med), n_ok=n_ok,
                theta=rd(theta), S=S, notes=note))
    return rows, dec


def inject(rng, ab, dinj):
    """Injection on one anchor indicator vector: one flip
    coin per universe item in universe order, applied where the
    anchor label is positive, flip probability dinj / mean(ab), so
    the induced bias is exactly minus dinj in expectation."""
    p_pos = float(ab.mean())
    require(p_pos > 0.0, "injection needs positive anchor labels")
    q = dinj / p_pos
    require(q < 1.0, f"flip probability {q} out of range")
    coins = rng.random(ab.size) < q
    a_dam = ab.copy()
    a_dam[(ab == 1.0) & coins] = 0.0
    return a_dam, float(a_dam.mean() - ab.mean())


# ------------------------------------------------------------------
# ChaosNLI: per split, both orientations, control, injections.
# ------------------------------------------------------------------

def run_chaos_split(task):
    split_idx, S = task
    e2._load_universe()
    t0 = time.time()
    G = e2._G
    votes, gb, fbs, U = G["votes"], G["gb"], G["fbs"], G["U"]
    split_seed = MASTER_SEED + split_idx

    _, perms, a_int, s_int, ties_a, ties_s = e2.make_split(split_seed,
                                                           votes)
    e2.leakage_audit(split_seed, votes, perms, a_int, s_int)
    a_ind = (a_int == 0).astype(float)
    s_ind = (s_int == 0).astype(float)
    theta = float(s_ind.mean())
    ds, m = "chaosnli", MARGIN["chaosnli"]
    rows = []

    # (a) forward orientation: anchor = first half (exp11 roles)
    rows.append(tost_row(
        ds, "delta", "prevalence_e", "anchor_first_half", split_idx,
        a_ind - s_ind, theta,
        notes=f"ties_anchor={ties_a};ties_scoring={ties_s}"))

    # (a) reverse orientation: roles swapped, the tie
    # coin key keeps the ROLE code (0 anchor, 1 scoring), recomputed
    # with exp11's own half_majority on the unchanged vote halves
    a2 = np.empty(U, dtype=np.int64)
    s2 = np.empty(U, dtype=np.int64)
    ties_a2 = ties_s2 = 0
    for i in range(U):
        av = votes[i][perms[i][e2.HALF:]]
        sv = votes[i][perms[i][:e2.HALF]]
        lab_a, tie_a = e2.half_majority(av[:e2.K_VOTES], split_seed,
                                        i, 0)
        lab_s, tie_s = e2.half_majority(sv[:e2.K_VOTES], split_seed,
                                        i, 1)
        a2[i], s2[i] = lab_a, lab_s
        ties_a2 += tie_a
        ties_s2 += tie_s
    a2_ind = (a2 == 0).astype(float)
    s2_ind = (s2 == 0).astype(float)
    theta_rev = float(s2_ind.mean())
    rows.append(tost_row(
        ds, "delta", "prevalence_e", "anchor_second_half", split_idx,
        a2_ind - s2_ind, theta_rev,
        notes=f"ties_anchor={ties_a2};ties_scoring={ties_s2}"))

    # (d) negative control TOST: the old SNLI/MNLI label as anchor
    rows.append(tost_row(ds, "negative_control", "prevalence_e",
                         "old_label_anchor", split_idx, gb - s_ind,
                         theta))

    fb = fbs["roberta-large"]  # primary casting proxy
    N, n, m0 = SIZES[ds]

    # (d) negative control coverage: a = g = old label, 5 votes each
    rng_c = np.random.default_rng(
        [MASTER_SEED, DATASET_ID[ds], CONTROL_TAG, split_idx])
    exp_bill = 5 * n + 5 * m0 + 5 * m0
    th, se = coverage_block(rng_c, U, fb, gb, gb, S, N, n, m0,
                            bill=(5, exp_bill))
    rows += cov_rows(ds, "negative_control", "prevalence_e",
                     "old_label_anchor", split_idx, th, se, theta, S,
                     V_PLAIN)

    # (c, e) injections on the primary casting (forward orientation);
    # finest-unit band: delta_base = the forward delta of THIS
    # split (the anchor_first_half delta row above)
    d_base = float((a_ind - s_ind).mean())
    band_audit = []
    for dinj in DELTA_INJ:
        code = int(round(100 * dinj))
        rng_i = np.random.default_rng(
            [MASTER_SEED, DATASET_ID[ds], code, split_idx])
        a_dam, inj_real = inject(rng_i, a_ind, dinj)
        th, se = coverage_block(rng_i, U, fb, gb, a_dam, S, N, n, m0,
                                bill=(50, e2.ROW_BUDGET))
        irows, dec = inj_cov_rows(ds, "prevalence_e",
                                  "anchor_first_half", split_idx, th,
                                  se, theta, S, dinj, inj_real, d_base)
        rows += irows
        band_audit.append(dec)

    return dict(split=split_idx, theta=theta, rows=rows,
                ties_a=ties_a, ties_s=ties_s, band_audit=band_audit,
                elapsed=time.time() - t0)


# ------------------------------------------------------------------
# CIFAR-10N: rotations, stated row, control, injections.
# ------------------------------------------------------------------

def run_cifar(S):
    t0 = time.time()
    lab = load_labels()
    clean = lab["clean_label"]
    anns = [lab["random_label1"], lab["random_label2"],
            lab["random_label3"]]
    U = clean.size
    require(U == 50000, f"CIFAR-10N universe {U}, expected 50000")
    ds = "cifar10n"
    Yb = np.isin(clean, list(ANIMALS)).astype(float)
    theta = float(Yb.mean())
    rows = []

    # (a) anchor-role rotations against the official-label truth;
    # animal share primary, all ten class codings as supplement rows
    for j, rj in enumerate(anns, start=1):
        aj = np.isin(rj, list(ANIMALS)).astype(float)
        rows.append(tost_row(ds, "delta", "animal", f"annotator{j}",
                             "", aj - Yb, theta))
        for c, cname in enumerate(CIFAR_CLASSES):
            rows.append(tost_row(ds, "delta", cname, f"annotator{j}",
                                 "", (rj == c).astype(float)
                                 - (clean == c).astype(float),
                                 float((clean == c).mean()),
                                 notes="supplement"))

    # (a) the anchor = official case: delta = 0 by construction,
    # STATED, not tested
    rows.append(base_row(dataset=ds, block="stated", coding="animal",
                         rotation="official", delta_hat=0.0,
                         margin=MARGIN[ds], tost_pass="STATED",
                         theta=rd(theta),
                         notes="anchor=official is delta 0 by "
                               "construction; stated, not tested"))

    g1 = np.isin(anns[0], list(ANIMALS)).astype(float)
    f2 = np.isin(anns[1], list(ANIMALS)).astype(float)
    N, n, m0 = SIZES[ds]

    # (d) negative control: annotator 1 as anchor, annotator 2 proxy
    rows.append(tost_row(ds, "negative_control", "animal",
                         "annotator1_anchor", "", g1 - Yb, theta))
    rng_c = np.random.default_rng(
        [MASTER_SEED, DATASET_ID[ds], CONTROL_TAG, 0])
    th, se = coverage_block(rng_c, U, f2, g1, g1, S, N, n, m0)
    rows += cov_rows(ds, "negative_control", "animal",
                     "annotator1_anchor", "", th, se, theta, S,
                     V_PLAIN)

    # (c, e) injections on the exp4 primary casting
    # (proxy annotator 2, gold annotator 1, anchor official);
    # finest-unit band: anchor = official = truth, so
    # delta_base = 0 exactly (the STATED anchor=official case)
    d_base = 0.0
    band_audit = []
    for dinj in DELTA_INJ:
        code = int(round(100 * dinj))
        rng_i = np.random.default_rng(
            [MASTER_SEED, DATASET_ID[ds], code, 0])
        a_dam, inj_real = inject(rng_i, Yb, dinj)
        th, se = coverage_block(rng_i, U, f2, g1, a_dam, S, N, n, m0)
        irows, dec = inj_cov_rows(ds, "animal", "official", "", th,
                                  se, theta, S, dinj, inj_real, d_base)
        rows += irows
        band_audit.append(dec)
    print(f"cifar10n done in {time.time() - t0:.1f}s")
    return rows, band_audit


# ------------------------------------------------------------------
# SummEval: rotations, cluster bootstrap, control, injections.
# ------------------------------------------------------------------

def run_summeval(S, rotations, boot_B):
    t0 = time.time()
    items = e9.load_items()
    U = len(items)
    require(U == 1600, f"SummEval universe {U}, expected 1600")
    ds = "summeval"
    f_raw = e9.judge_scores(items)
    ok = ~np.isnan(f_raw)
    miss = int((~ok).sum())
    fb = (f_raw >= e9.THRESH).astype(float)
    fb[~ok] = 0.0  # exp9 missing rule
    gold = np.array([np.mean(it["turker"]) for it in items])
    gb = (gold >= e9.THRESH).astype(float)
    expert = np.array([it["expert"] for it in items], dtype=float)
    arts = np.array([it["uid"].split("::")[0] for it in items])
    uarts, inv = np.unique(arts, return_inverse=True)
    A = uarts.size
    N, n, m0 = SIZES[ds]
    note_miss = f"judge_missing={miss}"
    rows = []
    band_audit = []

    for r in rotations:
        ab = (expert[:, r] >= e9.THRESH).astype(float)
        others = (expert.sum(axis=1) - expert[:, r]) / 2.0
        Yb = (others >= e9.THRESH).astype(float)
        theta = float(Yb.mean())
        diff = ab - Yb
        rot = f"expert{r}"
        # finest-unit band: delta_base = the primary iid delta
        # of THIS rotation (the consistency_ge4 tost_iid delta row)
        d_base = float(diff.mean())

        # (a) primary iid SE row
        rows.append(tost_row(ds, "delta", "consistency_ge4", rot, "",
                             diff, theta, notes=note_miss))
        # (a) sensitivity: article-cluster bootstrap SE
        sums = np.bincount(inv, weights=diff, minlength=A)
        cnts = np.bincount(inv, minlength=A).astype(float)
        rng_b = np.random.default_rng(
            [MASTER_SEED, DATASET_ID[ds], BOOT_TAG, r])
        pick = rng_b.integers(0, A, (boot_B, A))
        d_boot = sums[pick].sum(axis=1) / cnts[pick].sum(axis=1)
        rows.append(tost_row(
            ds, "delta", "consistency_ge4", rot, "", diff, theta,
            variant="tost_cluster_boot",
            se=float(d_boot.std(ddof=1)),
            notes=f"article_cluster_bootstrap_B={boot_B};"
                  f"clusters={A};{note_miss}"))

        # (d) negative control: binarized turker mean as anchor,
        # one control anchor judged against each rotation estimand
        rows.append(tost_row(ds, "negative_control",
                             "consistency_ge4",
                             f"turker_anchor_vs_{rot}", "", gb - Yb,
                             theta))
        rng_c = np.random.default_rng(
            [MASTER_SEED, DATASET_ID[ds], CONTROL_TAG, r])
        th, se = coverage_block(rng_c, U, fb, gb, gb, S, N, n, m0)
        rows += cov_rows(ds, "negative_control", "consistency_ge4",
                         f"turker_anchor_vs_{rot}", "", th, se,
                         theta, S, V_PLAIN, notes=note_miss)

        # (c, e) injections per rotation (rotation in the seed key)
        for dinj in DELTA_INJ:
            code = int(round(100 * dinj))
            rng_i = np.random.default_rng(
                [MASTER_SEED, DATASET_ID[ds], code, r])
            a_dam, inj_real = inject(rng_i, ab, dinj)
            th, se = coverage_block(rng_i, U, fb, gb, a_dam, S, N, n,
                                    m0)
            irows, dec = inj_cov_rows(ds, "consistency_ge4", rot, "",
                                      th, se, theta, S, dinj, inj_real,
                                      d_base, notes=note_miss)
            rows += irows
            band_audit.append(dec)
    print(f"summeval done in {time.time() - t0:.1f}s "
          f"(rotations {list(rotations)}, judge missing {miss})")
    return rows, band_audit


# ------------------------------------------------------------------
# Summary: cross-split (ChaosNLI) and cross-rotation medians/bands.
# ------------------------------------------------------------------

SUM_FIELDS = ["dataset", "block", "coding", "rotation_group",
              "delta_inj", "arm", "interval_variant", "n_rows",
              "delta_med", "delta_p05", "delta_p95", "pass_share",
              "cov_med", "cov_p05", "cov_p95", "hw_med_median",
              "surprise_any"]


def summarize(rows):
    def rot_group(r):
        if r["dataset"] == "chaosnli":
            return r["rotation"]
        if r["block"] == "delta":
            return "all_rotations"
        if r["dataset"] == "summeval":
            return "all_rotations"
        return r["rotation"]

    groups = {}
    for r in rows:
        if r["block"] == "stated":
            continue
        key = (r["dataset"], r["block"], r["coding"], rot_group(r),
               r["delta_inj"], r["arm"], r["interval_variant"])
        groups.setdefault(key, []).append(r)

    out = []
    for key in groups:
        ds, block, coding, rg, dinj, arm, var = key
        sub = groups[key]
        row = dict(dataset=ds, block=block, coding=coding,
                   rotation_group=rg, delta_inj=dinj, arm=arm,
                   interval_variant=var, n_rows=len(sub),
                   delta_med="", delta_p05="", delta_p95="",
                   pass_share="", cov_med="", cov_p05="",
                   cov_p95="", hw_med_median="",
                   surprise_any=int(any(r["surprise"] == 1
                                        for r in sub)))
        if arm == "":  # TOST rows
            dh = np.array([r["delta_hat"] for r in sub], dtype=float)
            ps = np.array([r["tost_pass"] for r in sub], dtype=float)
            row.update(delta_med=rd(np.median(dh)),
                       delta_p05=rd(np.percentile(dh, 5)),
                       delta_p95=rd(np.percentile(dh, 95)),
                       pass_share=rd(ps.mean()))
        else:  # coverage rows
            cv = np.array([r["coverage"] for r in sub], dtype=float)
            hw = np.array([r["hw_median"] for r in sub], dtype=float)
            row.update(cov_med=rd(np.median(cv)),
                       cov_p05=rd(np.percentile(cv, 5)),
                       cov_p95=rd(np.percentile(cv, 95)),
                       hw_med_median=rd(np.median(hw)))
        out.append(row)
    out.sort(key=lambda r: (r["dataset"], r["block"], r["coding"],
                            r["rotation_group"], str(r["delta_inj"]),
                            r["arm"], r["interval_variant"]))
    return out


def write_header(path, rows, splits, S, boot_B, rotations,
                 band_audit):
    def sha(p):
        return hashlib.sha256(Path(p).read_bytes()).hexdigest()

    n_sup = sum(1 for r in rows if r["surprise"] == 1)
    n_cfg = len(band_audit)
    n_oob = sum(1 for d in band_audit if d["out_of_band"])
    grid_counts = {b: sum(1 for d in band_audit if d["B_total"] == b)
                   for b in BAND_GRID}
    lines = [
        "E3 A3 stress test runner, exp12_e3_a3.py",
        f"script sha256 {sha(Path(__file__))}",
        f"estimators.py sha256 {sha(HERE / 'estimators.py')}",
        "imported machinery provenance: "
        f"exp11_e2_strict.py sha256 {sha(HERE / 'exp11_e2_strict.py')}; "
        f"exp10_e1_matrix.py sha256 {sha(HERE / 'exp10_e1_matrix.py')}",
        f"design {DESIGN}",
        "A3 stress design; the band handling reports the bias-aware "
        "interval at the injected band B = delta_inj and at the "
        "in-band B_total",
        f"master seed {MASTER_SEED}",
        f"margins: chaosnli {MARGIN['chaosnli']}, cifar10n "
        f"{MARGIN['cifar10n']}, summeval {MARGIN['summeval']}; TOST "
        "level 0.05; tost_lo/tost_hi are the 90 percent two-sided CI "
        "delta_hat +/- 1.6448536 se; pass iff the CI sits inside "
        "[-margin, margin]",
        f"injection grid delta_inj {list(DELTA_INJ)}; one-directional "
        "Bernoulli flips of positive anchor labels (1 to 0), flip "
        "probability delta_inj / mean(anchor), induced bias exactly "
        "minus delta_inj in expectation; flip stream default_rng("
        f"[{MASTER_SEED}, dataset_id, delta_code, split_or_rotation]), "
        "continuing into the resampling draws",
        f"dataset ids: {DATASET_ID}; delta_code = "
        "round(100 delta_inj)",
        f"auxiliary tags: control resampling "
        f"default_rng([{MASTER_SEED}, dataset_id, {CONTROL_TAG}, "
        f"split_or_rotation]); summeval cluster bootstrap "
        f"default_rng([{MASTER_SEED}, 3, {BOOT_TAG}, rotation])",
        f"arms ({len(ARM_NAMES)}): {', '.join(ARM_NAMES)}; interval "
        "variants: z; bias_aware_basic theta_hat +/- (z se + B), the "
        "bias-aware basic interval; bias_aware_sharp theta_hat +/- se "
        "cv_alpha(B / se), the sharp interval calibration with the "
        "exp10 calibrated solver (imported); "
        "B matched to the injected delta",
        f"S {S} resampling replications per configuration; "
        "sizes chaosnli N 2000 n 300 m0 80, "
        "cifar10n N 2000 n 300 m0 80, summeval N 1000 n 300 m0 100",
        f"chaosnli: splits {splits[0]}..{splits[-1]} "
        f"({len(splits)}); split i seeds default_rng({MASTER_SEED} + "
        "i); exp11 splitter, tie coin and leakage check IMPORTED and "
        "run per split; both orientations (the tie "
        "coin key carries the ROLE code, 0 anchor, 1 scoring); "
        "coverage casting = prevalence block, roberta-large proxy; "
        "billing (anchor label 50 votes "
        "even after injection damage, old label 5 votes, bill "
        "recomputed and asserted per replication)",
        "cifar10n: unit 50000 images; rotations annotator 1, 2, 3 vs "
        "the official-label truth; anchor = official is delta 0 by "
        "construction, STATED not tested; animal coding primary, all "
        "ten class codings as supplement rows; injection and control "
        "on the exp4 casting, seed rotation code 0",
        f"summeval: unit 1600 items; rotations {list(rotations)} "
        "(held-out expert binarized >= 4 as anchor, mean of the "
        "remaining two >= 4 as Y, exp9 consensus); primary "
        f"SE item-level iid; sensitivity article-cluster bootstrap "
        f"B {boot_B}; missing judge rows enter f as 0.0 per exp9, "
        "count in the rows",
        "negative controls (one per dataset): chaosnli old "
        "label as anchor; cifar10n annotator 1 anchor with annotator "
        "2 proxy; summeval binarized turker mean as anchor (one "
        "control anchor, judged against each rotation estimand"
        "); each runs the same TOST and must FAIL; a "
        "passing control is printed as a control surprise and kept",
        f"control-surprise rows in this run: {n_sup}",
        "coverage is judged against the UN-INJECTED estimand theta "
        "of each casting",
        "",
        "bias-aware bands (same injected populations, same resampling "
        "draws, interval bookkeeping only, ZERO new RNG). The "
        "bias-aware variants use band B = delta_inj, while the true "
        "total anchor bias is delta_total = delta_baseline_hat + "
        "inj_realized, so a config is in-band when |delta_total| <= "
        "delta_inj and out-of-band otherwise. Bands are resolved at "
        "the FINEST unit (dataset, coding, rotation, delta_inj, SPLIT) "
        "using that unit's own inj_realized:",
        "  interval_variant IN-BAND (band provably covers the true "
        "bias). SCOPE: only the UNTUNED fg "
        "basic_INBAND is theorem-backed (the bias-aware basic interval "
        "extends beyond the shift family, "
        "since the basic interval needs only |delta| <= B and a "
        "consistent studentization, not a constant shift). The "
        "sharp_INBAND cells are EMPIRICAL ONLY: the sharp critical "
        "value is calibrated through the exact shift-family formula and "
        "is not guaranteed under Bernoulli-flip bias. The tuned-arm "
        "in-band cells "
        "(fg_ridge/crossfit/composite) are OUT OF THEORY SCOPE (the theory covers "
        "the untuned telescope only); they are empirical diagnostics. "
        "Also: B_total is an ORACLE band built from the true "
        "finite-population bias, so these cells show that IF the band "
        "covers the bias the interval covers, not how to choose B in "
        "practice. Names: "
        "bias_aware_basic_INBAND, bias_aware_sharp_INBAND, at B_total "
        "= smallest value on the pre-specified grid "
        f"{list(BAND_GRID)} that is >= |delta_total| for that unit; "
        "B_total is written to the B_band column and delta_total to "
        "the notes; the hard runtime assertion B_total >= "
        "|delta_baseline_hat + inj_realized| aborts the run on any "
        "violation",
        "  interval_variant OUT-OF-BAND (robustness: does the "
        "interval survive when the practitioner UNDERESTIMATES the "
        "bias): bias_aware_basic_OUTOFBAND, bias_aware_sharp_OUTOFBAND "
        "are the B = delta_inj rows labeled where "
        "|delta_total| > delta_inj; rows with |delta_total| <= "
        "delta_inj keep their names bias_aware_basic / _sharp "
        "(in-band by coincidence at the injected band)",
        "  plain z, bias_aware_basic / _sharp (kept-name), delta, "
        "negative_control and stated rows carry the injected band; "
        "the _OUTOFBAND rows differ only in the interval_variant "
        "label",
        f"finest-unit band audit: {n_cfg} injection configs; "
        f"out-of-band relabeled configs {n_oob}/{n_cfg}; B_total "
        "grid-level config counts "
        + ", ".join(f"{b}:{grid_counts[b]}" for b in BAND_GRID)
        + f"; per-row in-band assertion PASS on all {n_cfg} configs "
        f"({n_cfg * len(ARM_NAMES) * 2} in-band rows)",
        f"numpy {np.__version__}, python {sys.version.split()[0]}",
        f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"argv {' '.join(sys.argv)}",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="verification mode: 3 splits / 1 rotation, "
                         "S = 100")
    ap.add_argument("--procs", type=int, default=1,
                    help="processes over ChaosNLI splits")
    args = ap.parse_args()

    if args.smoke:
        splits, S = list(range(3)), S_SMOKE
        rotations, boot_B = [0], BOOT_B_SMOKE
    else:
        splits, S = list(range(N_SPLITS)), S_FULL
        rotations, boot_B = [0, 1, 2], BOOT_B_FULL
    tag = "" if not args.smoke else "_smoke"

    print(f"E3 A3 stress test: {len(splits)} chaosnli splits, "
          f"S {S}, summeval rotations {rotations}, boot B {boot_B}, "
          f"procs {args.procs}, {DESIGN}")
    e2.audit_arm_keys()

    rows = []

    # ChaosNLI over splits (the dominant cost; --procs applies here)
    e2._load_universe()
    tasks = [(i, S) for i in splits]
    chaos_results = []
    if args.procs > 1:
        with multiprocessing.Pool(args.procs,
                                  initializer=e2._load_universe) as p:
            for r in p.imap_unordered(run_chaos_split, tasks):
                chaos_results.append(r)
                print(f"chaosnli split {r['split']:3d} theta_s "
                      f"{r['theta']:.4f} audit PASS "
                      f"{r['elapsed']:.1f}s")
    else:
        for t in tasks:
            r = run_chaos_split(t)
            chaos_results.append(r)
            print(f"chaosnli split {r['split']:3d} theta_s "
                  f"{r['theta']:.4f} audit PASS {r['elapsed']:.1f}s")
    chaos_results.sort(key=lambda r: r["split"])
    band_audit = []
    for r in chaos_results:
        rows.extend(r["rows"])
        band_audit.extend(r["band_audit"])

    cifar_rows, cifar_audit = run_cifar(S)
    rows.extend(cifar_rows)
    band_audit.extend(cifar_audit)
    summ_rows, summ_audit = run_summeval(S, rotations, boot_B)
    rows.extend(summ_rows)
    band_audit.extend(summ_audit)

    # finest-unit band audit: one record per injection config
    # (dataset, coding, rotation, delta_inj, split). The in-band
    # assertion B_total >= |delta_total| already aborted inside
    # band_decision if any unit violated; re-affirm here and report
    # the finest-unit config count, the per-grid-level distribution,
    # and how many needed relabeling out-of-band.
    for dec in band_audit:
        require(dec["B_total"] + 1e-12 >= abs(dec["delta_total"]),
                "in-band assertion failed at aggregation")
    n_cfg = len(band_audit)
    n_oob = sum(1 for d in band_audit if d["out_of_band"])
    grid_counts = {b: sum(1 for d in band_audit if d["B_total"] == b)
                   for b in BAND_GRID}
    print(f"finest-unit band audit: {n_cfg} injection configs "
          "(dataset, coding, rotation, delta_inj, split); "
          f"out-of-band relabeled configs {n_oob}/{n_cfg}")
    print("  B_total grid-level counts (configs needing each band): "
          + ", ".join(f"{b}:{grid_counts[b]}" for b in BAND_GRID))
    print("  per-row in-band assertion B_total >= |delta_total|: "
          f"PASS on all {n_cfg} configs "
          f"(x {len(ARM_NAMES)} arms x 2 in-band variants = "
          f"{n_cfg * len(ARM_NAMES) * 2} in-band rows)")

    row_path = OUT / f"e3_a3{tag}.csv"
    with open(row_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    summ = summarize(rows)
    summ_path = OUT / f"e3_a3_summary{tag}.csv"
    with open(summ_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUM_FIELDS)
        w.writeheader()
        w.writerows(summ)

    head_path = OUT / f"e3_a3_header{tag}.txt"
    write_header(head_path, rows, splits, S, boot_B, rotations,
                 band_audit)
    print(f"wrote {row_path.name}, {summ_path.name}, "
          f"{head_path.name}")

    print("delta / TOST summary (median [p05, p95], pass share):")
    for r in summ:
        if r["arm"] == "" and r["interval_variant"] != "":
            print(f"  {r['dataset']:>9} {r['block']:>16} "
                  f"{r['coding']:>15} {r['rotation_group']:>22} "
                  f"{r['interval_variant']:>17} "
                  f"delta {r['delta_med']:+.4f} "
                  f"[{r['delta_p05']:+.4f}, {r['delta_p95']:+.4f}] "
                  f"pass {r['pass_share']:.2f}"
                  + ("  SURPRISE" if r["surprise_any"] else ""))
    print("coverage summary (median [p05, p95]):")
    for r in summ:
        if r["arm"] != "":
            d = (f" dinj {r['delta_inj']}" if r["delta_inj"] != ""
                 else "")
            print(f"  {r['dataset']:>9} {r['block']:>16}{d} "
                  f"{r['arm']:>12} {r['interval_variant']:>16} "
                  f"cov {r['cov_med']:.3f} "
                  f"[{r['cov_p05']:.3f}, {r['cov_p95']:.3f}] "
                  f"hw {r['hw_med_median']:.4f}")
    n_sup = sum(1 for r in rows if r["surprise"] == 1)
    if n_sup:
        print(f"control-surprise total: {n_sup} negative-control "
              "rows passed equivalence (kept, see e3_a3.csv)")


if __name__ == "__main__":
    main()
