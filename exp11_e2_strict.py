"""Experiment 11. E2 strict ChaosNLI runner.

E2 strict design. The data plumbing (load_items) is imported from
exp3_chaosnli.py.

Design, all fixed in advance:

Splits. 100 independent vote splits. Split i seeds numpy
default_rng(20260707 + i). The split rng first draws one permutation
of the 100 votes of every item, in universe order, then the
resampling index draws. The first 50 votes of the permutation are
the ANCHOR half and the last 50 are the SCORING half; the drawn
half anchors. A row that uses k
anchor votes uses only the first k votes of its half under the split
permutation; every row of this design uses k = 50.

Tie rule, CLOSED. The majority of a half is the
argmax of that half's own 50 votes. A tie is broken by a fair coin
seeded by default_rng([split_seed, item_index, half_code]) with
half_code 0 for the anchor half and 1 for the scoring half, choosing
uniformly among the tied labels. The item id in the seed is the item
index in the fixed universe order (SNLI file then MNLI matched file,
line order) because ChaosNLI uids are strings. No use of the other
half or the full 100 vote majority anywhere. Tie counts are reported
per split and per half.

Estimand. theta_s is the share of items whose scoring half majority
is entailment. Coverage is judged against theta_s within the split.

Rows. Prevalence-block configuration: proxies roberta-large and
bert-base, N 2000, n 300, m0 80, indices drawn with replacement
from the 3113 item universe. S = 2000 replications per split.

Billing. An old SNLI or MNLI label costs FIVE votes, an
anchor label costs its 50 anchor half votes, model
predictions cost zero. Every arm in a row is handed the same data
dict, so every arm is billed the same 5900 votes per replication
(300 old labels on L, 80 old labels plus 80 fifty vote anchors on
A). The code recomputes the bill from the arrays handed to each arm
at every replication and aborts if any two arms in a row differ.
Which of the provided votes an arm actually reads is declared in
ARM_KEYS, verified against the true key accesses, and reported.

Arms. The estimator battery with est_fg_full3 as
post_selection_guard, an independent comparison arm and not a
fallback, plus the tuned family: fg_ridge (primary), fg_crossfit,
and fg_composite. At m0 = 80 the arms fg, fg_ridge, and fg_composite
also report the t_primary variant with df = m0/2 - 1 = 39 as
EXPLORATORY sensitivity; the t rule is a pre-specified primary
only at m0 in {25, 50}, so these rows decide nothing.
Every arm reports the z variant.

Leakage gate. For every split the audit recomputes both halves from
disjoint vote index sets, asserts the recomputation matches, and
asserts each half's majority is unchanged when the other half's
votes are replaced by garbage, which also rules out the old full
majority tie break because that rule's decision follows the full
count. The run aborts on any violation.

Outputs: results/e2_strict.csv, results/e2_strict_summary.csv,
results/e2_strict_header.txt. Smoke and partial runs write suffixed
file names so the canonical names only ever come from a full run.

Additional modules. Two targeted modules ride alongside the prevalence
block above, which is untouched (same code path, same outputs; the
modules use their own seed streams so the prevalence rows are
invariant to whether the modules run).

k-vote budget rows: the fixed-m0 LABEL-QUALITY SENSITIVITY
DIAGNOSTIC. This module does not
certify the fixed-4000 Table 1; the primary
fixed-budget table is the table1 module below. For k in
{5, 10, 25, 50} the anchor arms use
only the first k votes of the anchor half per item: the anchor
label of an item is the majority of the first k votes of its anchor
half under the split permutation, with the same tie rule and the
same coin seed (split_seed, item_index, half 0) as the k = 50
anchor majority. Same splits, same estimand theta_s. Same-supply
semantics: every arm in a row is handed the same data
dict and billed identically (old label 5 votes, k-vote anchor label
k votes, model predictions 0), recomputed and asserted at every
replication; these rows equalize the base information supply and no
strict cost-matched claim rides on them. Arms for these
rows: anchor_only, fg, fg_ridge, fg_crossfit, fg_composite; z
intervals; S = 2000 per split. The k-vote resampling stream
is numpy default_rng([20260707, split_index, k]), drawn as
(N, n, m0) index blocks per replication, roberta-large replications
first then bert-base. Outputs results/e2_kvote.csv,
results/e2_kvote_summary.csv, results/e2_kvote_header.txt.

Strict-half premise. Two per-split quantities, both judged against
the scoring-half 50-vote majority under the strict tie rule, each
broken down by difficulty stratum of the scoring half: unanimous
(50 of 50 votes), strong majority (35..49 of 50, shares 70 to 98
percent), split majority (26..34 of 50, shares 52 to 68 percent),
and no majority (top count 25 or less, only ties and three-way
splits land here).
(1) OLD-LABEL disagreement: the share of items whose original
SNLI/MNLI label differs from the scoring-half majority, computed
under the closed tie rule across all splits.
(2) SPLIT-HALF crowd instability: the share of items whose
anchor-half and scoring-half majorities differ. This is a DIFFERENT
quantity from (1): it measures the sampling instability of the
crowd majority itself and is reported as a separate premise number.
Cross-split median and 5th/95th percentiles, plus per-split tie
counts. No resampling; runs over all 100 splits. Output
results/e2_premise.txt.

table1 module. The strict fixed-4000-vote Table 1: fixed 4,000
fresh votes under unequal disclosed legacy-label supply, run
under the strict within-half splitter. Per split the anchor half of each item (the
first 50 votes of the split permutation) is the vote pool and the
scoring half defines theta_s exactly as in the prevalence block;
proxy roberta-large; N 2000 unlabeled draws per replication;
S = 1000 replications per split; coverage judged against
theta_s within the split.
CONTROL family (fresh votes): 4000 items drawn with replacement;
each sampled item contributes ONE fresh vote drawn uniformly from
its 50-vote anchor-half pool. One vote is one draw call, so the
within-item draw is trivially without replacement; an item sampled
twice gets two independent draw calls. The 4000 single votes are
the g of gold_only and ppi; NO anchor labels, NO old labels enter
this family. Stream numpy default_rng([20260707, split_index, 41]);
per replication the draw order is the N unlabeled indices, the 4000
item indices, the 4000 vote positions. Billing 4000 fresh + 0
old-label votes.
ANCHOR family: for k in {5, 10, 25, 50}, m0 = 4000/k items drawn
with replacement; each drawn item contributes an anchor label equal
to the majority of k votes drawn WITHOUT replacement from its
anchor-half pool (a uniform k-subset of the 50 positions, the first
k entries of the argsort of 50 iid uniforms). A tie is broken by a
fair coin seeded default_rng([split_seed, item_index, k,
draw_index]) with draw_index = s * m0 + j, the running count of
anchor-label draws within the (split, k) stream from zero, uniform
over the tied labels; this is the implemented coin key. Old labels
enter as g: g_l on the n = 300 labeled sample
and g_a on the m0 anchor items; f is the proxy. Stream
default_rng([20260707, split_index, 41, k]); per replication the
draw order is the N unlabeled indices, the 300 labeled indices, the
m0 anchor indices, the (m0, 50) uniform matrix.
Billing PRINTED and never equalized across the
two families: control 4000 fresh + 0 old-label; anchor 4000 fresh
votes (k per anchor label) + 1500 old-label votes (the 300 five-vote
old labels on L). The anchor items' m0 old labels (g_a) add 5 * m0
further old-label votes per row, k-dependent (k 5: 4000, k 10: 2000,
k 25: 800, k 50: 400), disclosed in the header and the printed
billing. All components are recomputed from the arrays handed to
every arm at every replication and asserted; the run aborts on
violation.
Arms: control gold_only, ppi; anchor anchor_only, ppi_anchor, fg,
fg_full, post_selection_guard, fg_ridge, fg_crossfit,
fg_composite. The t_primary_exploratory columns (df = m0/2 - 1) for
fg, fg_ridge, fg_composite are EXPLORATORY: the t rule is a
pre-specified primary only at m0 in {25, 50}. Outputs results/e2_table1.csv,
results/e2_table1_summary.csv, results/e2_table1_header.txt.
Tie-key sensitivity check. The implemented coin key above adds
draw_index to an alternate key (split seed, item
id, arm tag). The flag --table1-tiekey {implemented, registered}
(default implemented, so canonical outputs are untouched) reruns the
module under the alternate key default_rng([split_seed, item_index,
k]) with NO draw_index, so repeated tied draws of the same item
share the coin deterministically. The registered setting runs only
with --modules table1 and writes to
results/e2_table1_tiekey_sensitivity*.csv/txt, never to the
canonical e2_table1 names.

Run from the fgppi folder:
  python3 exp11_e2_strict.py            full run, all modules
  python3 exp11_e2_strict.py --smoke    3 splits, S 100
  python3 exp11_e2_strict.py --splits 0,49 --procs 4
  python3 exp11_e2_strict.py --modules kvote,premise --procs 6
  python3 exp11_e2_strict.py --modules table1 --procs 6
"""
import argparse
import csv
import hashlib
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np

from estimators import (
    Z, t_quantile,
    est_gold_only, est_anchor_only, est_ppi, est_ppi_anchor, est_ppi_pp,
    est_calib, est_rg, est_rg_anchor, est_fg, est_fg_l21, est_fg_full,
    est_fg_full3, est_ppi_anchor_tuned,
    est_fg_ridge, est_fg_crossfit, est_fg_composite,
)
from exp3_chaosnli import load_items

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

DESIGN = "E2 strict ChaosNLI design"
MASTER_SEED = 20260707
N_SPLITS = 100
S_FULL = 2000
S_SMOKE = 100
N_POOL, N_LAB, M0 = 2000, 300, 80
HALF = 50
K_VOTES = 50
T_DF = M0 // 2 - 1
TQ = t_quantile(T_DF)
U_EXPECT = 3113
PROXIES = ["roberta-large", "bert-base"]
ORDER = ["e", "n", "c"]

# one old label is a majority of five original votes and is billed as
# five; one anchor label is a majority of its 50 anchor half votes and
# is billed as fifty; model predictions are free
VOTES_PER = {"g_l": 5, "g_a": 5, "a_a": 50, "f_u": 0, "f_l": 0, "f_a": 0}
ROW_BUDGET = 5 * N_LAB + 5 * M0 + 50 * M0

ARMS = {
    "gold_only": est_gold_only,
    "anchor_only": est_anchor_only,
    "ppi": est_ppi,
    "ppi_anchor": est_ppi_anchor,
    "ppi_pp": est_ppi_pp,
    "calib": est_calib,
    "rg": est_rg,
    "rg_anchor": est_rg_anchor,
    "fg": est_fg,
    "fg_l21": est_fg_l21,
    "fg_full": est_fg_full,
    # min-of-four guard; an independent comparison arm, not a
    # composite fallback
    "post_selection_guard": est_fg_full3,
    "ppi_anchor_tuned": est_ppi_anchor_tuned,
    "fg_ridge": est_fg_ridge,
    "fg_crossfit": est_fg_crossfit,
    "fg_composite": est_fg_composite,
}

# declared data keys each arm reads; verified against true accesses
ARM_KEYS = {
    "gold_only": {"g_l"},
    "anchor_only": {"a_a"},
    "ppi": {"f_u", "f_l", "g_l"},
    "ppi_anchor": {"f_u", "f_a", "a_a"},
    "ppi_pp": {"f_u", "f_l", "g_l"},
    "calib": {"f_u", "f_l", "g_l"},
    "rg": {"f_u", "f_l", "g_l"},
    "rg_anchor": {"f_u", "f_a", "a_a"},
    "fg": {"f_u", "f_l", "g_l", "g_a", "a_a"},
    "fg_l21": {"f_u", "f_l", "g_l", "g_a", "a_a"},
    "fg_full": {"f_u", "f_l", "g_l", "g_a", "a_a"},
    "post_selection_guard": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "ppi_anchor_tuned": {"f_u", "f_a", "a_a"},
    "fg_ridge": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "fg_crossfit": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "fg_composite": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
}

# arms that also report the t_primary variant at m0 = 80; these rows
# are EXPLORATORY sensitivity, because the t rule is a pre-specified
# primary only at m0 in {25, 50}
T_ARMS = {"fg", "fg_ridge", "fg_composite"}

# k-vote module (fixed-m0 label-quality
# sensitivity diagnostic): anchor vote budgets and arms
K_LIST = (5, 10, 25, 50)
KV_ARMS = ["anchor_only", "fg", "fg_ridge", "fg_crossfit",
           "fg_composite"]
MODULES = ("prevalence", "kvote", "premise", "table1")

# table1 module: strict fixed-4000-vote Table 1 (the fixed-budget
# design under the strict splitter). One proxy, S = 1000 per split, seed tag
# 41 keeps its streams disjoint from the k-vote streams
# [MASTER_SEED, split, k] with k in K_LIST.
T1_BUDGET = 4000
T1_PROXY = "roberta-large"
S_TABLE1 = 1000
T1_TAG = 41
T1_CONTROL_ARMS = ["gold_only", "ppi"]
T1_ANCHOR_ARMS = ["anchor_only", "ppi_anchor", "fg", "fg_full",
                  "post_selection_guard", "fg_ridge", "fg_crossfit",
                  "fg_composite"]
# exploratory t columns (t rule primary only at m0 in {25, 50})
T1_T_ARMS = {"fg", "fg_ridge", "fg_composite"}

# premise strata: scoring-half top vote count out of 50
STRATA = [("unanimous", 50, 50), ("strong_70_98", 35, 49),
          ("split_52_68", 26, 34), ("no_majority_le_50", 0, 25)]

_G = {}


def require(cond, msg):
    """Hard assertion that survives python -O; the run aborts on
    violation."""
    if not cond:
        raise RuntimeError("CHECK FAILED: " + msg)


class TrackingDict(dict):
    """Data dict that records which keys an estimator reads."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.touched = set()

    def __getitem__(self, key):
        self.touched.add(key)
        return super().__getitem__(key)


def row_bill(d):
    """Human votes billed for the data dict handed to one arm."""
    return sum(VOTES_PER[k] * d[k].size for k in d)


def audit_arm_keys():
    """Verify ARM_KEYS against the true key accesses of every arm on
    a synthetic probe; every arm reads its keys unconditionally at
    entry, so one probe call pins the access set."""
    rng = np.random.default_rng(0)
    n_p, m_p = 40, 20
    probe = dict(
        f_u=rng.random(120), f_l=rng.random(n_p),
        g_l=(rng.random(n_p) < 0.5).astype(float),
        f_a=rng.random(m_p), g_a=(rng.random(m_p) < 0.5).astype(float),
        a_a=(rng.random(m_p) < 0.5).astype(float))
    for name, fn in ARMS.items():
        td = TrackingDict(probe)
        fn(td)
        require(td.touched == ARM_KEYS[name],
                f"arm {name} touched {sorted(td.touched)}, "
                f"declared {sorted(ARM_KEYS[name])}")


def half_majority(votes_k, split_seed, item_idx, half_code):
    """Majority label index of one half from its own votes only.

    The argument list is the whole information set: the half's votes,
    and the three integers that seed the tie coin. A tie is broken by
    a fair coin from default_rng([split_seed, item_idx, half_code]),
    uniform over the tied labels. Returns (label index, tie flag).
    """
    cnt = np.bincount(votes_k, minlength=3)
    top = np.flatnonzero(cnt == cnt.max())
    if top.size == 1:
        return int(top[0]), False
    coin = np.random.default_rng([split_seed, item_idx, half_code])
    return int(top[coin.integers(0, top.size)]), True


def split_item(v100, perm, split_seed, idx):
    """Both half majorities of one item from disjoint vote index sets.

    Anchor half is perm[:50], scoring half is perm[50:]. Each half
    majority uses the first K_VOTES = 50 votes of its half, per the
    first k votes rule with k = 50. Reads nothing beyond arguments.
    """
    a_votes = v100[perm[:HALF]]
    s_votes = v100[perm[HALF:]]
    a_lab, a_tie = half_majority(a_votes[:K_VOTES], split_seed, idx, 0)
    s_lab, s_tie = half_majority(s_votes[:K_VOTES], split_seed, idx, 1)
    return a_lab, s_lab, a_tie, s_tie


def make_split(split_seed, votes):
    """One vote split. The split rng draws the per item permutations
    first, in universe order; the same rng then continues into the
    resampling draws, so the whole split is a function of its seed."""
    U = votes.shape[0]
    rng = np.random.default_rng(split_seed)
    perms = np.empty((U, 100), dtype=np.int64)
    a_int = np.empty(U, dtype=np.int64)
    s_int = np.empty(U, dtype=np.int64)
    ties_a = ties_s = 0
    for i in range(U):
        perms[i] = rng.permutation(100)
        a_lab, s_lab, a_tie, s_tie = split_item(votes[i], perms[i],
                                                split_seed, i)
        a_int[i], s_int[i] = a_lab, s_lab
        ties_a += a_tie
        ties_s += s_tie
    return rng, perms, a_int, s_int, ties_a, ties_s


def leakage_audit(split_seed, votes, perms, a_int, s_int):
    """Protocol gate: zero cross half information flow.

    For every item: the two halves are a disjoint partition of the
    100 vote indices; both majorities recompute identically from
    those disjoint sets; and each half's majority is invariant when
    the other half's votes are overwritten with each constant label.
    The invariance check also rules out any full-count majority tie
    break, whose decision would track the garbaged full count.
    Aborts on any violation.
    """
    require("split_votes" not in globals(),
            "an unsplit full-vote path must not be referenced")
    src = Path(__file__).read_text()
    for tok in ("full" + "_win", "multivariate" + "_hypergeometric"):
        require(src.count(tok) == 0,
                "excluded tie-break token present in source: " + tok)
    U = votes.shape[0]
    for i in range(U):
        perm = perms[i]
        ia_, is_ = perm[:HALF], perm[HALF:]
        require(np.intersect1d(ia_, is_).size == 0,
                f"split {split_seed} item {i}: halves share vote indices")
        require(np.union1d(ia_, is_).size == 100,
                f"split {split_seed} item {i}: halves not a partition")
        a_lab, s_lab, _, _ = split_item(votes[i], perm, split_seed, i)
        require(a_lab == a_int[i] and s_lab == s_int[i],
                f"split {split_seed} item {i}: recomputation mismatch")
        for fill in (0, 1, 2):
            v2 = votes[i].copy()
            v2[ia_] = fill
            require(split_item(v2, perm, split_seed, i)[1] == s_lab,
                    f"split {split_seed} item {i}: scoring majority "
                    f"read anchor votes (fill {fill})")
            v3 = votes[i].copy()
            v3[is_] = fill
            require(split_item(v3, perm, split_seed, i)[0] == a_lab,
                    f"split {split_seed} item {i}: anchor majority "
                    f"read scoring votes (fill {fill})")


def _load_universe():
    """Load the item universe once per process."""
    if _G:
        return
    items, models = load_items()
    U = len(items)
    require(U == U_EXPECT, f"universe has {U} items, expected {U_EXPECT}")
    votes = np.empty((U, 100), dtype=np.int8)
    for i, it in enumerate(items):
        c = np.asarray(it["counts"])
        require(int(c.sum()) == 100, f"item {i} has {c.sum()} votes")
        votes[i] = np.repeat(np.arange(3, dtype=np.int8), c)
    _G["votes"] = votes
    old = np.array([it["old"] for it in items])
    require(set(old) <= set(ORDER), "old labels outside e/n/c")
    _G["old_int"] = np.array([ORDER.index(o) for o in old],
                             dtype=np.int64)
    _G["gb"] = (old == "e").astype(float)
    _G["fbs"] = {p: (np.array([it[p] for it in items]) == "e").astype(float)
                 for p in PROXIES}
    _G["U"] = U


def run_split(task):
    """All rows of one split: split, audit, then the two proxy rows."""
    split_idx, S = task
    _load_universe()
    t0 = time.time()
    split_seed = MASTER_SEED + split_idx
    votes, gb, fbs, U = _G["votes"], _G["gb"], _G["fbs"], _G["U"]

    rng, perms, a_int, s_int, ties_a, ties_s = make_split(split_seed, votes)
    leakage_audit(split_seed, votes, perms, a_int, s_int)

    ab = (a_int == 0).astype(float)
    Yb = (s_int == 0).astype(float)
    theta = float(Yb.mean())

    arm_names = list(ARMS)
    rows = []
    for proxy in PROXIES:
        fb = fbs[proxy]
        th = np.full((len(arm_names), S), np.nan)
        se = np.full((len(arm_names), S), np.nan)
        for s in range(S):
            iu = rng.integers(0, U, N_POOL)
            il = rng.integers(0, U, N_LAB)
            ia = rng.integers(0, U, M0)
            d = dict(f_u=fb[iu], f_l=fb[il], g_l=gb[il],
                     f_a=fb[ia], g_a=gb[ia], a_a=ab[ia])
            billed = []
            for j, name in enumerate(arm_names):
                if s == 0:
                    dd = TrackingDict(d)
                    t, e = ARMS[name](dd)
                    require(dd.touched == ARM_KEYS[name],
                            f"arm {name} key access drift")
                    billed.append(row_bill(dd))
                else:
                    t, e = ARMS[name](d)
                    billed.append(row_bill(d))
                th[j, s], se[j, s] = t, e
            # budget assertion: every arm in the
            # row is billed the same human vote count, abort otherwise
            require(len(set(billed)) == 1,
                    f"unequal vote bills in one row: {billed}")
            require(billed[0] == ROW_BUDGET,
                    f"row bill {billed[0]} != pinned {ROW_BUDGET}")
        for j, name in enumerate(arm_names):
            variants = [("z", Z)]
            if name in T_ARMS:
                variants.append(("t_primary", TQ))
            for vname, q in variants:
                ok = np.isfinite(th[j]) & np.isfinite(se[j])
                n_ok = int(ok.sum())
                if n_ok == 0:
                    cover = bias = mc = hw_med = float("nan")
                else:
                    hw = q * se[j][ok]
                    hit = np.abs(th[j][ok] - theta) <= hw
                    cover = float(hit.mean())
                    bias = float(th[j][ok].mean() - theta)
                    mc = float(np.sqrt(cover * (1 - cover) / n_ok))
                    hw_med = float(np.median(hw))
                rows.append(dict(
                    split=split_idx, split_seed=split_seed, proxy=proxy,
                    arm=name, variant=vname, theta_s=round(theta, 6),
                    bias=round(bias, 6), coverage=round(cover, 6),
                    mc_se=round(mc, 6), hw_median=round(hw_med, 6),
                    n_ok=n_ok, ties_anchor=ties_a, ties_scoring=ties_s))
    return dict(split=split_idx, split_seed=split_seed, theta=theta,
                ties_a=ties_a, ties_s=ties_s, rows=rows,
                elapsed=time.time() - t0)


def kvote_bill(d, k):
    """Human votes billed for one k-vote row data dict: an anchor
    label in these rows is the majority of k votes and costs k."""
    per = dict(VOTES_PER, a_a=k)
    return sum(per[kk] * d[kk].size for kk in d)


def t1_control_bill(d):
    """(fresh, old-label L, old-label A) votes billed for one table1
    control-family data dict: each fresh single vote costs one, model
    predictions cost zero, and no old label is present."""
    return (d["g_l"].size, 0, 0)


def t1_anchor_bill(d, k):
    """(fresh, old-label L, old-label A) votes billed for one table1
    anchor-family data dict: an anchor label costs its k fresh votes;
    an old label is a majority of five original votes and costs five
    old-label votes, on L (g_l) and on the anchor items (g_a) alike;
    model predictions cost zero."""
    return (k * d["a_a"].size, 5 * d["g_l"].size, 5 * d["g_a"].size)


def interval_stats(th_j, se_j, q, theta):
    """Coverage, bias, MC se, median half-width, n_ok of one arm's
    replications at interval quantile q, judged against theta."""
    ok = np.isfinite(th_j) & np.isfinite(se_j)
    n_ok = int(ok.sum())
    if n_ok == 0:
        nan = float("nan")
        return nan, nan, nan, nan, 0
    hw = q * se_j[ok]
    hit = np.abs(th_j[ok] - theta) <= hw
    cover = float(hit.mean())
    bias = float(th_j[ok].mean() - theta)
    mc = float(np.sqrt(cover * (1 - cover) / n_ok))
    return cover, bias, mc, float(np.median(hw)), n_ok


def run_aux_split(task):
    """Additional modules for one split: recreate the split and
    audit, then the premise stats, the k-vote diagnostic rows, and
    the table1 rows. Uses its own seed streams, so the prevalence
    block outputs are unchanged whether or not this runs in the same
    process."""
    split_idx, S, do_kvote, do_premise, do_table1, S_t1, t1_tiekey = task
    _load_universe()
    t0 = time.time()
    split_seed = MASTER_SEED + split_idx
    votes, gb, fbs, U = _G["votes"], _G["gb"], _G["fbs"], _G["U"]

    _, perms, a_int, s_int, ties_a, ties_s = make_split(split_seed, votes)
    leakage_audit(split_seed, votes, perms, a_int, s_int)
    Yb = (s_int == 0).astype(float)
    theta = float(Yb.mean())
    out = dict(split=split_idx, split_seed=split_seed, theta=theta,
               ties_a=ties_a, ties_s=ties_s)

    if do_premise:
        smax = np.empty(U, dtype=np.int64)
        for i in range(U):
            cnt = np.bincount(votes[i][perms[i][HALF:]], minlength=3)
            smax[i] = cnt.max()
        # (1) old SNLI/MNLI label vs scoring-half majority:
        # original-label disagreement with the scoring-half majority
        dis_old = _G["old_int"] != s_int
        # (2) split-half crowd instability: anchor-half majority vs
        # scoring-half majority, a different quantity from (1)
        dis_half = a_int != s_int
        prem = dict(dis_old_all=float(dis_old.mean()),
                    dis_half_all=float(dis_half.mean()))
        n_str = 0
        for name, lo, hi in STRATA:
            mask = (smax >= lo) & (smax <= hi)
            n_str += int(mask.sum())
            prem["share_" + name] = float(mask.mean())
            prem["dis_old_" + name] = (float(dis_old[mask].mean())
                                       if mask.any() else float("nan"))
            prem["dis_half_" + name] = (float(dis_half[mask].mean())
                                        if mask.any() else float("nan"))
        require(n_str == U, "premise strata do not partition the items")
        out["premise"] = prem

    if do_kvote:
        kv_rows = []
        for k in K_LIST:
            ak = np.empty(U, dtype=np.int64)
            ties_k = 0
            for i in range(U):
                lab, tie = half_majority(votes[i][perms[i][:HALF]][:k],
                                         split_seed, i, 0)
                ak[i] = lab
                ties_k += tie
            if k == K_VOTES:
                require(np.array_equal(ak, a_int),
                        "k = 50 anchor labels differ from the split's")
                require(ties_k == ties_a, "k = 50 tie count drift")
            abk = (ak == 0).astype(float)
            budget_k = 5 * N_LAB + 5 * M0 + k * M0
            rng_k = np.random.default_rng([MASTER_SEED, split_idx, k])
            for proxy in PROXIES:
                fb = fbs[proxy]
                th = np.full((len(KV_ARMS), S), np.nan)
                se = np.full((len(KV_ARMS), S), np.nan)
                for s in range(S):
                    iu = rng_k.integers(0, U, N_POOL)
                    il = rng_k.integers(0, U, N_LAB)
                    ia = rng_k.integers(0, U, M0)
                    d = dict(f_u=fb[iu], f_l=fb[il], g_l=gb[il],
                             f_a=fb[ia], g_a=gb[ia], a_a=abk[ia])
                    billed = []
                    for j, name in enumerate(KV_ARMS):
                        if s == 0:
                            dd = TrackingDict(d)
                            t, e = ARMS[name](dd)
                            require(dd.touched == ARM_KEYS[name],
                                    f"arm {name} key access drift")
                            billed.append(kvote_bill(dd, k))
                        else:
                            t, e = ARMS[name](d)
                            billed.append(kvote_bill(d, k))
                        th[j, s], se[j, s] = t, e
                    require(len(set(billed)) == 1,
                            f"unequal vote bills in one k-vote row: "
                            f"{billed}")
                    require(billed[0] == budget_k,
                            f"k-vote row bill {billed[0]} != "
                            f"pinned {budget_k}")
                for j, name in enumerate(KV_ARMS):
                    ok = np.isfinite(th[j]) & np.isfinite(se[j])
                    n_ok = int(ok.sum())
                    if n_ok == 0:
                        cover = bias = mc = hw_med = float("nan")
                    else:
                        hw = Z * se[j][ok]
                        hit = np.abs(th[j][ok] - theta) <= hw
                        cover = float(hit.mean())
                        bias = float(th[j][ok].mean() - theta)
                        mc = float(np.sqrt(cover * (1 - cover) / n_ok))
                        hw_med = float(np.median(hw))
                    kv_rows.append(dict(
                        split=split_idx, split_seed=split_seed, k=k,
                        proxy=proxy, arm=name,
                        theta_s=round(theta, 6), bias=round(bias, 6),
                        coverage=round(cover, 6), mc_se=round(mc, 6),
                        hw_median=round(hw_med, 6), n_ok=n_ok,
                        ties_anchor_k=ties_k, row_budget=budget_k))
        out["kv_rows"] = kv_rows

    if do_table1:
        fb = fbs[T1_PROXY]
        # anchor-half votes of every item in split-permutation order:
        # the vote pool of the table1 module
        av = np.empty((U, HALF), dtype=np.int8)
        for i in range(U):
            av[i] = votes[i][perms[i][:HALF]]
        t1_rows = []
        t1_ties = {}

        def t1_row(family, k, m0, name, vname, stats, ties_k,
                   fresh, leg_l, leg_a):
            cover, bias, mc, hw_med, n_ok = stats
            return dict(
                split=split_idx, split_seed=split_seed, family=family,
                k=k, m0=m0, arm=name, variant=vname,
                theta_s=round(theta, 6), bias=round(bias, 6),
                coverage=round(cover, 6), mc_se=round(mc, 6),
                hw_median=round(hw_med, 6), n_ok=n_ok,
                ties_anchor_draws=ties_k, fresh_votes=fresh,
                legacy_votes_L=leg_l, legacy_votes_A=leg_a)

        # CONTROL family: 4000 fresh single votes as g; no anchor,
        # no old labels. Stream default_rng([MASTER_SEED, split, 41]).
        rng_c = np.random.default_rng([MASTER_SEED, split_idx, T1_TAG])
        th = np.full((len(T1_CONTROL_ARMS), S_t1), np.nan)
        se = np.full((len(T1_CONTROL_ARMS), S_t1), np.nan)
        for s in range(S_t1):
            iu = rng_c.integers(0, U, N_POOL)
            il = rng_c.integers(0, U, T1_BUDGET)
            pos = rng_c.integers(0, HALF, T1_BUDGET)
            gv = (av[il, pos] == 0).astype(float)
            d = dict(f_u=fb[iu], f_l=fb[il], g_l=gv)
            billed = []
            for j, name in enumerate(T1_CONTROL_ARMS):
                if s == 0:
                    dd = TrackingDict(d)
                    t, e = ARMS[name](dd)
                    require(dd.touched == ARM_KEYS[name],
                            f"arm {name} key access drift")
                    billed.append(t1_control_bill(dd))
                else:
                    t, e = ARMS[name](d)
                    billed.append(t1_control_bill(d))
                th[j, s], se[j, s] = t, e
            # budget assertion, control family pin: 4000 + 0
            require(len(set(billed)) == 1,
                    f"unequal vote bills in one control row: {billed}")
            require(billed[0] == (T1_BUDGET, 0, 0),
                    f"control row bill {billed[0]} != pinned "
                    f"({T1_BUDGET}, 0, 0)")
        for j, name in enumerate(T1_CONTROL_ARMS):
            t1_rows.append(t1_row(
                "control", 1, T1_BUDGET, name, "z",
                interval_stats(th[j], se[j], Z, theta), 0,
                T1_BUDGET, 0, 0))

        # ANCHOR family: k-vote anchors on m0 = 4000/k items; old
        # labels as g on L and on the anchor items.
        # Stream default_rng([MASTER_SEED, split, 41, k]).
        for k in K_LIST:
            m0 = T1_BUDGET // k
            tq_k = t_quantile(m0 // 2 - 1)
            rng_k = np.random.default_rng(
                [MASTER_SEED, split_idx, T1_TAG, k])
            ties_k = 0
            th = np.full((len(T1_ANCHOR_ARMS), S_t1), np.nan)
            se = np.full((len(T1_ANCHOR_ARMS), S_t1), np.nan)
            for s in range(S_t1):
                iu = rng_k.integers(0, U, N_POOL)
                il = rng_k.integers(0, U, N_LAB)
                ia = rng_k.integers(0, U, m0)
                # k votes WITHOUT replacement from the item's 50-vote
                # anchor-half pool: the first k entries of the argsort
                # of 50 iid uniforms are a uniform random k-subset
                u = rng_k.random((m0, HALF))
                posm = np.argsort(u, axis=1)[:, :k]
                drawn = av[ia[:, None], posm]
                cnt = np.stack([(drawn == c).sum(axis=1)
                                for c in range(3)], axis=1)
                top = cnt.max(axis=1)
                ak = cnt.argmax(axis=1)
                multi = (cnt == top[:, None]).sum(axis=1) > 1
                # tie coin, implemented key: default_rng([split_seed,
                # item_index, k, draw_index]) with draw_index =
                # s * m0 + j counting anchor-label draws within the
                # (split, k) stream from zero; uniform on tied labels.
                # sensitivity setting "registered": the alternate
                # key (split seed, item index, arm tag
                # k) with NO draw_index, so repeated tied draws of
                # one item share the coin deterministically.
                for j in np.flatnonzero(multi):
                    if t1_tiekey == "registered":
                        coin = np.random.default_rng(
                            [split_seed, int(ia[j]), k])
                    else:
                        coin = np.random.default_rng(
                            [split_seed, int(ia[j]), k, s * m0 + int(j)])
                    tied = np.flatnonzero(cnt[j] == top[j])
                    ak[j] = int(tied[coin.integers(0, tied.size)])
                ties_k += int(multi.sum())
                if s == 0 and k == HALF:
                    # drawing 50 of 50 is the whole pool: non-tied
                    # labels must equal the split's anchor majorities
                    clean = ~multi
                    require(np.array_equal(ak[clean], a_int[ia][clean]),
                            "table1 k = 50 non-tied anchor labels "
                            "drift from the split's anchor majorities")
                abk = (ak == 0).astype(float)
                d = dict(f_u=fb[iu], f_l=fb[il], g_l=gb[il],
                         f_a=fb[ia], g_a=gb[ia], a_a=abk)
                billed = []
                for j, name in enumerate(T1_ANCHOR_ARMS):
                    if s == 0:
                        dd = TrackingDict(d)
                        t, e = ARMS[name](dd)
                        require(dd.touched == ARM_KEYS[name],
                                f"arm {name} key access drift")
                        billed.append(t1_anchor_bill(dd, k))
                    else:
                        t, e = ARMS[name](d)
                        billed.append(t1_anchor_bill(d, k))
                    th[j, s], se[j, s] = t, e
                # budget assertion, anchor family pin: 4000
                # fresh + 1500 old-label on L; the k-dependent 5 * m0
                # old-label votes of the anchor items' old labels (g_a)
                # are asserted too and DISCLOSED, never equalized
                require(len(set(billed)) == 1,
                        f"unequal vote bills in one anchor row: "
                        f"{billed}")
                require(billed[0] == (T1_BUDGET, 5 * N_LAB, 5 * m0),
                        f"anchor row bill {billed[0]} != pinned "
                        f"({T1_BUDGET}, {5 * N_LAB}, {5 * m0})")
            t1_ties[k] = ties_k
            for j, name in enumerate(T1_ANCHOR_ARMS):
                variants = [("z", Z)]
                if name in T1_T_ARMS:
                    # exploratory only: t rule primary at m0 in {25, 50}
                    variants.append(("t_primary_exploratory", tq_k))
                for vname, q in variants:
                    t1_rows.append(t1_row(
                        "anchor", k, m0, name, vname,
                        interval_stats(th[j], se[j], q, theta),
                        ties_k, T1_BUDGET, 5 * N_LAB, 5 * m0))
        out["t1_rows"] = t1_rows
        out["t1_ties"] = t1_ties

    out["elapsed"] = time.time() - t0
    return out


def summarize_kvote(kv_rows):
    out = []
    for k in K_LIST:
        for proxy in PROXIES:
            for name in KV_ARMS:
                sub = [r for r in kv_rows if r["k"] == k
                       and r["proxy"] == proxy and r["arm"] == name]
                cov = np.array([r["coverage"] for r in sub])
                hw = np.array([r["hw_median"] for r in sub])
                bias = np.array([r["bias"] for r in sub])
                out.append(dict(
                    k=k, proxy=proxy, arm=name, n_splits=len(sub),
                    cov_median=round(float(np.median(cov)), 6),
                    cov_p05=round(float(np.percentile(cov, 5)), 6),
                    cov_p95=round(float(np.percentile(cov, 95)), 6),
                    cov_worst_decile_mean=round(
                        worst_decile_mean(cov), 6),
                    hw_med_median=round(float(np.median(hw)), 6),
                    bias_median=round(float(np.median(bias)), 6)))
    return out


def summarize_table1(rows):
    out = []
    seen = []
    for r in rows:
        key = (r["family"], r["k"], r["m0"], r["arm"], r["variant"])
        if key not in seen:
            seen.append(key)
    for family, k, m0, arm, variant in seen:
        sub = [r for r in rows if r["family"] == family
               and r["k"] == k and r["arm"] == arm
               and r["variant"] == variant]
        cov = np.array([r["coverage"] for r in sub], dtype=float)
        hw = np.array([r["hw_median"] for r in sub], dtype=float)
        bias = np.array([r["bias"] for r in sub], dtype=float)
        out.append(dict(
            family=family, k=k, m0=m0, arm=arm, variant=variant,
            n_splits=len(sub),
            cov_median=round(float(np.median(cov)), 6),
            cov_p05=round(float(np.percentile(cov, 5)), 6),
            cov_p95=round(float(np.percentile(cov, 95)), 6),
            cov_worst_decile_mean=round(worst_decile_mean(cov), 6),
            hw_med_median=round(float(np.median(hw)), 6),
            bias_median=round(float(np.median(bias)), 6),
            fresh_votes=sub[0]["fresh_votes"],
            legacy_votes_L=sub[0]["legacy_votes_L"],
            legacy_votes_A=sub[0]["legacy_votes_A"]))
    return out


def write_table1_header(path, splits, S_t1, aux_results,
                        tiekey="implemented"):
    self_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est_hash = hashlib.sha256(
        (HERE / "estimators.py").read_bytes()).hexdigest()
    lines = [
        "E2 strict fixed-4000-vote Table 1, exp11_e2_strict.py",
        f"script sha256 {self_hash}",
        f"estimators.py sha256 {est_hash}",
        f"design {DESIGN}",
        "fixed 4000 fresh votes under unequal disclosed legacy-label "
        "supply, run under the strict within-half splitter",
        f"splits run {splits[0]}..{splits[-1]} ({len(splits)}), "
        f"S {S_t1} per split per family per k (canonical S = 1000)",
        f"master seed {MASTER_SEED}; split i seeds numpy "
        f"default_rng({MASTER_SEED} + i) for the split permutations; "
        "per split the anchor half of each item (first 50 votes of "
        "the split permutation) is the vote pool and the scoring "
        "half defines theta_s exactly as in the prevalence block; "
        "coverage is judged against theta_s within the split",
        f"proxy {T1_PROXY}; N {N_POOL} unlabeled draws per "
        f"replication, with replacement from the {U_EXPECT} item "
        "universe",
        "CONTROL family: 4000 items with replacement, ONE fresh vote "
        "each, drawn uniformly from the item's 50-vote anchor-half "
        "pool (one vote = one draw call, trivially without "
        "replacement within the call; repeated items get independent "
        "calls); the 4000 single votes are the g of gold_only and "
        "ppi; no anchor labels and no old labels; stream "
        f"default_rng([{MASTER_SEED}, split_index, {T1_TAG}]); draw "
        "order per replication: N unlabeled indices, 4000 item "
        "indices, 4000 vote positions",
        "ANCHOR family: for k in {5, 10, 25, 50}, m0 = 4000/k items "
        "with replacement; anchor label = majority of k votes drawn "
        "WITHOUT replacement from the item's anchor-half pool (the "
        "first k entries of the argsort of 50 iid uniforms are a "
        "uniform random k-subset); old labels as g on the n = 300 "
        "labeled sample (g_l) and on the m0 anchor items (g_a); "
        "stream "
        f"default_rng([{MASTER_SEED}, split_index, {T1_TAG}, k]); "
        "draw order per replication: N unlabeled indices, 300 "
        "labeled indices, m0 anchor indices, the (m0, 50) uniform "
        "matrix",
        "tie rule, IMPLEMENTED coin key (an alternate-key variant runs under --table1-tiekey registered): an anchor-label tie is "
        "broken by a fair coin default_rng([split_seed, item_index, "
        "k, draw_index]) with draw_index = s * m0 + j, the running "
        "count of anchor-label draws within the (split, k) stream "
        "from zero, uniform over the tied labels; per-split tie "
        "counts per k are listed below",
        ("tie-key setting: implemented (canonical), the coin key "
         "includes draw_index as documented above; the "
         "alternate-key sensitivity rerun lives in "
         "e2_table1_tiekey_sensitivity*" if tiekey == "implemented"
         else
         "tie-key setting: ALTERNATE-KEY SENSITIVITY RERUN: "
         "coin key default_rng([split_seed, item_index, "
         "k]) with NO draw_index, so repeated tied draws of one "
         "item share the coin deterministically; this run does NOT "
         "replace the canonical e2_table1 outputs"),
        "billing semantics: a fresh vote costs one; an anchor label "
        "costs its k fresh votes; an old SNLI/MNLI label is a "
        "majority of five original votes and costs five OLD-LABEL votes; "
        "model predictions cost zero",
        "pinned bills, PRINTED and never equalized across the "
        f"two families: control {T1_BUDGET} fresh + 0 old-label; anchor "
        f"{T1_BUDGET} fresh + {5 * N_LAB} old-label votes from the "
        f"{N_LAB} five-vote old labels on L",
        "old-label supply disclosure: the anchor-family arms also receive "
        "the anchor items' m0 old labels (g_a), 5 * m0 further "
        "old-label votes per row, k-dependent (k 5: 4000, k 10: 2000, "
        "k 25: 800, k 50: 400); these are part of the old-label supply, "
        "not new votes, and are recomputed and asserted per "
        "replication like every other component",
        "budget assertion: every arm in a row is handed the same "
        "data dict; (fresh, old-label L, old-label A) is recomputed from "
        "the arrays handed to each arm at every replication and "
        "asserted equal across arms and equal to the pinned values; "
        "the run aborts on violation",
        f"control arms ({len(T1_CONTROL_ARMS)}): "
        f"{', '.join(T1_CONTROL_ARMS)}",
        f"anchor arms ({len(T1_ANCHOR_ARMS)}): "
        f"{', '.join(T1_ANCHOR_ARMS)}",
        "post_selection_guard is est_fg_full3, "
        "comparison only",
        "t_primary_exploratory columns for "
        f"{', '.join(sorted(T1_T_ARMS))} at df m0/2 - 1 (399, 199, "
        "79, 39) are EXPLORATORY sensitivity: the t rule is a "
        "pre-specified primary only at m0 in {25, 50}; these rows decide nothing",
        "the k-vote module is a "
        "fixed-m0 label-quality sensitivity diagnostic and does not "
        "certify this fixed-4000 Table 1",
        f"leakage check PASS on all {len(splits)} splits run",
        "tie counts per split (split: k5, k10, k25, k50 anchor-label "
        f"draw ties out of S * m0 = {S_t1} * (800, 400, 160, 80) "
        "draws):",
    ]
    for r in aux_results:
        t = r["t1_ties"]
        lines.append(f"  {r['split']:3d}: {t[5]}, {t[10]}, {t[25]}, "
                     f"{t[50]}  theta_s {r['theta']:.6f}")
    lines.append(f"numpy {np.__version__}, python "
                 f"{sys.version.split()[0]}")
    lines.append(f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"argv {' '.join(sys.argv)}")
    path.write_text("\n".join(lines) + "\n")


def write_kvote_header(path, splits, S, aux_results):
    self_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est_hash = hashlib.sha256(
        (HERE / "estimators.py").read_bytes()).hexdigest()
    lines = [
        "E2 fixed-m0 label-quality sensitivity diagnostic, k-vote "
        "rows, exp11_e2_strict.py",
        f"script sha256 {self_hash}",
        f"estimators.py sha256 {est_hash}",
        f"design {DESIGN}",
        "this module is the fixed-m0 label-quality "
        "sensitivity diagnostic; it does "
        "not certify the fixed-4000 Table 1; the "
        "primary fixed-budget table is e2_table1.csv",
        f"splits run {splits[0]}..{splits[-1]} ({len(splits)}), "
        f"S {S} per split per k per proxy (canonical S = 2000)",
        f"k grid {list(K_LIST)} anchor votes; the anchor label of an "
        "item is the majority of the FIRST k votes of its anchor half "
        "under the split permutation, same tie rule and same coin "
        "seed (split_seed, item_index, half 0) as the k = 50 anchor",
        "same splits as the prevalence block: split i seeds numpy "
        f"default_rng({MASTER_SEED} + i); k-vote resampling stream "
        f"default_rng([{MASTER_SEED}, split_index, k]), independent "
        "of the split rng, so the prevalence outputs are unchanged",
        f"design N {N_POOL} n {N_LAB} m0 {M0}, with replacement from "
        f"the {U_EXPECT} item universe; estimand theta_s as in the "
        "prevalence block; z intervals",
        "SAME-SUPPLY semantics: equal-provision billing "
        "means same base information supply; every arm in a row is "
        "handed the same data dict and billed identically (old label "
        "5 votes, k-vote anchor label k votes, model predictions 0), "
        "recomputed and asserted at every replication; row budget "
        f"5*{N_LAB} + 5*{M0} + k*{M0} votes; no strict cost-matched "
        "claim rides on these rows",
        f"arms ({len(KV_ARMS)}): {', '.join(KV_ARMS)}",
        f"leakage check PASS on all {len(splits)} splits run",
        "per-split k = 50 anchor labels asserted identical to the "
        "split's anchor majorities",
        f"numpy {np.__version__}, python {sys.version.split()[0]}",
        f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"argv {' '.join(sys.argv)}",
    ]
    path.write_text("\n".join(lines) + "\n")


def write_premise(path, splits, aux_results):
    self_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est_hash = hashlib.sha256(
        (HERE / "estimators.py").read_bytes()).hexdigest()

    def q(vals, p):
        return float(np.percentile(np.asarray(vals, dtype=float), p))

    prems = [r["premise"] for r in aux_results]
    lines = [
        "E2 strict-half premise, exp11_e2_strict.py",
        f"script sha256 {self_hash}",
        f"estimators.py sha256 {est_hash}",
        f"design {DESIGN}",
        f"splits {splits[0]}..{splits[-1]} ({len(splits)}); split i "
        f"seeds numpy default_rng({MASTER_SEED} + i); no resampling",
        f"universe {U_EXPECT} items, 100 votes each; anchor half = "
        "first 50 votes of the split permutation, scoring half = "
        "last 50; majorities within-half only, tie -> fair coin "
        "default_rng([split_seed, item_index, half])",
        "difficulty strata by the scoring-half top vote count out of "
        "50 (the 70 to 99 and 51 to 69 percent bands map to the "
        "attainable counts 35..49 and 26..34)",
        "",
        "(1) OLD-LABEL DISAGREEMENT: share of items whose original "
        "SNLI/MNLI label differs from the scoring-half 50-vote "
        "majority, computed under the closed tie rule across all "
        "splits.",
        "",
        "cross-split old-label disagreement share: "
        f"median {q([p['dis_old_all'] for p in prems], 50):.6f}  "
        f"p05 {q([p['dis_old_all'] for p in prems], 5):.6f}  "
        f"p95 {q([p['dis_old_all'] for p in prems], 95):.6f}",
        "",
        ("stratum             item-share median [p05, p95]      "
         "old-vs-scoring disagreement median [p05, p95]"),
    ]
    for name, lo, hi in STRATA:
        sh = [p["share_" + name] for p in prems]
        ds = [p["dis_old_" + name] for p in prems]
        lines.append(
            f"{name:<19} {q(sh, 50):.4f} [{q(sh, 5):.4f}, "
            f"{q(sh, 95):.4f}]            "
            f"{q(ds, 50):.4f} [{q(ds, 5):.4f}, {q(ds, 95):.4f}]")
    lines += [
        "",
        "(2) SPLIT-HALF CROWD INSTABILITY: share of items whose "
        "anchor-half and scoring-half 50-vote majorities differ. "
        "This is a DIFFERENT quantity from (1): it measures the "
        "sampling instability of the crowd majority itself, not the "
        "old label's disagreement with it.",
        "",
        "cross-split split-half instability: "
        f"median {q([p['dis_half_all'] for p in prems], 50):.6f}  "
        f"p05 {q([p['dis_half_all'] for p in prems], 5):.6f}  "
        f"p95 {q([p['dis_half_all'] for p in prems], 95):.6f}",
        "",
        ("stratum             item-share median [p05, p95]      "
         "half-vs-half disagreement median [p05, p95]"),
    ]
    for name, lo, hi in STRATA:
        sh = [p["share_" + name] for p in prems]
        ds = [p["dis_half_" + name] for p in prems]
        lines.append(
            f"{name:<19} {q(sh, 50):.4f} [{q(sh, 5):.4f}, "
            f"{q(sh, 95):.4f}]            "
            f"{q(ds, 50):.4f} [{q(ds, 5):.4f}, {q(ds, 95):.4f}]")
    lines += [
        "",
        "per-split tie counts and disagreements (split: ties anchor, "
        "ties scoring, old-vs-scoring, half-vs-half, theta_s):",
    ]
    for r in aux_results:
        lines.append(
            f"  {r['split']:3d}: {r['ties_a']}, {r['ties_s']}, "
            f"{r['premise']['dis_old_all']:.6f}, "
            f"{r['premise']['dis_half_all']:.6f}, {r['theta']:.6f}")
    lines.append(f"numpy {np.__version__}, python "
                 f"{sys.version.split()[0]}")
    lines.append(f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"argv {' '.join(sys.argv)}")
    path.write_text("\n".join(lines) + "\n")


def worst_decile_mean(x, high_is_bad=False):
    """Mean of the worst tenth of the splits, at least one split."""
    x = np.sort(np.asarray(x, dtype=float))
    k = max(1, x.size // 10)
    return float(x[-k:].mean()) if high_is_bad else float(x[:k].mean())


def summarize(rows, split_results):
    out = []
    for proxy in PROXIES:
        for name in ARMS:
            variants = ["z"] + (["t_primary"] if name in T_ARMS else [])
            for vname in variants:
                sub = [r for r in rows if r["proxy"] == proxy
                       and r["arm"] == name and r["variant"] == vname]
                cov = np.array([r["coverage"] for r in sub])
                hw = np.array([r["hw_median"] for r in sub])
                bias = np.array([r["bias"] for r in sub])
                out.append(dict(
                    proxy=proxy, arm=name, variant=vname, n_splits=len(sub),
                    cov_median=round(float(np.median(cov)), 6),
                    cov_p05=round(float(np.percentile(cov, 5)), 6),
                    cov_p95=round(float(np.percentile(cov, 95)), 6),
                    cov_worst_decile_mean=round(worst_decile_mean(cov), 6),
                    hw_med_median=round(float(np.median(hw)), 6),
                    bias_median=round(float(np.median(bias)), 6)))
    # tie count distribution across splits, one row per half; the
    # worst decile column holds the mean of the highest tie decile
    for key, label in [("ties_a", "tie_count_anchor"),
                       ("ties_s", "tie_count_scoring")]:
        t = np.array([r[key] for r in split_results], dtype=float)
        out.append(dict(
            proxy="", arm=label, variant="", n_splits=t.size,
            cov_median=round(float(np.median(t)), 6),
            cov_p05=round(float(np.percentile(t, 5)), 6),
            cov_p95=round(float(np.percentile(t, 95)), 6),
            cov_worst_decile_mean=round(
                worst_decile_mean(t, high_is_bad=True), 6),
            hw_med_median="", bias_median=""))
    return out


def write_header(path, splits, S, split_results):
    self_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est_hash = hashlib.sha256(
        (HERE / "estimators.py").read_bytes()).hexdigest()
    lines = [
        "E2 strict ChaosNLI runner, exp11_e2_strict.py",
        f"script sha256 {self_hash}",
        f"estimators.py sha256 {est_hash}",
        f"design {DESIGN}",
        f"master seed {MASTER_SEED}; split i uses "
        f"numpy default_rng({MASTER_SEED} + i)",
        f"splits run {splits[0]}..{splits[-1]} ({len(splits)})",
        f"replications per split S {S} (canonical S = 2000)",
        f"design N {N_POOL} n {N_LAB} m0 {M0}, with replacement from "
        f"the {U_EXPECT} item universe",
        f"proxies {', '.join(PROXIES)}",
        "estimand theta_s: share of items whose scoring half 50 vote "
        "majority is entailment, judged within the split",
        "tie rule: within half argmax; tie -> fair coin "
        "default_rng([split_seed, item_index, half]) with half 0 "
        "anchor, 1 scoring, uniform over tied labels",
        f"billing: old label 5 votes, anchor label 50 votes, model "
        f"predictions 0; row budget {ROW_BUDGET} votes, asserted "
        f"equal across arms at every replication",
        f"t_primary variant: t quantile at df m0/2 - 1 = {T_DF} "
        f"(quantile {TQ:.6f}) for arms {', '.join(sorted(T_ARMS))}; "
        "EXPLORATORY sensitivity: the t rule is a pre-specified "
        "primary only at m0 in {25, 50}, so every t_primary row in "
        "e2_strict.csv and e2_strict_summary.csv is exploratory and "
        "decides nothing; all arms report the z variant",
        "post_selection_guard is est_fg_full3, "
        "comparison only",
        f"arms ({len(ARMS)}): {', '.join(ARMS)}",
        "per arm declared keys and votes read per replication:",
    ]
    for name in ARMS:
        touched = sum(VOTES_PER[k] * {"g_l": N_LAB, "g_a": M0, "a_a": M0,
                                      "f_u": N_POOL, "f_l": N_LAB,
                                      "f_a": M0}[k]
                      for k in ARM_KEYS[name])
        lines.append(f"  {name}: keys {', '.join(sorted(ARM_KEYS[name]))}; "
                     f"votes read {touched} of billed {ROW_BUDGET}")
    lines.append(f"leakage check PASS on all {len(splits)} splits run")
    lines.append("tie counts per split (split: anchor, scoring):")
    for r in split_results:
        lines.append(f"  {r['split']:3d}: {r['ties_a']}, {r['ties_s']}"
                     f"  theta_s {r['theta']:.6f}")
    lines.append(f"numpy {np.__version__}, python "
                 f"{sys.version.split()[0]}")
    lines.append(f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"argv {' '.join(sys.argv)}")
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="verification mode: 3 splits, S = 100")
    ap.add_argument("--splits", type=str, default=None,
                    help="inclusive split index range a,b")
    ap.add_argument("--procs", type=int, default=1,
                    help="processes over splits")
    ap.add_argument("--modules", type=str,
                    default="prevalence,kvote,premise,table1",
                    help="comma list from prevalence,kvote,premise,"
                         "table1 (default all)")
    ap.add_argument("--table1-tiekey",
                    choices=["implemented", "registered"],
                    default="implemented",
                    help="tie-key sensitivity: 'registered' uses "
                         "the alternate coin key (split "
                         "seed, item index, k) with no draw_index "
                         "and writes to the tiekey_sensitivity "
                         "names; default 'implemented' leaves the "
                         "canonical outputs untouched")
    args = ap.parse_args()
    require(not (args.smoke and args.splits),
            "--smoke and --splits are mutually exclusive")
    modules = tuple(m.strip() for m in args.modules.split(",") if m)
    require(all(m in MODULES for m in modules) and modules,
            f"--modules entries must come from {MODULES}")
    require(args.table1_tiekey == "implemented"
            or modules == ("table1",),
            "--table1-tiekey registered runs only with "
            "--modules table1, so canonical outputs stay untouched")

    if args.smoke:
        splits, S = list(range(3)), S_SMOKE
    elif args.splits:
        a, b = (int(x) for x in args.splits.split(","))
        require(0 <= a <= b < N_SPLITS, "split range must sit in 0..99")
        splits, S = list(range(a, b + 1)), S_FULL
    else:
        splits, S = list(range(N_SPLITS)), S_FULL

    full = (splits == list(range(N_SPLITS)) and S == S_FULL)
    tag = "" if full else ("_smoke" if args.smoke
                           else f"_part{splits[0]}_{splits[-1]}")

    print(f"E2 strict: {len(splits)} splits, S {S}, procs {args.procs}, "
          f"modules {','.join(modules)}, {DESIGN}")
    audit_arm_keys()
    _load_universe()

    if "prevalence" in modules:
        tasks = [(i, S) for i in splits]
        results = []
        if args.procs > 1:
            with multiprocessing.Pool(args.procs,
                                      initializer=_load_universe) as pool:
                for r in pool.imap_unordered(run_split, tasks):
                    results.append(r)
                    print(f"split {r['split']:3d} seed {r['split_seed']} "
                          f"theta_s {r['theta']:.4f} ties anchor "
                          f"{r['ties_a']} scoring {r['ties_s']} audit "
                          f"PASS {r['elapsed']:.1f}s")
        else:
            for t in tasks:
                r = run_split(t)
                results.append(r)
                print(f"split {r['split']:3d} seed {r['split_seed']} "
                      f"theta_s {r['theta']:.4f} ties anchor "
                      f"{r['ties_a']} scoring {r['ties_s']} audit PASS "
                      f"{r['elapsed']:.1f}s")
        results.sort(key=lambda r: r["split"])
        rows = [row for r in results for row in r["rows"]]

        row_path = OUT / f"e2_strict{tag}.csv"
        with open(row_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        summ = summarize(rows, results)
        summ_path = OUT / f"e2_strict_summary{tag}.csv"
        with open(summ_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summ[0]))
            w.writeheader()
            w.writerows(summ)

        head_path = OUT / f"e2_strict_header{tag}.txt"
        write_header(head_path, splits, S, results)

        print(f"wrote {row_path.name}, {summ_path.name}, "
              f"{head_path.name}")
        print("cross split coverage summary, roberta-large proxy:")
        for r in summ:
            if r["proxy"] == "roberta-large":
                print(f"  {r['arm']:>21} {r['variant']:>9} "
                      f"median {r['cov_median']:.3f} "
                      f"p05 {r['cov_p05']:.3f} p95 {r['cov_p95']:.3f} "
                      f"worst decile {r['cov_worst_decile_mean']:.3f}")
        for r in summ:
            if r["arm"].startswith("tie_count"):
                print(f"  {r['arm']}: median {r['cov_median']} "
                      f"p05 {r['cov_p05']} p95 {r['cov_p95']} "
                      f"top decile mean {r['cov_worst_decile_mean']}")

    do_kvote = "kvote" in modules
    do_premise = "premise" in modules
    do_table1 = "table1" in modules
    # canonical S = 1000 for table1; smoke runs scale down
    S_t1 = S_TABLE1 if S == S_FULL else S
    if do_kvote or do_premise or do_table1:
        aux_tasks = [(i, S, do_kvote, do_premise, do_table1, S_t1,
                      args.table1_tiekey) for i in splits]
        aux_results = []
        if args.procs > 1:
            with multiprocessing.Pool(args.procs,
                                      initializer=_load_universe) as pool:
                for r in pool.imap_unordered(run_aux_split, aux_tasks):
                    aux_results.append(r)
                    print(f"aux split {r['split']:3d} audit PASS "
                          f"{r['elapsed']:.1f}s")
        else:
            for t in aux_tasks:
                r = run_aux_split(t)
                aux_results.append(r)
                print(f"aux split {r['split']:3d} audit PASS "
                      f"{r['elapsed']:.1f}s")
        aux_results.sort(key=lambda r: r["split"])

        if do_kvote:
            kv_rows = [row for r in aux_results for row in r["kv_rows"]]
            kv_path = OUT / f"e2_kvote{tag}.csv"
            with open(kv_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(kv_rows[0]))
                w.writeheader()
                w.writerows(kv_rows)
            kv_summ = summarize_kvote(kv_rows)
            kvs_path = OUT / f"e2_kvote_summary{tag}.csv"
            with open(kvs_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(kv_summ[0]))
                w.writeheader()
                w.writerows(kv_summ)
            kvh_path = OUT / f"e2_kvote_header{tag}.txt"
            write_kvote_header(kvh_path, splits, S, aux_results)
            print(f"wrote {kv_path.name}, {kvs_path.name}, "
                  f"{kvh_path.name}")
            print("k-vote fixed-m0 label-quality sensitivity "
                  "diagnostic (does not "
                  "certify the fixed-4000 Table 1), "
                  "cross split coverage, roberta-large proxy:")
            for r in kv_summ:
                if r["proxy"] == "roberta-large":
                    print(f"  k={r['k']:2d} {r['arm']:>12} "
                          f"median {r['cov_median']:.3f} "
                          f"p05 {r['cov_p05']:.3f} "
                          f"p95 {r['cov_p95']:.3f} "
                          f"hw {r['hw_med_median']:.4f}")

        if do_table1:
            t1_rows = [row for r in aux_results for row in r["t1_rows"]]
            t1_base = ("e2_table1" if args.table1_tiekey == "implemented"
                       else "e2_table1_tiekey_sensitivity")
            t1_path = OUT / f"{t1_base}{tag}.csv"
            with open(t1_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(t1_rows[0]))
                w.writeheader()
                w.writerows(t1_rows)
            t1_summ = summarize_table1(t1_rows)
            t1s_path = OUT / f"{t1_base}_summary{tag}.csv"
            with open(t1s_path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(t1_summ[0]))
                w.writeheader()
                w.writerows(t1_summ)
            t1h_path = OUT / f"{t1_base}_header{tag}.txt"
            write_table1_header(t1h_path, splits, S_t1, aux_results,
                                args.table1_tiekey)
            if args.table1_tiekey == "registered":
                print("alternate-tie-key sensitivity rerun; "
                      "canonical e2_table1 outputs untouched")
            print(f"wrote {t1_path.name}, {t1s_path.name}, "
                  f"{t1h_path.name}")
            print("table1 billing per row, printed and never "
                  "equalized across families:")
            print(f"  control: {T1_BUDGET} fresh + 0 old-label votes")
            for k in K_LIST:
                m0 = T1_BUDGET // k
                print(f"  anchor k={k:2d} (m0 {m0:4d}): {T1_BUDGET} "
                      f"fresh + {5 * N_LAB} old-label (L old labels) + "
                      f"{5 * m0} old-label (A old labels)")
            print("table1 cross split coverage (z variants):")
            for r in t1_summ:
                if r["variant"] == "z":
                    print(f"  {r['family']:>7} k={r['k']:2d} "
                          f"m0={r['m0']:4d} {r['arm']:>20} "
                          f"median {r['cov_median']:.3f} "
                          f"p05 {r['cov_p05']:.3f} "
                          f"p95 {r['cov_p95']:.3f} "
                          f"worst decile "
                          f"{r['cov_worst_decile_mean']:.3f} "
                          f"hw {r['hw_med_median']:.4f} "
                          f"bias {r['bias_median']:+.4f}")

        if do_premise:
            prem_path = OUT / f"e2_premise{tag}.txt"
            write_premise(prem_path, splits, aux_results)
            d_o = [r["premise"]["dis_old_all"] for r in aux_results]
            d_h = [r["premise"]["dis_half_all"] for r in aux_results]
            print(f"wrote {prem_path.name}; old-vs-scoring median "
                  f"{float(np.median(d_o)):.4f} "
                  f"p05 {float(np.percentile(d_o, 5)):.4f} "
                  f"p95 {float(np.percentile(d_o, 95)):.4f}; "
                  f"split-half instability median "
                  f"{float(np.median(d_h)):.4f} "
                  f"p05 {float(np.percentile(d_h, 5)):.4f} "
                  f"p95 {float(np.percentile(d_h, 95)):.4f}")


if __name__ == "__main__":
    main()
