"""Experiment 13. E4 SummEval three-estimand runner.

Imports the data plumbing of exp9_summeval.py (load_items and the
PROMPT) unchanged and reads the judge caches, never writing them.
Computes three estimands under expert-role rotation.

Design.

Universe. The 1600 article-system pairs of exp9 (100 CNN/DailyMail
articles x 16 systems, complete grid, asserted), each with three
expert and five turker consistency scores. Column casting: the
proxy f is the LLM judge score binarized at >= 4, the fallible gold
g is the turker mean binarized at >= 4, the anchor a is the
held-out expert's score binarized at >= 4, and Y is the consensus
of the other two experts, 1 when their mean is at least 4 (the
exp9 THRESH = 4.0 binarizations, under parser v2).

Rotations. Each of the three experts serves once as the
held-out anchor; the estimand of rotation r is theta_r, the share of
the (post-drop) universe with mean of the other two experts >= 4.
All three rotations are computed and reported.

Judge models and parser. Primary
claude-haiku-4-5-20251001; robustness arms claude-sonnet-5 and
claude-opus-4-8, all read from the same judge caches, all fully
reported, never selected on results. Parser v2 under the
LEADING-TOKEN rule: the response's first whitespace-delimited token
must be exactly one digit 1 to 5; any text BEFORE the first digit
token makes the response MISSING; explanation text AFTER a valid
leading digit token does not invalidate it. The public cache stores
only each reply's first whitespace-delimited token, so the strict
single-token and v1 readings run on that stored token; they are
reported per model for auditability only and cannot recover the
historical full-response diagnostics. The ANALYSIS uses the
leading-token rule.
Missing rows are dropped symmetrically across arms: for each model
the post-drop rows ARE the finite universe of that model's
analysis, every arm samples the same reduced universe, and theta is
computed on it (a universe with rows lacking f would make the
target unattainable for every f-arm and would let asymmetric
supplies leak in).

Estimand (i), fixed-1600. The exp9 row-iid design: N = 1000,
n = 300, m0 = 100 drawn with replacement from the (post-drop)
universe, S = 2000 replications, coverage of the z intervals judged
against the rotation's finite-set theta. This block is the row-iid
analysis and it DOUBLES as the labeled
row-iid control for the cluster estimands; it certifies nothing
about new articles or systems.

Estimand (ii), new articles. Article-cluster bootstrap,
B = 2000 replicates: resample the 100 articles with replacement,
keep all 16 systems per drawn article (a twice-drawn article
contributes its cells twice), drop the induced cells missing for the
model, draw ONE (N, n, m0) sample inside the resampled universe, and
record each arm's point estimate. The percentile interval (2.5,
97.5) over the B replicates is the arm's interval; covered means the
original-universe theta of the rotation lies inside it.

Estimand (iii), new articles and new systems. Two-way
pigeonhole cluster bootstrap: resample the 100 articles AND the 16
systems independently with replacement and take the induced cells;
everything else as in (ii). The estimand (ii) run doubles as the
one-way labeled control for this crossed claim, and the estimand (i)
block as its row-iid control.

Seeds. Replicate b of estimand e uses numpy
default_rng([20260707, e, b]) with e in {2, 3}; the pin is extended
to estimand (i) with e = 1 and b the replication index. Draw order
inside one replicate, fixed: article indices, then (iii only) system
indices, then per model in fixed order (haiku, sonnet, opus)
the N unlabeled, n labeled, m0 anchor indices. Rotations share the
sample (they differ only in the a and Y columns), so --procs and the
model or rotation subset never change any drawn number.

Outputs: results/e4_summeval.csv,
results/e4_summeval_summary.csv, results/e4_summeval_header.txt.
Smoke runs write suffixed names so the canonical files only ever
come from a full run.

Run from the fgppi folder:
  python3 exp13_e4_summeval.py            full run
  python3 exp13_e4_summeval.py --smoke    rotation 0, primary model,
                                          S = 100, B = 100
  python3 exp13_e4_summeval.py --procs 6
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
    Z,
    est_gold_only, est_anchor_only, est_ppi, est_ppi_anchor,
    est_fg, est_fg_full, est_fg_full3,
    est_fg_ridge, est_fg_crossfit, est_fg_composite,
)
from exp9_summeval import load_items, PROMPT, THRESH
from judge_cache import prompt_hash

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "summeval"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

DESIGN = "E4 SummEval three-estimand design"
MASTER_SEED = 20260707
N_POOL, N_LAB, M0 = 1000, 300, 100
S_FULL, B_FULL = 2000, 2000
S_SMOKE, B_SMOKE = 100, 100
N_ART, N_SYS = 100, 16
U_EXPECT = 1600

# primary first; the two robustness arms are fully
# reported, never selected on results
MODELS = ["claude-haiku-4-5-20251001", "claude-sonnet-5",
          "claude-opus-4-8"]
ROTS = (0, 1, 2)

EID_I, EID_II, EID_III, EID_IC = 1, 2, 3, 4
EST_NAME = {EID_I: "i_fixed_1600", EID_II: "ii_new_articles",
            EID_III: "iii_new_articles_systems",
            EID_IC: "i_common1582_sensitivity"}
INF_NAME = {EID_I: "row_iid_analytic_z",
            EID_II: "article_cluster_boot_percentile",
            EID_III: "twoway_pigeonhole_boot_percentile",
            EID_IC: "row_iid_analytic_z"}

# complete-case relabel for informative missingness: sonnet's 18 parser
# drops are INFORMATIVE (dropped-row expert-truth positive rate about
# 0.72 vs about 0.90 retained), so its estimand-(i) target is the
# fixed-1582 complete-case share, not fixed-1600. Haiku and opus keep
# 1600. The three models are therefore SAME-DESIGN but
# DIFFERENT-COMPLETE-CASE-TARGET; the i_common1582_sensitivity block
# restricts all three to sonnet's 1582 retained rows for a genuine
# same-estimand comparison.
COMPLETE_CASE_MODELS = {"claude-sonnet-5"}


def est_i_label(model):
    """Estimand-(i) label per model: complete-case models carry their
    post-drop size, models with no drop keep i_fixed_1600."""
    return ("i_fixed_1582_completecase" if model in COMPLETE_CASE_MODELS
            else "i_fixed_1600")

ARMS = {
    "anchor_only": est_anchor_only,
    "ppi_anchor": est_ppi_anchor,
    "fg": est_fg,
    "fg_full": est_fg_full,
    # post_selection_guard: an independent comparison arm only,
    # never a composite fallback
    "post_selection_guard": est_fg_full3,
    "fg_ridge": est_fg_ridge,
    "fg_crossfit": est_fg_crossfit,
    "fg_composite": est_fg_composite,
    # biased-gold references: these treat the turker aggregate as
    # truth and are reported as references, not as valid methods
    "gold_only": est_gold_only,
    "ppi": est_ppi,
}
ARM_NAMES = list(ARMS)

# declared data keys each arm reads; verified against true accesses
ARM_KEYS = {
    "anchor_only": {"a_a"},
    "ppi_anchor": {"f_u", "f_a", "a_a"},
    "fg": {"f_u", "f_l", "g_l", "g_a", "a_a"},
    "fg_full": {"f_u", "f_l", "g_l", "g_a", "a_a"},
    "post_selection_guard": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "fg_ridge": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "fg_crossfit": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "fg_composite": {"f_u", "f_l", "g_l", "f_a", "g_a", "a_a"},
    "gold_only": {"g_l"},
    "ppi": {"f_u", "f_l", "g_l"},
}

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


def parse_v2(answer):
    """Parser v2, the LEADING-TOKEN
    rule: the response's first whitespace-delimited token must be
    exactly one digit 1 to 5; any text before the first digit token
    is MISSING; explanation after a valid leading digit token does
    not invalidate it. This is the ANALYSIS rule."""
    toks = answer.split()
    if toks and len(toks[0]) == 1 and toks[0] in "12345":
        return float(toks[0])
    return np.nan


def parse_strict(answer):
    """The strict single-token reading (whole stripped
    response exactly one digit); used ONLY for the reported per-model
    count, never for analysis."""
    s = answer.strip()
    if len(s) == 1 and s in "12345":
        return float(s)
    return np.nan


def parse_v1(answer):
    """The exp9 parser (first digit anywhere), used ONLY to
    report the v1 to v2 reclassification delta, never for analysis."""
    digits = [c for c in answer if c.isdigit()]
    return float(digits[0]) if digits else np.nan


def _load_universe():
    """Load items, caches, and every derived array once per process."""
    if _G:
        return
    items = load_items()
    U = len(items)
    require(U == U_EXPECT, f"universe has {U} items, expected {U_EXPECT}")
    arts = sorted({it["uid"].split("::")[0] for it in items})
    syss = sorted({it["uid"].split("::")[1] for it in items})
    require(len(arts) == N_ART and len(syss) == N_SYS,
            f"grid is {len(arts)} articles x {len(syss)} systems, "
            f"expected {N_ART} x {N_SYS}")
    a_ix = {a: i for i, a in enumerate(arts)}
    s_ix = {s: i for i, s in enumerate(syss)}
    cell = np.full((N_ART, N_SYS), -1, dtype=np.int64)
    for i, it in enumerate(items):
        a, s = it["uid"].split("::")
        cell[a_ix[a], s_ix[s]] = i
    require(int((cell >= 0).sum()) == U_EXPECT,
            "the article x system grid is not complete")
    _G["cell"] = cell

    expert = np.array([it["expert"] for it in items], dtype=float)
    require(expert.shape == (U, 3), "expected exactly 3 experts per item")
    turker_mean = np.array([np.mean(it["turker"]) for it in items])
    # binarizations at THRESH = 4.0
    _G["gb"] = (turker_mean >= THRESH).astype(float)
    Yb, ab = {}, {}
    for r in ROTS:
        others = [j for j in range(3) if j != r]
        Yb[r] = (expert[:, others].mean(axis=1) >= THRESH).astype(float)
        ab[r] = (expert[:, r] >= THRESH).astype(float)
    _G["Yb"], _G["ab"] = Yb, ab

    mem = {}
    for line in open(DATA / "judge_cache.jsonl"):
        rec = __import__("json").loads(line)
        mem[(rec["uid"], rec["model"], rec["phash"])] = rec
    phashes = [it["phash"] if it.get("phash") is not None
               else prompt_hash(PROMPT.format(article=it["article"][:4000],
                                              summary=it["summary"]))
               for it in items]
    fb, mask, missing, strict_miss, v1_delta = {}, {}, {}, {}, {}
    for m in MODELS:
        score = np.full(U, np.nan)
        strict = 0
        delta = 0
        for i, it in enumerate(items):
            rec = mem.get((it["uid"], m, phashes[i]))
            require(rec is not None,
                    f"judge cache incomplete for {m} at {it['uid']}")
            score[i] = parse_v2(rec["answer"])
            if np.isnan(parse_strict(rec["answer"])):
                strict += 1
            if np.isnan(score[i]) and not np.isnan(parse_v1(rec["answer"])):
                delta += 1
        ok = ~np.isnan(score)
        fb[m] = (score >= THRESH).astype(float)
        mask[m] = ok
        missing[m] = int((~ok).sum())
        strict_miss[m] = strict
        v1_delta[m] = delta
    _G["fb"], _G["mask"] = fb, mask
    _G["missing"], _G["strict_miss"] = missing, strict_miss
    _G["v1_delta"] = v1_delta
    # post-drop universe per model: the symmetric-drop rule makes the
    # remaining rows the finite population of that model's analysis
    _G["rows_v"] = {m: np.flatnonzero(mask[m]) for m in MODELS}
    _G["theta"] = {m: {r: float(Yb[r][_G["rows_v"][m]].mean())
                       for r in ROTS} for m in MODELS}
    # common complete-case universe: the rows every model retains.
    # In these caches only sonnet drops (18), so this equals sonnet's
    # 1582 retained rows; taken as the intersection to stay correct if
    # a future cache drops rows for another model too.
    common = mask[MODELS[0]].copy()
    for m in MODELS[1:]:
        common &= mask[m]
    _G["common_rows"] = np.flatnonzero(common)
    # Y is expert-based, model-independent, so theta on the common
    # universe is one number per rotation shared by all three models
    _G["theta_common"] = {r: float(Yb[r][_G["common_rows"]].mean())
                          for r in ROTS}
    # informative-missingness diagnostic for the header: sonnet's
    # dropped vs retained expert-truth positive rate per rotation
    smask = mask["claude-sonnet-5"]
    _G["snt_drop_pos"] = {r: float(Yb[r][~smask].mean()) for r in ROTS}
    _G["snt_keep_pos"] = {r: float(Yb[r][smask].mean()) for r in ROTS}


def run_i_chunk(task):
    """Estimand (i) replications lo..hi-1: the exp9 row-iid
    design on each model's post-drop universe, all rotations and arms
    on shared index draws."""
    lo, hi, model_ids, rot_ids = task
    _load_universe()
    fb, gb, ab = _G["fb"], _G["gb"], _G["ab"]
    th = np.full((len(model_ids), len(rot_ids), len(ARM_NAMES), hi - lo),
                 np.nan)
    se = np.full_like(th, np.nan)
    for s in range(lo, hi):
        rng = np.random.default_rng([MASTER_SEED, EID_I, s])
        for mi, m_idx in enumerate(model_ids):
            m = MODELS[m_idx]
            rv = _G["rows_v"][m]
            Ub = rv.size
            iu = rv[rng.integers(0, Ub, N_POOL)]
            il = rv[rng.integers(0, Ub, N_LAB)]
            ia = rv[rng.integers(0, Ub, M0)]
            base = dict(f_u=fb[m][iu], f_l=fb[m][il], g_l=gb[il],
                        f_a=fb[m][ia], g_a=gb[ia])
            for ri, r in enumerate(rot_ids):
                # one shared data dict per (model, rotation): every
                # arm sees the identical post-drop sample, so the
                # missing-row drop is symmetric by construction
                d = dict(base, a_a=ab[r][ia])
                for ai, name in enumerate(ARM_NAMES):
                    t, e = ARMS[name](d)
                    th[mi, ri, ai, s - lo] = t
                    se[mi, ri, ai, s - lo] = e
    return (EID_I, lo, th, se)


def run_ic_chunk(task):
    """Common-1582 sensitivity replications lo..hi-1: the exp9 row-iid
    design restricted to the common complete-case universe (sonnet's
    1582 retained rows) for EVERY model, so the three models share one
    finite target and the comparison is genuinely same-estimand. Own
    seed stream default_rng([MASTER_SEED, EID_IC, s])."""
    lo, hi, model_ids, rot_ids = task
    _load_universe()
    fb, gb, ab = _G["fb"], _G["gb"], _G["ab"]
    rv = _G["common_rows"]
    Ub = rv.size
    th = np.full((len(model_ids), len(rot_ids), len(ARM_NAMES), hi - lo),
                 np.nan)
    se = np.full_like(th, np.nan)
    for s in range(lo, hi):
        rng = np.random.default_rng([MASTER_SEED, EID_IC, s])
        for mi, m_idx in enumerate(model_ids):
            m = MODELS[m_idx]
            iu = rv[rng.integers(0, Ub, N_POOL)]
            il = rv[rng.integers(0, Ub, N_LAB)]
            ia = rv[rng.integers(0, Ub, M0)]
            base = dict(f_u=fb[m][iu], f_l=fb[m][il], g_l=gb[il],
                        f_a=fb[m][ia], g_a=gb[ia])
            for ri, r in enumerate(rot_ids):
                d = dict(base, a_a=ab[r][ia])
                for ai, name in enumerate(ARM_NAMES):
                    t, e = ARMS[name](d)
                    th[mi, ri, ai, s - lo] = t
                    se[mi, ri, ai, s - lo] = e
    return (EID_IC, lo, th, se)


def run_boot_chunk(task):
    """Estimand (ii) or (iii) replicates lo..hi-1: resample the
    universe, drop the model's missing induced cells, draw ONE
    (N, n, m0) sample inside it, record every arm's point estimate."""
    eid, lo, hi, model_ids, rot_ids = task
    _load_universe()
    cell, fb, gb, ab = _G["cell"], _G["fb"], _G["gb"], _G["ab"]
    th = np.full((len(model_ids), len(rot_ids), len(ARM_NAMES), hi - lo),
                 np.nan)
    for b in range(lo, hi):
        rng = np.random.default_rng([MASTER_SEED, eid, b])
        arts = rng.integers(0, N_ART, N_ART)
        if eid == EID_III:
            sys_d = rng.integers(0, N_SYS, N_SYS)
            rows = cell[np.ix_(arts, sys_d)].ravel()
        else:
            rows = cell[arts].ravel()
        for mi, m_idx in enumerate(model_ids):
            m = MODELS[m_idx]
            rv = rows[_G["mask"][m][rows]]
            Ub = rv.size
            require(Ub >= M0, f"resampled universe for {m} has only "
                              f"{Ub} valid cells at replicate {b}")
            iu = rv[rng.integers(0, Ub, N_POOL)]
            il = rv[rng.integers(0, Ub, N_LAB)]
            ia = rv[rng.integers(0, Ub, M0)]
            base = dict(f_u=fb[m][iu], f_l=fb[m][il], g_l=gb[il],
                        f_a=fb[m][ia], g_a=gb[ia])
            for ri, r in enumerate(rot_ids):
                d = dict(base, a_a=ab[r][ia])
                for ai, name in enumerate(ARM_NAMES):
                    th[mi, ri, ai, b - lo] = ARMS[name](d)[0]
    return (eid, lo, th, None)


def collect(tasks, procs, worker):
    """Run the chunk tasks, serially or in a pool, and stitch the
    chunk arrays back in replicate order per estimand."""
    parts = {}
    if procs > 1:
        with multiprocessing.Pool(procs, initializer=_load_universe) as pool:
            for eid, lo, th, se in pool.imap_unordered(worker, tasks):
                parts.setdefault(eid, []).append((lo, th, se))
                print(f"  estimand {EST_NAME[eid]} chunk at {lo} done")
    else:
        for t in tasks:
            eid, lo, th, se = worker(t)
            parts.setdefault(eid, []).append((lo, th, se))
            print(f"  estimand {EST_NAME[eid]} chunk at {lo} done")
    out = {}
    for eid, chunks in parts.items():
        chunks.sort(key=lambda c: c[0])
        th = np.concatenate([c[1] for c in chunks], axis=3)
        se = (np.concatenate([c[2] for c in chunks], axis=3)
              if chunks[0][2] is not None else None)
        out[eid] = (th, se)
    return out


def rows_estimand_i(eid, th, se, model_ids, rot_ids, S):
    """Per (model, rotation, arm): coverage of the z intervals over
    the S replications against the rotation's theta on that block's
    universe. The point column is the mean estimate; the ci columns
    are the MEDIAN interval endpoints (each replication has its own
    interval).

    eid selects the block: EID_I is the per-model post-drop universe
    (sonnet's rows relabeled i_fixed_1582_completecase); EID_IC is
    the shared common-1582 universe (all three models labeled
    i_common1582_sensitivity, one theta per rotation)."""
    common = eid == EID_IC
    rows = []
    for mi, m_idx in enumerate(model_ids):
        m = MODELS[m_idx]
        if common:
            label = EST_NAME[EID_IC]
            pdu = int(_G["common_rows"].size)
        else:
            label = est_i_label(m)
            pdu = int(_G["rows_v"][m].size)
        for ri, r in enumerate(rot_ids):
            theta = _G["theta_common"][r] if common else _G["theta"][m][r]
            for ai, name in enumerate(ARM_NAMES):
                t, e = th[mi, ri, ai], se[mi, ri, ai]
                ok = np.isfinite(t) & np.isfinite(e)
                n_ok = int(ok.sum())
                if n_ok == 0:
                    cov = bias = mc = hw = lo = hi = pt = float("nan")
                else:
                    hwv = Z * e[ok]
                    cov = float((np.abs(t[ok] - theta) <= hwv).mean())
                    bias = float(t[ok].mean() - theta)
                    mc = float(np.sqrt(cov * (1 - cov) / n_ok))
                    hw = float(np.median(hwv))
                    lo = float(np.median(t[ok] - hwv))
                    hi = float(np.median(t[ok] + hwv))
                    pt = float(t[ok].mean())
                rows.append(dict(
                    estimand=label, inference=INF_NAME[eid],
                    rotation=r, model=m, arm=name,
                    theta=round(theta, 6), point=round(pt, 6),
                    ci_lo=round(lo, 6), ci_hi=round(hi, 6),
                    covered=round(cov, 6), bias=round(bias, 6),
                    hw=round(hw, 6), mc_se=round(mc, 6), n_ok=n_ok,
                    missing_n=_G["missing"][m], reps=S,
                    post_drop_universe=pdu))
    return rows


def rows_bootstrap(eid, th, model_ids, rot_ids, B):
    """Per (model, rotation, arm): the percentile interval (2.5,
    97.5) over the B replicate point estimates; covered means the
    original-universe theta lies inside it; the point column is the
    median replicate estimate."""
    rows = []
    for mi, m_idx in enumerate(model_ids):
        m = MODELS[m_idx]
        for ri, r in enumerate(rot_ids):
            theta = _G["theta"][m][r]
            for ai, name in enumerate(ARM_NAMES):
                t = th[mi, ri, ai]
                tf = t[np.isfinite(t)]
                n_ok = int(tf.size)
                if n_ok == 0:
                    lo = hi = pt = bias = hw = float("nan")
                    cov = float("nan")
                else:
                    lo, hi = (float(x) for x in
                              np.percentile(tf, [2.5, 97.5]))
                    pt = float(np.median(tf))
                    bias = float(tf.mean() - theta)
                    hw = (hi - lo) / 2.0
                    cov = float(lo <= theta <= hi)
                rows.append(dict(
                    estimand=EST_NAME[eid], inference=INF_NAME[eid],
                    rotation=r, model=m, arm=name,
                    theta=round(theta, 6), point=round(pt, 6),
                    ci_lo=round(lo, 6), ci_hi=round(hi, 6),
                    covered=round(cov, 6), bias=round(bias, 6),
                    hw=round(hw, 6), mc_se=float("nan"), n_ok=n_ok,
                    missing_n=_G["missing"][m], reps=B,
                    post_drop_universe=int(_G["rows_v"][m].size)))
    return rows


def summarize(rows):
    """Aggregate over the rotations per (estimand, model, arm). For
    estimand (i) the cov columns aggregate per-rotation coverage
    rates; for (ii) and (iii) they aggregate the 0/1 covered flags,
    so cov_mean is the share of rotations covered."""
    out = []
    seen = []
    for r in rows:
        key = (r["estimand"], r["inference"], r["model"], r["arm"])
        if key not in seen:
            seen.append(key)
    for estimand, inference, model, arm in seen:
        sub = [r for r in rows if r["estimand"] == estimand
               and r["model"] == model and r["arm"] == arm]
        cov = np.array([r["covered"] for r in sub], dtype=float)
        hw = np.array([r["hw"] for r in sub], dtype=float)
        bias = np.array([r["bias"] for r in sub], dtype=float)
        out.append(dict(
            estimand=estimand, inference=inference, model=model,
            arm=arm, n_rot=len(sub),
            cov_mean=round(float(cov.mean()), 6),
            cov_min=round(float(cov.min()), 6),
            cov_max=round(float(cov.max()), 6),
            hw_median=round(float(np.median(hw)), 6),
            bias_median=round(float(np.median(bias)), 6),
            missing_n=sub[0]["missing_n"],
            post_drop_universe=sub[0]["post_drop_universe"]))
    return out


def write_header(path, model_ids, rot_ids, S, B):
    self_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est_hash = hashlib.sha256(
        (HERE / "estimators.py").read_bytes()).hexdigest()

    def _fh(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()
    # provenance of every input the result depends on: the imported loader and
    # PROMPT, the prompt-hash helper, the builder that produced the field-only
    # derivative, that derivative itself, and the judge cache of scores.
    exp9_hash = _fh(HERE / "exp9_summeval.py")
    jc_hash = _fh(HERE / "judge_cache.py")
    build_hash = _fh(HERE / "summeval_build.py")
    fields_hash = _fh(DATA / "summeval_fields.jsonl")
    cache_hash = _fh(DATA / "judge_cache.jsonl")
    lines = [
        "E4 SummEval three-estimand runner, exp13_e4_summeval.py",
        f"script sha256 {self_hash}",
        f"estimators.py sha256 {est_hash}",
        f"exp9_summeval.py sha256 {exp9_hash}",
        f"judge_cache.py sha256 {jc_hash}",
        f"summeval_build.py sha256 {build_hash}",
        f"field data summeval_fields.jsonl sha256 {fields_hash}",
        f"judge cache judge_cache.jsonl sha256 {cache_hash}",
        f"design {DESIGN}",
        "three estimands, expert role "
        "rotation, parser v2, three judge models from the judge "
        "caches",
        f"universe {U_EXPECT} article-system pairs ({N_ART} articles x "
        f"{N_SYS} systems, complete grid asserted); consistency "
        f"dimension; exp9 binarizations at threshold {THRESH}",
        f"models run: {', '.join(MODELS[i] for i in model_ids)} "
        "(primary first; robustness arms all fully "
        "reported, never selected on results)",
        f"rotations run: {', '.join(str(r) for r in rot_ids)} (rotation "
        "r holds out expert r as the anchor; Y = 1 if the mean of the "
        "other two experts >= 4, the exp9 consensus; g = turker mean "
        ">= 4; f = judge score >= 4 under parser v2)",
        "parser v2: the "
        "LEADING-TOKEN rule; the response's first whitespace-delimited "
        "token must be exactly one digit 1 to 5; any text BEFORE the "
        "first digit token makes the response MISSING; explanation "
        "AFTER a valid "
        "leading digit token does not invalidate it; "
        "the strict single-token reading "
        "('exact digit match', the whole stored answer exactly one "
        "digit) is reported as a diagnostic only, not used for "
        "analysis; on the shipped first-token cache it coincides with "
        "the leading-token rule by construction; both "
        "counts are reported below and the ANALYSIS uses the "
        "leading-token rule",
        "missing counts per model (of 1600): leading-token missing "
        "(the analysis rule), strict single-token missing (reported "
        "only), and the parser v1 (first digit "
        "anywhere, the exp9 parser) to v2 reclassification "
        "delta:",
    ]
    for m in MODELS:
        lines.append(f"  {m}: v2 leading-token missing "
                     f"{_G['missing'][m]}, strict single-token missing "
                     f"{_G['strict_miss'][m]}, v1-parsable reclassified "
                     f"missing under v2 {_G['v1_delta'][m]}, post-drop "
                     f"universe {_G['rows_v'][m].size}")
    lines += [
        "missing policy: rows with missing judge output are dropped "
        "symmetrically across arms (one shared data dict per "
        "replicate, model, and rotation); the post-drop "
        "rows are the finite universe of that model's analysis and "
        "theta is computed on it, so the drop count is identical "
        "across arms by construction and the target is attainable for "
        "every arm; under the leading-token rule the drops are "
        + ", ".join(str(_G["missing"][m]) for m in MODELS)
        + f" of {U_EXPECT} rows for the three models in fixed "
        "order, small, outcome-enriched but immaterial (shift below 0.005)",
        "theta per model and rotation (post-drop universe):",
    ]
    for m in MODELS:
        lines.append("  " + m + ": " + ", ".join(
            f"rot {r} {_G['theta'][m][r]:.6f}" for r in ROTS)
            + f"  (post-drop universe {_G['rows_v'][m].size})")
    lines += [
        "SAME-DESIGN, DIFFERENT-COMPLETE-CASE-TARGET: the three "
        "models share the exp9 design but "
        "NOT one estimand. Sonnet drops 18 rows and those drops are "
        "INFORMATIVE -- the dropped rows' expert-truth positive rate "
        "is about " + f"{np.mean([_G['snt_drop_pos'][r] for r in ROTS]):.4f}"
        " versus about "
        + f"{np.mean([_G['snt_keep_pos'][r] for r in ROTS]):.4f}"
        " on the retained rows (per rotation "
        + ", ".join(f"rot {r} {_G['snt_drop_pos'][r]:.4f} vs "
                    f"{_G['snt_keep_pos'][r]:.4f}" for r in ROTS)
        + ") -- so sonnet's estimand-(i) target is the FIXED-1582 "
        "COMPLETE-CASE share, labeled i_fixed_1582_completecase, and "
        "is model-specific complete-case robustness, NOT a "
        "same-estimand comparison against haiku or opus. Haiku and "
        "opus keep the full 1600 rows (label i_fixed_1600). Haiku is "
        "the PRIMARY analysis. The per-row post_drop_universe column "
        "(1600/1582/1600) makes each row's target size explicit.",
        "i_common1582_sensitivity: to recover a genuine same-estimand "
        "three-model comparison, all three models are ALSO restricted "
        "to the common complete-case universe (the "
        f"{_G['common_rows'].size} rows every model retains, here "
        "sonnet's retained rows) and estimand (i) is recomputed there; "
        "on this common universe theta is one number per rotation "
        "shared by all three models ("
        + ", ".join(f"rot {r} {_G['theta_common'][r]:.6f}" for r in ROTS)
        + "); these rows carry estimand label i_common1582_sensitivity "
        "and post_drop_universe 1582",
        f"estimand (i) fixed-1600: the exp9 row-iid design N {N_POOL} "
        f"n {N_LAB} m0 {M0} with replacement, S {S} (canonical "
        f"S = 2000), z intervals, finite-set coverage against the "
        "rotation's theta; this row-iid block DOUBLES as the labeled "
        "row-iid control for estimands (ii) and (iii) and certifies "
        "nothing about new articles or systems",
        f"estimand (ii) new articles: article-cluster bootstrap, B {B} "
        "(canonical B = 2000); per replicate the 100 articles "
        "are resampled with replacement keeping all 16 systems per "
        "drawn article, the model's missing induced cells are dropped, "
        "ONE (N, n, m0) sample is drawn inside the resampled universe, "
        "and each arm's point estimate is recorded; the percentile "
        "interval (2.5, 97.5) over the B replicates is the interval; "
        "covered = original-universe theta inside it",
        f"estimand (iii) new articles and systems: two-way pigeonhole "
        f"cluster bootstrap, B {B}; articles and systems resampled "
        "independently with replacement, induced cells taken, then as "
        "in (ii); the estimand (ii) run doubles as the one-way labeled "
        "control for this crossed claim",
        f"seeds: replicate b of estimand e uses numpy "
        f"default_rng([{MASTER_SEED}, e, b]), e in "
        "{2, 3}; the pin is extended to estimand (i) with e = 1 and "
        "to the i_common1582_sensitivity block with e = 4, b the "
        "replication index; draw order inside a replicate: article "
        "indices, (iii only) system indices, then per model in "
        "fixed order the N unlabeled, n labeled, m0 anchor "
        "indices; rotations share the sample, so --procs and subset "
        "runs change no drawn number",
        "csv reading notes: for the row-iid estimands (i_fixed_1600, "
        "i_fixed_1582_completecase, i_common1582_sensitivity) the "
        "point column is the mean estimate, ci_lo/ci_hi are the MEDIAN "
        "per-replication interval endpoints, and covered is the "
        "coverage rate; for (ii) and (iii) point is the median "
        "replicate estimate, ci_lo/ci_hi the percentile bounds, "
        "covered the 0/1 flag, and hw half the interval length; the "
        "per-row post_drop_universe column gives that row's target "
        "size (1600/1582/1600 for the fixed rows, 1582 for the common "
        "block)",
        f"arms ({len(ARMS)}): {', '.join(ARM_NAMES)}",
        "post_selection_guard is est_fg_full3, "
        "comparison only; gold_only and ppi are the "
        "biased-gold references (they treat the turker aggregate as "
        "truth)",
        f"numpy {np.__version__}, python {sys.version.split()[0]}",
        f"timestamp {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"argv {' '.join(sys.argv)}",
    ]
    path.write_text("\n".join(lines) + "\n")


def chunk_ranges(total, size):
    return [(lo, min(lo + size, total)) for lo in range(0, total, size)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true",
                    help="verification mode: rotation 0, primary "
                         "model, S = 100, B = 100")
    ap.add_argument("--procs", type=int, default=1,
                    help="processes over replicate chunks")
    args = ap.parse_args()

    if args.smoke:
        S, B = S_SMOKE, B_SMOKE
        model_ids, rot_ids = [0], [0]
    else:
        S, B = S_FULL, B_FULL
        model_ids, rot_ids = list(range(len(MODELS))), list(ROTS)
    tag = "" if not args.smoke else "_smoke"

    print(f"E4 SummEval: models {len(model_ids)}, rotations "
          f"{len(rot_ids)}, S {S}, B {B}, procs {args.procs}, "
          f"{DESIGN}")
    t0 = time.time()
    audit_arm_keys()
    _load_universe()
    for m in MODELS:
        print(f"  {m}: v2 leading-token missing {_G['missing'][m]} of "
              f"{U_EXPECT} (strict single-token {_G['strict_miss'][m]}, "
              f"v1-parsable reclassified {_G['v1_delta'][m]}), "
              f"post-drop universe {_G['rows_v'][m].size}")

    csize = 250
    tasks_i = [(lo, hi, model_ids, rot_ids)
               for lo, hi in chunk_ranges(S, csize)]
    tasks_ic = [(lo, hi, model_ids, rot_ids)
                for lo, hi in chunk_ranges(S, csize)]
    tasks_b = [(eid, lo, hi, model_ids, rot_ids)
               for eid in (EID_II, EID_III)
               for lo, hi in chunk_ranges(B, csize)]
    got_i = collect(tasks_i, args.procs, run_i_chunk)
    got_ic = collect(tasks_ic, args.procs, run_ic_chunk)
    got_b = collect(tasks_b, args.procs, run_boot_chunk)

    th_i, se_i = got_i[EID_I]
    rows = rows_estimand_i(EID_I, th_i, se_i, model_ids, rot_ids, S)
    th_ic, se_ic = got_ic[EID_IC]
    rows += rows_estimand_i(EID_IC, th_ic, se_ic, model_ids, rot_ids, S)
    for eid in (EID_II, EID_III):
        rows += rows_bootstrap(eid, got_b[eid][0], model_ids, rot_ids, B)

    row_path = OUT / f"e4_summeval{tag}.csv"
    with open(row_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summ = summarize(rows)
    summ_path = OUT / f"e4_summeval_summary{tag}.csv"
    with open(summ_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    head_path = OUT / f"e4_summeval_header{tag}.txt"
    write_header(head_path, model_ids, rot_ids, S, B)
    print(f"wrote {row_path.name}, {summ_path.name}, {head_path.name} "
          f"in {time.time() - t0:.1f}s")

    print("estimand (i) coverage per rotation, primary model "
          f"({est_i_label(MODELS[0])}):")
    for r in rows:
        if (r["estimand"] == est_i_label(MODELS[0])
                and r["model"] == MODELS[0]):
            print(f"  rot {r['rotation']} {r['arm']:>20} "
                  f"cov {r['covered']:.3f} hw {r['hw']:.4f} "
                  f"bias {r['bias']:+.4f}")

    if len(model_ids) > 1:
        print("i_common1582_sensitivity: same-estimand three-model "
              "coverage (cov_mean over rotations):")
        for r in summ:
            if r["estimand"] == EST_NAME[EID_IC]:
                print(f"  {r['model']:>26} {r['arm']:>20} "
                      f"cov_mean {r['cov_mean']:.3f} "
                      f"(min {r['cov_min']:.3f} max {r['cov_max']:.3f}) "
                      f"hw {r['hw_median']:.4f}")
    for eid in (EID_II, EID_III):
        print(f"estimand {EST_NAME[eid]} covered flags "
              f"(rotation: arm ci [lo, hi]), primary model:")
        for r in rows:
            if r["estimand"] == EST_NAME[eid] and r["model"] == MODELS[0]:
                print(f"  rot {r['rotation']} {r['arm']:>20} "
                      f"covered {int(r['covered'])} "
                      f"[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] "
                      f"theta {r['theta']:.4f}")


if __name__ == "__main__":
    main()
