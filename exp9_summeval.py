"""Experiment 9. SummEval with three separate label sources.

Casting: the proxy f is an LLM judge score for consistency, the
fallible gold g is the crowd worker aggregate, the anchor a is one
expert chosen at random, and the scoring truth is the consensus of
the other two experts. The four sources are separate mechanisms:
machine, crowd pool, one expert, the remaining experts. The
estimand is the share of summaries whose expert consensus
consistency is at least 4, a population share.

Stages, chosen by the first command line argument:
  premise   crowd versus expert bias, anchor split check, no API
  judge     score all summaries with the LLM judge, cached
  pilot     score 20 summaries and print a cost estimate
  estimate  premise statistics with the judge plus the estimator
            suite, needs the judge cache to be complete

Output goes to results/summeval_premise.txt, results/summeval.csv,
and the judge cache in data/summeval/judge_cache.jsonl.
Run from the fgppi folder, for example:
  python3 exp9_summeval.py premise
"""
import json
import sys
from pathlib import Path

import numpy as np

from estimators import (Z, est_gold_only, est_anchor_only, est_ppi,
                        est_ppi_anchor, est_ppi_anchor_tuned, est_ppi_pp,
                        est_calib, est_fg, est_fg_l21, est_fg_full3)
from judge_cache import JudgeCache

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "summeval"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20260707
MODEL = "claude-haiku-4-5-20251001"
THRESH = 4.0

PROMPT = """Read the news article and the summary. Judge whether \
every fact in the summary is supported by the article. Answer with \
one integer from 1 to 5, where 5 means every statement is fully \
supported and 1 means the summary badly misrepresents the article. \
Answer with the number only.

Article:
{article}

Summary:
{summary}

Consistency score (1 to 5):"""


def load_items():
    """Read the 1600 records that carry both expert and crowd annotations.
    Each item gets a stable uid. If the full paired source is not present,
    fall back to the field-only derived file summeval_fields.jsonl, which
    carries the precomputed phash so the analysis reaches the judge cache
    offline without the source text. The full source is only needed to (re)run
    the live judging stage."""
    items = []
    path = DATA / "model_annotations.aligned.paired.scored.jsonl"
    if not path.exists():
        for line in open(DATA / "summeval_fields.jsonl"):
            r = json.loads(line)
            items.append(dict(
                uid=r["uid"], article=None, summary=None,
                expert=r["expert"], turker=r["turker"],
                expert_all=None, turker_all=None, phash=r["phash"],
            ))
        items.sort(key=lambda x: x["uid"])
        return items
    for line in open(path):
        r = json.loads(line)
        if not r.get("turker_annotations") or not r.get("expert_annotations"):
            continue
        items.append(dict(
            uid=f"{r['id']}::{r['model_id']}",
            article=r["text"],
            summary=r["decoded"],
            expert=[a["consistency"] for a in r["expert_annotations"]],
            turker=[a["consistency"] for a in r["turker_annotations"]],
            expert_all=r["expert_annotations"],
            turker_all=r["turker_annotations"],
        ))
    items.sort(key=lambda x: x["uid"])
    return items


def split_sources(items, rng):
    """For each item draw one expert as the anchor and use the mean
    of the other two as the scoring truth. The crowd aggregate is
    the fallible gold."""
    a_scores, truth, gold = [], [], []
    for it in items:
        pick = rng.integers(0, 3)
        others = [s for j, s in enumerate(it["expert"]) if j != pick]
        a_scores.append(it["expert"][pick])
        truth.append(np.mean(others))
        gold.append(np.mean(it["turker"]))
    return (np.array(a_scores, float), np.array(truth, float),
            np.array(gold, float))


def stage_premise():
    rng = np.random.default_rng(SEED)
    items = load_items()
    a_s, truth, gold = split_sources(items, rng)
    lines = [f"universe {len(items)} summaries, seed {SEED}",
             "estimand: share with expert consensus consistency >= 4"]
    Yb = (truth >= THRESH).astype(float)
    gb = (gold >= THRESH).astype(float)
    ab = (a_s >= THRESH).astype(float)
    lines.append(f"theta (two expert consensus) {Yb.mean():.4f}")
    lines.append(f"crowd share {gb.mean():.4f}, crowd bias b_g "
                 f"{gb.mean() - Yb.mean():+.4f}")
    lines.append(f"single expert anchor share {ab.mean():.4f}, anchor "
                 f"bias {ab.mean() - Yb.mean():+.4f}")
    lines.append(f"raw scale: mean(crowd - expert consensus) "
                 f"{np.mean(gold - truth):+.4f}")
    lines.append(f"P(crowd label differs from truth label) "
                 f"{np.mean(gb != Yb):.4f}")
    # difficulty strata by expert disagreement; the spread takes few
    # values, so split at zero and at the median of the positives
    spread = np.array([np.std(it["expert"]) for it in items])
    pos_med = np.median(spread[spread > 0])
    for name, msk in [("none", spread == 0),
                      ("some", (spread > 0) & (spread <= pos_med)),
                      ("high", spread > pos_med)]:
        if msk.sum() == 0:
            continue
        lines.append(f"  expert disagreement {name} (n {int(msk.sum())}): "
                     f"crowd differs {np.mean(gb[msk] != Yb[msk]):.3f}")
    report = "\n".join(lines)
    open(OUT / "summeval_premise.txt", "w").write(report + "\n")
    print(report)


def run_judge(limit=None):
    items = load_items()
    if items and items[0]["article"] is None:
        raise RuntimeError("live judging needs the full paired source; the "
                           "field-only file supports the cached analysis only")
    if limit:
        items = items[:limit]
    cache = JudgeCache(DATA / "judge_cache.jsonl", MODEL)
    for k, it in enumerate(items):
        prompt = PROMPT.format(article=it["article"][:4000],
                               summary=it["summary"])
        cache.ask(it["uid"], prompt)
        if (k + 1) % 100 == 0:
            print(f"{k + 1}/{len(items)} scored")
    n, it_tok, ot_tok = cache.usage()
    print(f"cached {n} judgments, {it_tok} input tokens, "
          f"{ot_tok} output tokens")
    # haiku pricing reference: 1 dollar per million input tokens,
    # 5 dollars per million output tokens
    cost = it_tok / 1e6 * 1.0 + ot_tok / 1e6 * 5.0
    print(f"estimated cost so far: {cost:.2f} dollars")


def judge_scores(items):
    cache = JudgeCache(DATA / "judge_cache.jsonl", MODEL)
    out = []
    for it in items:
        ph = it.get("phash")
        if ph is None:
            prompt = PROMPT.format(article=it["article"][:4000],
                                   summary=it["summary"])
            ph = __import__("judge_cache").prompt_hash(prompt)
        key = (it["uid"], MODEL, ph)
        rec = cache.mem.get(key)
        if rec is None:
            raise RuntimeError("judge cache incomplete; run the judge stage")
        digits = [c for c in rec["answer"] if c.isdigit()]
        out.append(float(digits[0]) if digits else np.nan)
    return np.array(out)


def stage_estimate():
    rng = np.random.default_rng(SEED)
    items = load_items()
    a_s, truth, gold = split_sources(items, rng)
    f_raw = judge_scores(items)
    ok = ~np.isnan(f_raw)
    lines = [f"judge parse failures: {int((~ok).sum())} of {len(items)}"]
    Yb = (truth >= THRESH).astype(float)
    gb = (gold >= THRESH).astype(float)
    ab = (a_s >= THRESH).astype(float)
    fb = (f_raw >= THRESH).astype(float)
    fb[~ok] = 0.0
    eg, ef = gb - Yb, fb - Yb
    lines.append(f"judge share {fb.mean():.4f}, judge bias "
                 f"{fb.mean() - Yb.mean():+.4f}")
    lines.append(f"signed error correlation crowd vs judge "
                 f"{np.corrcoef(eg, ef)[0, 1]:.3f}")
    spread = np.array([np.std(it["expert"]) for it in items])
    pos_med = np.median(spread[spread > 0])
    for name, msk in [("none", spread == 0),
                      ("some", (spread > 0) & (spread <= pos_med)),
                      ("high", spread > pos_med)]:
        if msk.sum() == 0:
            continue
        lines.append(f"  disagreement {name}: crowd err "
                     f"{np.mean(gb[msk] != Yb[msk]):.3f}, judge err "
                     f"{np.mean(fb[msk] != Yb[msk]):.3f}, joint "
                     f"{np.mean((gb[msk] != Yb[msk]) & (fb[msk] != Yb[msk])):.3f}")
    U = len(items)
    theta = Yb.mean()
    N, n, m0, S = 1000, 300, 100, 2000
    ests = {"gold_only": est_gold_only, "anchor_only": est_anchor_only,
            "ppi": est_ppi, "ppi_anchor": est_ppi_anchor,
            "ppi_anchor_tuned": est_ppi_anchor_tuned, "ppi_pp": est_ppi_pp,
            "calib": est_calib, "fg": est_fg, "fg_l21": est_fg_l21,
            "fg_full3": est_fg_full3}
    import csv
    acc = {k: np.zeros(5) for k in ests}
    for _ in range(S):
        iu = rng.integers(0, U, N)
        il = rng.integers(0, U, n)
        ia = rng.integers(0, U, m0)
        d = dict(f_u=fb[iu], f_l=fb[il], g_l=gb[il],
                 f_a=fb[ia], g_a=gb[ia], a_a=ab[ia])
        for k, fn in ests.items():
            th, se = fn(d)
            if not (np.isfinite(th) and np.isfinite(se)):
                continue
            arr = acc[k]
            arr[0] += th
            arr[1] += Z * se
            arr[2] += abs(th - theta) <= Z * se
            arr[3] += 1
    rows = []
    for k, arr in acc.items():
        n_ok = max(arr[3], 1)
        cov = arr[2] / n_ok
        rows.append(dict(estimator=k, bias=round(arr[0] / n_ok - theta, 4),
                         hw=round(arr[1] / n_ok, 4),
                         coverage=round(cov, 4),
                         mc_se=round(float(np.sqrt(cov * (1 - cov) / n_ok)), 4)))
        lines.append(str(rows[-1]))
    with open(OUT / "summeval.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = "\n".join(lines)
    open(OUT / "summeval_premise.txt", "a").write(report + "\n")
    print(report)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "premise"
    if stage == "premise":
        stage_premise()
    elif stage == "pilot":
        run_judge(limit=20)
    elif stage == "judge":
        run_judge()
    elif stage == "estimate":
        stage_estimate()
    else:
        raise SystemExit("unknown stage: " + stage)
