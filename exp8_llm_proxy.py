"""Experiment 8. An LLM judge as the proxy on ChaosNLI.

The main paper's ChaosNLI study uses a 2020 classifier as the
proxy. Here the proxy is a real LLM judge doing zero shot NLI, so
the motivating setting and the experiment finally match. The
protocol is the split vote protocol of experiment 3: the anchor is
the majority of one half of the votes, all scoring uses the
majority of the other half.

Stages, chosen by the first command line argument:
  pilot     score 20 items and print a cost estimate
  judge     score all 3113 items with the LLM judge, cached
  estimate  premise statistics for the LLM proxy plus the
            estimator suite, needs the judge cache to be complete

Output goes to results/llm_proxy_premise.txt and
results/llm_proxy.csv; the judge cache lives in
data/chaosnli_judge_cache.jsonl inside this folder.
Run from the fgppi folder, for example:
  python3 exp8_llm_proxy.py pilot
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

from estimators import (Z, est_gold_only, est_anchor_only, est_ppi,
                        est_ppi_anchor, est_ppi_anchor_tuned, est_ppi_pp,
                        est_calib, est_fg, est_fg_l21, est_fg_full3)
from exp3_chaosnli import load_items, split_votes, DATA
from judge_cache import JudgeCache, prompt_hash

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20260707
MODEL = "claude-haiku-4-5-20251001"

PROMPT = """Premise: {premise}

Hypothesis: {hypothesis}

Given the premise, is the hypothesis entailed, neutral, or \
contradicted? Answer with exactly one letter: e for entailment, \
n for neutral, c for contradiction."""

CACHE = HERE / "data" / "chaosnli_judge_cache.jsonl"


def load_texts():
    texts = {}
    for name in ["chaosNLI_snli.jsonl", "chaosNLI_mnli_m.jsonl"]:
        for line in open(DATA / "chaosNLI_v1.0" / name):
            r = json.loads(line)
            texts[r["uid"]] = (r["example"]["premise"],
                               r["example"]["hypothesis"])
    return texts


def build_prompt(texts, uid):
    p, h = texts[uid]
    return PROMPT.format(premise=p[:2000], hypothesis=h[:500])


def run_judge(limit=None):
    items, _ = load_items()
    texts = load_texts()
    if limit:
        items = items[:limit]
    CACHE.parent.mkdir(exist_ok=True)
    cache = JudgeCache(CACHE, MODEL)
    for k, it in enumerate(items):
        cache.ask(it["uid"], build_prompt(texts, it["uid"]))
        if (k + 1) % 250 == 0:
            print(f"{k + 1}/{len(items)} scored")
    n, it_tok, ot_tok = cache.usage()
    cost = it_tok / 1e6 * 1.0 + ot_tok / 1e6 * 5.0
    print(f"cached {n}, {it_tok} in tokens, {ot_tok} out tokens, "
          f"about {cost:.2f} dollars")


def judge_labels(items, texts):
    cache = JudgeCache(CACHE, MODEL)
    out = []
    for it in items:
        prompt = build_prompt(texts, it["uid"])
        rec = cache.mem.get((it["uid"], MODEL, prompt_hash(prompt)))
        if rec is None:
            raise RuntimeError("judge cache incomplete; run the judge stage")
        ans = rec["answer"].strip().lower()
        lab = next((c for c in ans if c in "enc"), None)
        out.append(lab if lab else "n")
    return np.array(out)


def stage_estimate():
    rng = np.random.default_rng(SEED)
    items, _ = load_items()
    texts = load_texts()
    U = len(items)
    anchor_maj, score_maj = split_votes(items, rng)
    old = np.array([it["old"] for it in items])
    roberta = np.array([it["roberta-large"] for it in items])
    llm = judge_labels(items, texts)

    lines = [f"universe {U} items, judge {MODEL}, seed {SEED}"]
    err_llm = np.mean(llm != score_maj)
    err_rob = np.mean(roberta != score_maj)
    err_old = np.mean(old != score_maj)
    lines.append(f"P(llm differs from scoring majority) {err_llm:.3f}")
    lines.append(f"P(roberta differs) {err_rob:.3f}, "
                 f"P(old gold differs) {err_old:.3f}")
    lines.append(f"P(llm agrees with roberta) {np.mean(llm == roberta):.3f}")
    ent = np.array([it["entropy"] for it in items])
    terc = np.quantile(ent, [1 / 3, 2 / 3])
    for name, msk in [("low", ent <= terc[0]),
                      ("mid", (ent > terc[0]) & (ent <= terc[1])),
                      ("high", ent > terc[1])]:
        lines.append(f"  entropy {name}: llm err "
                     f"{np.mean(llm[msk] != score_maj[msk]):.3f}, gold err "
                     f"{np.mean(old[msk] != score_maj[msk]):.3f}, joint "
                     f"{np.mean((llm[msk] != score_maj[msk]) & (old[msk] != score_maj[msk])):.3f}")

    Yb = (score_maj == "e").astype(float)
    gb = (old == "e").astype(float)
    fb = (llm == "e").astype(float)
    ab = (anchor_maj == "e").astype(float)
    eg, ef = gb - Yb, fb - Yb
    lines.append(f"entailment share: theta {Yb.mean():.4f}, gold bias "
                 f"{gb.mean() - Yb.mean():+.4f}, llm bias "
                 f"{fb.mean() - Yb.mean():+.4f}")
    lines.append(f"signed error correlation gold vs llm "
                 f"{np.corrcoef(eg, ef)[0, 1]:.3f}")

    theta = Yb.mean()
    N, n, m0, S = 2000, 300, 80, 2000
    ests = {"gold_only": est_gold_only, "anchor_only": est_anchor_only,
            "ppi": est_ppi, "ppi_anchor": est_ppi_anchor,
            "ppi_anchor_tuned": est_ppi_anchor_tuned, "ppi_pp": est_ppi_pp,
            "calib": est_calib, "fg": est_fg, "fg_l21": est_fg_l21,
            "fg_full3": est_fg_full3}
    acc = {k: np.zeros(4) for k in ests}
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
    with open(OUT / "llm_proxy.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = "\n".join(lines)
    open(OUT / "llm_proxy_premise.txt", "w").write(report + "\n")
    print(report)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if stage == "pilot":
        run_judge(limit=20)
    elif stage == "judge":
        run_judge()
    elif stage == "estimate":
        stage_estimate()
    else:
        raise SystemExit("unknown stage: " + stage)
