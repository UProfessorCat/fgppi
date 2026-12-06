"""Experiment 3. ChaosNLI study with a split vote protocol.

This study avoids a circularity in a naive design where the full 100
vote majority would serve as both the anchor and the scoring truth.
The 100 votes of each item
are split at random into two halves of 50. The anchor uses the
majority of the first half. All scoring uses the majority of the
second half. The two halves share no votes.

Outputs go to results/chaosnli_premise.txt and results/chaosnli.csv.
Run from the fgppi folder: python3 exp3_chaosnli.py
"""
import csv
import json
from pathlib import Path

import numpy as np

from estimators import (
    Z, est_gold_only, est_anchor_only, est_ppi, est_ppi_anchor, est_ppi_pp,
    est_calib, est_rg, est_rg_anchor, est_fg, est_fg_l21, est_fg_full, est_fg_full3,
    est_ppi_anchor_tuned,
)

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data" / "chaosnli"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20260707
rng = np.random.default_rng(SEED)

LBL = {"entailment": "e", "neutral": "n", "contradiction": "c"}
ORDER = ["e", "n", "c"]

ESTS = {
    "gold_only": est_gold_only, "anchor_only": est_anchor_only,
    "ppi": est_ppi, "ppi_anchor": est_ppi_anchor, "ppi_pp": est_ppi_pp,
    "calib": est_calib, "rg": est_rg, "rg_anchor": est_rg_anchor,
    "fg": est_fg, "fg_l21": est_fg_l21, "fg_full": est_fg_full,
    "fg_full3": est_fg_full3,
    "ppi_anchor_tuned": est_ppi_anchor_tuned,
}


def load_items():
    items = []
    for name in ["chaosNLI_snli.jsonl", "chaosNLI_mnli_m.jsonl"]:
        for line in open(DATA / "chaosNLI_v1.0" / name):
            r = json.loads(line)
            counts = np.array([r["label_counter"].get(k, 0) for k in ORDER])
            items.append(dict(uid=r["uid"], counts=counts, old=r["old_label"],
                              entropy=r["entropy"]))
    preds = json.load(open(DATA / "model_predictions" /
                           "model_predictions_for_snli_mnli.json"))
    models = list(preds.keys())
    for it in items:
        for mdl in models:
            it[mdl] = LBL[preds[mdl][it["uid"]]["predicted_label"]]
    return items, models


def split_votes(items, rng):
    """Split each item's 100 votes into two halves of 50.

    Returns the majority label of the anchor half and of the scoring
    half. A tie inside a half is broken by the full vote majority.
    """
    anchor_maj, score_maj = [], []
    for it in items:
        c = it["counts"]
        half = rng.multivariate_hypergeometric(c, 50)
        other = c - half
        full_win = ORDER[int(np.argmax(c))]
        for cnt, out in [(half, anchor_maj), (other, score_maj)]:
            top = np.flatnonzero(cnt == cnt.max())
            out.append(ORDER[int(top[0])] if len(top) == 1 else full_win)
    return np.array(anchor_maj), np.array(score_maj)


def coverage_run(theta, Yb, gb, fb, ab, S=2000, N=2000, n=300, m0=80):
    """Design based resampling. Each run draws fresh index samples."""
    U = Yb.size
    acc = {k: np.zeros(5) for k in ESTS}
    for _ in range(S):
        iu = rng.integers(0, U, N)
        il = rng.integers(0, U, n)
        ia = rng.integers(0, U, m0)
        d = dict(f_u=fb[iu], f_l=fb[il], g_l=gb[il],
                 f_a=fb[ia], g_a=gb[ia], a_a=ab[ia])
        for k, fn in ESTS.items():
            th, se = fn(d)
            if not (np.isfinite(th) and np.isfinite(se)):
                continue
            a = acc[k]
            a[0] += th
            a[1] += th * th
            a[2] += Z * se
            a[3] += abs(th - theta) <= Z * se
            a[4] += 1
    rows = []
    for k, a in acc.items():
        n_ok = max(a[4], 1)
        mean_th = a[0] / n_ok
        cover = a[3] / n_ok
        rows.append(dict(estimator=k, bias=round(mean_th - theta, 4),
                         hw=round(a[2] / n_ok, 4), coverage=round(cover, 4),
                         mc_se=round(np.sqrt(cover * (1 - cover) / n_ok), 4),
                         n_ok=int(a[4])))
    return rows


def main():
    items, models = load_items()
    U = len(items)
    ent = np.array([it["entropy"] for it in items])
    old = np.array([it["old"] for it in items])
    full_maj = np.array([ORDER[int(np.argmax(it["counts"]))] for it in items])
    bins = np.digitize(ent, np.quantile(ent, [1 / 3, 2 / 3]))
    lines = [f"universe {U} items, seed {SEED}"]

    anchor_maj, score_maj = split_votes(items, rng)
    agree = (anchor_maj == score_maj).mean()
    lines.append(f"anchor half agrees with scoring half on {agree:.3f} of items")

    proxy = np.array([it["roberta-large"] for it in items])
    g_err = (old != score_maj)
    f_err = (proxy != score_maj)
    lines.append(f"P(old label differs from scoring majority) {g_err.mean():.3f}")
    for b, tag in [(0, "low"), (1, "mid"), (2, "high")]:
        msk = bins == b
        lines.append(f"  entropy {tag}: gold {g_err[msk].mean():.3f} "
                     f"model {f_err[msk].mean():.3f} "
                     f"both {(g_err[msk] & f_err[msk]).mean():.3f}")
    low = bins == 0
    lines.append(f"low entropy subset only: P(old differs) {g_err[low].mean():.3f}")

    eg = (old == "e").astype(float) - (score_maj == "e").astype(float)
    ef = (proxy == "e").astype(float) - (score_maj == "e").astype(float)
    lines.append(f"signed error correlation, split reference "
                 f"{np.corrcoef(eg, ef)[0, 1]:.3f}")
    eg_f = (old == "e").astype(float) - (full_maj == "e").astype(float)
    ef_f = (proxy == "e").astype(float) - (full_maj == "e").astype(float)
    lines.append(f"signed error correlation, full reference for comparison "
                 f"{np.corrcoef(eg_f, ef_f)[0, 1]:.3f}")

    rows = []
    Yb = (score_maj == "e").astype(float)
    gb = (old == "e").astype(float)
    ab = (anchor_maj == "e").astype(float)
    theta = Yb.mean()
    lines.append(f"prevalence estimand, theta {theta:.4f}")
    lines.append(f"anchor label differs from scoring label on "
                 f"{(anchor_maj != score_maj).mean():.3f} of items")
    for mdl in ["roberta-large", "bert-base"]:
        fb = (np.array([it[mdl] for it in items]) == "e").astype(float)
        for r in coverage_run(theta, Yb, gb, fb, ab):
            rows.append(dict(block="prevalence", proxy=mdl, **r))

    dsplit = (anchor_maj == "e").mean() - (score_maj == "e").mean()
    lines.append(f"realized split offset for the e share {dsplit:+.5f}")
    lines.append("anchor size scaling, fg and fg_full3 coverage:")
    fb_diag = (proxy == "e").astype(float)
    for m0_ in [80, 200, 400]:
        hit = {"fg": 0, "fg_full3": 0}
        S_ = 2000
        for _ in range(S_):
            iu = rng.integers(0, U, 2000)
            il = rng.integers(0, U, 300)
            ia = rng.integers(0, U, m0_)
            d = dict(f_u=fb_diag[iu], f_l=fb_diag[il], g_l=gb[il],
                     f_a=fb_diag[ia], g_a=gb[ia], a_a=ab[ia])
            for k in hit:
                th, se = ESTS[k](d)
                hit[k] += abs(th - theta) <= Z * se
        lines.append(f"  m0 {m0_}: fg {hit['fg'] / S_:.3f} "
                     f"fg_full3 {hit['fg_full3'] / S_:.3f}")

    lines.append("robustness over three extra splits, fg_full3 coverage:")
    for rep in range(3):
        am2, sm2 = split_votes(items, rng)
        Y2 = (sm2 == "e").astype(float)
        a2 = (am2 == "e").astype(float)
        fb = (proxy == "e").astype(float)
        res = coverage_run(Y2.mean(), Y2, gb, fb, a2, S=800)
        cov = [r["coverage"] for r in res if r["estimator"] == "fg_full3"][0]
        naive = [r["coverage"] for r in res if r["estimator"] == "ppi"][0]
        lines.append(f"  split {rep + 2}: fg_full3 {cov:.3f} ppi {naive:.3f}")

    lines.append("all 36 model pairs, gap measured against scoring majority:")
    accs_true = {m: (np.array([it[m] for it in items]) == score_maj).mean()
                 for m in models}
    accs_old = {m: (np.array([it[m] for it in items]) == old).mean()
                for m in models}
    flips, gaps = 0, []
    pair_rows = []
    for i, m1 in enumerate(models):
        for m2 in models[i + 1:]:
            tg = accs_true[m1] - accs_true[m2]
            og = accs_old[m1] - accs_old[m2]
            gaps.append(abs(og - tg))
            if np.sign(tg) != np.sign(og) and abs(tg) > 1e-6:
                flips += 1
            pair_rows.append(dict(block="pairs", pair=f"{m1} vs {m2}",
                                  true_gap=round(tg, 4), old_gap=round(og, 4)))
    lines.append(f"  mean absolute gap distortion {np.mean(gaps):.4f}, "
                 f"max {np.max(gaps):.4f}, sign flips {flips} of 36")

    near = [p for p in pair_rows if abs(p["true_gap"]) < 0.01]
    lines.append(f"  near tied pairs with true gap under 0.01: {len(near)}")
    cert_summary = []
    for p in near:
        m1, m2 = p["pair"].split(" vs ")
        tg = p["true_gap"]
        A1 = (np.array([it[m1] for it in items]) == score_maj).astype(float)
        A2 = (np.array([it[m2] for it in items]) == score_maj).astype(float)
        Yd = A1 - A2
        gd = ((np.array([it[m1] for it in items]) == old).astype(float)
              - (np.array([it[m2] for it in items]) == old).astype(float))
        fd = ((np.array([it[m1] for it in items]) == proxy).astype(float)
              - (np.array([it[m2] for it in items]) == proxy).astype(float))
        ad = (((anchor_maj == np.array([it[m1] for it in items]))).astype(float)
              - ((anchor_maj == np.array([it[m2] for it in items]))).astype(float))
        certs = {}
        for n_lab in [500, 2000]:
            for k in ["gold_only", "fg_full3"]:
                hit = 0
                n_run = 800
                hit_wrong = 0
                for _ in range(n_run):
                    il = rng.integers(0, U, n_lab)
                    iu = rng.integers(0, U, 2000)
                    ia = rng.integers(0, U, 80)
                    d = dict(f_u=fd[iu], f_l=fd[il], g_l=gd[il],
                             f_a=fd[ia], g_a=gd[ia], a_a=ad[ia])
                    th, se = ESTS[k](d)
                    hit += (abs(th) - Z * se) > 0
                    # a certification whose sign disagrees with the
                    # true gap counts as a wrong direction call
                    if th - Z * se > 0 and tg < 0:
                        hit_wrong += 1
                    if th + Z * se < 0 and tg > 0:
                        hit_wrong += 1
                certs[(k, n_lab)] = hit / n_run
                certs[(k, n_lab, "wrong")] = hit_wrong / n_run
        cert_summary.append((p["pair"], p["true_gap"], p["old_gap"], certs))
    lines.append("  false certification over near tied pairs, "
                 "n 500 then n 2000 (gold_only, fg_full3):")
    for pair, tg, og, c in cert_summary:
        lines.append(f"    {pair}: true {tg:+.4f} old {og:+.4f} "
                     f"gold {c[('gold_only', 500)]:.2f} {c[('gold_only', 2000)]:.2f} "
                     f"fg {c[('fg_full3', 500)]:.2f} {c[('fg_full3', 2000)]:.2f}")
        lines.append(f"      wrong direction share of those: "
                     f"gold {c[('gold_only', 500, 'wrong')]:.2f} "
                     f"{c[('gold_only', 2000, 'wrong')]:.2f} "
                     f"fg {c[('fg_full3', 500, 'wrong')]:.2f} "
                     f"{c[('fg_full3', 2000, 'wrong')]:.2f}")

    with open(OUT / "chaosnli.csv", "w", newline="") as fh:
        keys = sorted({k for r in rows + pair_rows for k in r})
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows + pair_rows:
            w.writerow({k: r.get(k, "") for k in keys})
    report = "\n".join(lines)
    open(OUT / "chaosnli_premise.txt", "w").write(report + "\n")
    print(report)
    print("\ncoverage table (prevalence, roberta-large proxy):")
    for r in rows:
        if r["block"] == "prevalence" and r["proxy"] == "roberta-large":
            print(f"  {r['estimator']:>12} bias {r['bias']:+.3f} "
                  f"hw {r['hw']:.4f} cover {r['coverage']:.3f}")


if __name__ == "__main__":
    main()
