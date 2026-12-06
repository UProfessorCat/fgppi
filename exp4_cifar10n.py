"""Experiment 4. CIFAR-10N study with an outside ground truth.

CIFAR-10N gives three independent human labels for every CIFAR-10
training image, plus the official CIFAR-10 label. The official label
was made by the dataset authors and does not come from these three
annotators. So the scored truth here is outside the crowd votes that
form the fallible gold and the proxy.

Casting: the proxy f is annotator two, the fallible gold g is
annotator one, the anchor a is the official label. The estimand is
the share of animal images, defined by that same official label, so
here the anchor equals the estimand truth exactly. This experiment
therefore checks that coverage stays nominal under an exact anchor. The imperfect
anchor case is carried by the ChaosNLI and SummEval studies, where
the anchor and the scored truth come from separate mechanisms.
Animals are the six classes bird, cat, deer, dog, frog, horse, so
the true share is 0.6 by construction.

Outputs go to results/cifar10n_premise.txt and results/cifar10n.csv.
Run from the fgppi folder: python3 exp4_cifar10n.py
"""
import csv
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

from estimators import (
    Z, est_gold_only, est_anchor_only, est_ppi, est_ppi_anchor, est_ppi_pp,
    est_calib, est_rg, est_rg_anchor, est_fg, est_fg_l21, est_fg_full, est_fg_full3,
    est_ppi_anchor_tuned,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20260707
rng = np.random.default_rng(SEED)

ANIMALS = {2, 3, 4, 5, 6, 7}

ESTS = {
    "gold_only": est_gold_only, "anchor_only": est_anchor_only,
    "ppi": est_ppi, "ppi_anchor": est_ppi_anchor, "ppi_pp": est_ppi_pp,
    "calib": est_calib, "rg": est_rg, "rg_anchor": est_rg_anchor,
    "fg": est_fg, "fg_l21": est_fg_l21, "fg_full": est_fg_full,
    "fg_full3": est_fg_full3,
    "ppi_anchor_tuned": est_ppi_anchor_tuned,
}


def load_labels():
    """Read the CIFAR-10N label file without needing torch.

    The file is a zip archive that contains one pickle. The pickle
    holds a dict of plain numpy arrays, so the standard pickle module
    can read it.
    """
    z = zipfile.ZipFile(HERE / "data" / "CIFAR-10_human.pt")
    name = [n for n in z.namelist() if n.endswith("data.pkl")][0]
    return pickle.load(io.BytesIO(z.read(name)))


def main():
    lab = load_labels()
    clean = lab["clean_label"]
    r1, r2, r3 = lab["random_label1"], lab["random_label2"], lab["random_label3"]
    U = clean.size
    lines = [f"universe {U} images, seed {SEED}"]

    lines.append(f"P(annotator one differs from official label) "
                 f"{(r1 != clean).mean():.3f}")
    lines.append(f"P(annotator two differs from official label) "
                 f"{(r2 != clean).mean():.3f}")

    disagree = ((r1 != r2).astype(int) + (r1 != r3).astype(int)
                + (r2 != r3).astype(int))
    for lvl, tag in [(0, "all three agree"), (1, "one split"),
                     (2, "two splits"), (3, "all differ")]:
        msk = disagree == lvl
        if msk.sum() == 0:
            continue
        e1 = (r1[msk] != clean[msk]).mean()
        lines.append(f"  {tag}: share {msk.mean():.3f}, "
                     f"annotator one error {e1:.3f}")

    Yb = np.isin(clean, list(ANIMALS)).astype(float)
    gb = np.isin(r1, list(ANIMALS)).astype(float)
    fb = np.isin(r2, list(ANIMALS)).astype(float)
    theta = Yb.mean()
    eg, ef = gb - Yb, fb - Yb
    lines.append(f"animal share estimand, theta {theta:.4f}")
    lines.append(f"gold bias {eg.mean():+.4f}, proxy bias {ef.mean():+.4f}")
    lines.append(f"signed error correlation {np.corrcoef(eg, ef)[0, 1]:.3f}")

    names = ["plane", "auto", "bird", "cat", "deer", "dog", "frog", "horse",
             "ship", "truck"]
    lines.append("per class share coding, gold bias and error correlation:")
    for c in range(10):
        Yc = (clean == c).astype(float)
        gc = (r1 == c).astype(float)
        fc = (r2 == c).astype(float)
        lines.append(f"  {names[c]}: bias {(gc - Yc).mean():+.4f} "
                     f"corr {np.corrcoef(gc - Yc, fc - Yc)[0, 1]:.3f}")

    rows = []
    N, n, m0, S = 2000, 300, 80, 2000
    codings = [("animal", Yb, gb, fb, theta)]
    Yd = (clean == 4).astype(float)
    gd = (r1 == 4).astype(float)
    fd = (r2 == 4).astype(float)
    codings.append(("deer", Yd, gd, fd, Yd.mean()))
    lines.append(f"deer share estimand, theta {Yd.mean():.4f}, "
                 f"gold bias {(gd - Yd).mean():+.4f}")
    for coding, Yc, gc, fc, th_c in codings:
        acc = {k: np.zeros(5) for k in ESTS}
        for _ in range(S):
            iu = rng.integers(0, U, N)
            il = rng.integers(0, U, n)
            ia = rng.integers(0, U, m0)
            d = dict(f_u=fc[iu], f_l=fc[il], g_l=gc[il],
                     f_a=fc[ia], g_a=gc[ia], a_a=Yc[ia])
            for k, fn in ESTS.items():
                th, se = fn(d)
                if not (np.isfinite(th) and np.isfinite(se)):
                    continue
                a = acc[k]
                a[0] += th
                a[1] += th * th
                a[2] += Z * se
                a[3] += abs(th - th_c) <= Z * se
                a[4] += 1
        for k, a in acc.items():
            n_ok = max(a[4], 1)
            cover = a[3] / n_ok
            rows.append(dict(coding=coding, estimator=k,
                             bias=round(a[0] / n_ok - th_c, 4),
                             hw=round(a[2] / n_ok, 4),
                             coverage=round(cover, 4),
                             mc_se=round(np.sqrt(cover * (1 - cover) / n_ok), 4),
                             n_ok=int(a[4])))

    with open(OUT / "cifar10n.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    report = "\n".join(lines)
    open(OUT / "cifar10n_premise.txt", "w").write(report + "\n")
    print(report)
    print("\ncoverage table (animal share):")
    for r in rows:
        print(f"  {r['estimator']:>12} bias {r['bias']:+.4f} "
              f"hw {r['hw']:.4f} cover {r['coverage']:.3f}")


if __name__ == "__main__":
    main()
