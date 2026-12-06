"""Experiment 2. Two knob sweep that separates bias from correlation.

The single knob model in the other experiments moves the gold bias
and the error correlation together. The theory says only the bias
breaks coverage, while the correlation shrinks the interval width.
This sweep uses one knob for each quantity, so the two effects can
be seen apart. The claim to check: coverage of standard PPI depends
on the bias knob alone, and interval width depends mostly on the
correlation knob. For each cell the script also writes the closed
form coverage into a theory column, so the grid can
be checked against the formula.

Output goes to results/heatmap.csv.
Run from the fgppi folder: python3 exp2_heatmap.py
"""
import csv
from pathlib import Path

import numpy as np

from estimators import Z, draw_mean_2knob, est_ppi, est_fg_full3
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
SEED = 20260707
rng = np.random.default_rng(SEED)

N, n, m0, S = 5000, 500, 100, 800
DELTAS = np.linspace(0.0, 1.5, 7)
RHOS = np.linspace(0.0, 1.5, 7)


def main():
    rows = []
    for delta in DELTAS:
        for rho in RHOS:
            acc = {"ppi": np.zeros(3), "fg_full3": np.zeros(3)}
            for _ in range(S):
                f_u, _ = draw_mean_2knob(N, delta, rho, rng)
                f_l, g_l = draw_mean_2knob(n, delta, rho, rng)
                f_a, g_a, Y_a = draw_mean_2knob(m0, delta, rho, rng, truth=True)
                d = dict(f_u=f_u, f_l=f_l, g_l=g_l,
                         f_a=f_a, g_a=g_a, a_a=Y_a)
                for k, fn in [("ppi", est_ppi), ("fg_full3", est_fg_full3)]:
                    th, se = fn(d)
                    a = acc[k]
                    a[0] += abs(th) <= Z * se
                    a[1] += Z * se
                    a[2] += 1
            q, sg = 0.4, 1.0
            V = q * (1 + 1.5 * 1.5 * (1 - q))
            var_f = 1 + V
            var_eg = delta * delta * q * (1 - q) + rho * rho * q + sg * sg
            cov = rho * q
            var_rect = var_eg + V - 2 * cov
            sig = np.sqrt(var_f / N + var_rect / n)
            u = q * delta / sig
            th_cov = norm.cdf(1.96 - u) - norm.cdf(-1.96 - u)
            for k, a in acc.items():
                rows.append(dict(estimator=k, delta=round(delta, 3),
                                 rho=round(rho, 3),
                                 coverage=round(a[0] / a[2], 4),
                                 hw=round(a[1] / a[2], 4),
                                 theory=round(th_cov, 4) if k == "ppi" else ""))
            print(f"delta {delta:.2f} rho {rho:.2f} "
                  f"ppi cover {rows[-2]['coverage']:.3f} "
                  f"theory {rows[-2]['theory']} "
                  f"fg3 cover {rows[-1]['coverage']:.3f}")
    with open(OUT / "heatmap.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
