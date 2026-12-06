"""Experiment 18 (E8). The slope behind "when the gold labels help".

For each real data set this script computes, on the full item set that
the experiment resamples from, the slope from regressing a - f on g - f,

    beta = Cov(a - f, g - f) / Var(g - f),

and the threshold (1 + m0/n) / 2 of the main text. With the same N and
m0, untuned FG-PPI has a smaller variance than PPI on anchor exactly
when beta is above the threshold. These are descriptive statistics of
the data the experiments use. They are not a separate test.

The labels are built with the same functions the experiments use.
  ChaosNLI   f is the entailment indicator of the proxy (roberta-large
             as in exp11, the Haiku judge as in exp17), g that of the
             released label, a that of the anchor-half majority. The
             anchor changes with the split, so there is one row per
             split (100 splits).
  CIFAR-10N  as in exp16: f and g are two annotators, a is the official
             label, for the six role assignments and eleven codings.
  SummEval   as in exp13: f is the Haiku score >= 4, g the crowd mean
             >= 4, a the held-out expert >= 4, for the three rotations.

Moments are population moments over the item set (divide by the number
of items). Two checks are printed. First, beta is recomputed from three
variances, [Var(a-f) + Var(g-f) - Var(a-g)] / (2 Var(g-f)). Second, the
plug-in half-widths
    1.96 sqrt(Var(f)/N + Var(g-f)/n + Var(a-g)/m0)   (untuned FG-PPI)
    1.96 sqrt(Var(f)/N + Var(a-f)/m0)                 (PPI on anchor)
are put next to the half-widths in the experiment result files. If f, g
or a were built differently here, these would not match.

All labels here are 0/1, so the script also reports the share of
disagreement items on which the anchor sides with the gold label,
P(a = g | g != f). It equals beta only when E[g] = E[f]; in general
    beta = [share * P(g != f) - E(a - f) E(g - f)] / Var(g - f),
which is checked too.

On CIFAR-10N the six role assignments come in pairs that swap f and g.
For any a, Cov(a - f, g - f) + Cov(a - g, f - g) = Var(g - f), so the
two slopes of a pair add to one and the median over the six is 0.5 by
construction. Report the range over the six, not the median.

Outputs: results/e8_slope.csv and results/e8_slope_header.txt.
Run from this folder after download_data.sh:
    python3 exp18_e8_slope.py [--chaosnli-dir DIR] [--cifar-file FILE]
"""
import argparse
import csv
import hashlib
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

import exp3_chaosnli
import exp8_llm_proxy
import exp11_e2_strict as e2
import exp13_e4_summeval as e4
import exp16_e7_cifar as e7
import exp17_e6_llmproxy as e6

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
HAIKU = "claude-haiku-4-5-20251001"
Z = 1.96

FIELDS = ["dataset", "proxy", "coding", "unit", "items", "N", "n", "m0",
          "threshold", "var_f", "var_gf", "var_ag", "var_af", "slope",
          "slope_from_variances", "share_anchor_with_gold", "p_disagree",
          "mean_g_minus_f", "hw_fg_plugin", "hw_ppi_anchor_plugin"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def one_row(f, g, a, N, n, m0):
    """Population moments of one (f, g, a) triple and the derived numbers."""
    d_gf, d_af, d_ag = g - f, a - f, a - g
    var_gf, var_af, var_ag = d_gf.var(), d_af.var(), d_ag.var()
    cov = np.mean((d_af - d_af.mean()) * (d_gf - d_gf.mean()))
    slope = cov / var_gf
    slope2 = (var_af + var_gf - var_ag) / (2 * var_gf)
    dis = g != f
    share = float(np.mean(a[dis] == g[dis]))
    # exact link between the share and the slope for 0/1 labels
    slope3 = (share * dis.mean() - d_af.mean() * d_gf.mean()) / var_gf
    assert abs(slope - slope2) < 1e-9 and abs(slope - slope3) < 1e-9
    return dict(items=f.size, N=N, n=n, m0=m0, threshold=(1 + m0 / n) / 2,
                var_f=f.var(), var_gf=var_gf, var_ag=var_ag, var_af=var_af,
                slope=slope, slope_from_variances=slope2,
                share_anchor_with_gold=share, p_disagree=dis.mean(),
                mean_g_minus_f=d_gf.mean(),
                hw_fg_plugin=Z * np.sqrt(f.var() / N + var_gf / n + var_ag / m0),
                hw_ppi_anchor_plugin=Z * np.sqrt(f.var() / N + var_af / m0))


def chaosnli_rows():
    rows = []
    e2._load_universe()
    votes, gb = e2._G["votes"], e2._G["gb"]
    fb = e2._G["fbs"]["roberta-large"]
    for i in range(100):
        a_int = e2.make_split(e2.MASTER_SEED + i, votes)[2]
        ab = (a_int == 0).astype(float)
        r = one_row(fb, gb, ab, e2.N_POOL, e2.N_LAB, e2.M0)
        rows.append(dict(r, dataset="chaosnli", proxy="roberta-large",
                         coding="entailment", unit=f"split {i}"))
    # the Haiku judge, on the items with a Haiku response (exp17)
    e6._load_universe()
    keep = e6._G["rows_v"][HAIKU]
    fh = e6._G["fb"][HAIKU]
    for i in range(100):
        a_int = e6.make_split(e6.MASTER_SEED + i, e6._G["votes"])[2]
        ab = (a_int == 0).astype(float)
        r = one_row(fh[keep], e6._G["gb"][keep], ab[keep],
                    e6.N_POOL, e6.N_LAB, e6.M0)
        rows.append(dict(r, dataset="chaosnli", proxy=HAIKU,
                         coding="entailment", unit=f"split {i}"))
    return rows


def load_cifar(path):
    """Same reader as exp4_cifar10n.load_labels, with the path given."""
    z = zipfile.ZipFile(path)
    name = [x for x in z.namelist() if x.endswith("data.pkl")][0]
    return pickle.load(io.BytesIO(z.read(name)))


def cifar_rows(path):
    lab = load_cifar(path)
    clean = np.asarray(lab["clean_label"])
    rows = []
    for f_ann, g_ann in e7.PAIRS:
        rf = np.asarray(lab["random_label%d" % f_ann])
        rg = np.asarray(lab["random_label%d" % g_ann])
        for cid in list(range(10)) + [e7.ANIMAL_ID]:
            coding, yc, gc, fc = e7.coding_arrays(clean, rf, rg, cid)
            r = one_row(fc, gc, yc, e7.N, e7.n, e7.m0)
            rows.append(dict(r, dataset="cifar10n", proxy=f"annotator {f_ann}",
                             coding=coding, unit=f"f{f_ann} g{g_ann}"))
    return rows


def summeval_rows():
    e4._load_universe()
    keep = e4._G["rows_v"][HAIKU]
    f = e4._G["fb"][HAIKU][keep]
    g = e4._G["gb"][keep]
    rows = []
    for r_id in e4.ROTS:
        a = e4._G["ab"][r_id][keep]
        r = one_row(f, g, a, e4.N_POOL, e4.N_LAB, e4.M0)
        rows.append(dict(r, dataset="summeval", proxy=HAIKU,
                         coding="consistency >= 4", unit=f"expert {r_id} held out"))
    return rows


def read_csv(name):
    with open(OUT / name) as fh:
        return list(csv.DictReader(fh))


def reported_widths():
    """Median half-widths from the experiment result files, for the check."""
    out = {}
    for r in read_csv("e2_strict_summary.csv"):
        if r["proxy"] == "roberta-large" and r["variant"] == "z":
            out[("chaosnli", "roberta-large", "entailment", r["arm"])] = float(r["hw_med_median"])
    for r in read_csv("e6_llmproxy_summary.csv"):
        if r["universe"] == "per_model" and r["model"] == HAIKU and r["variant"] == "z":
            out[("chaosnli", HAIKU, "entailment", r["arm"])] = float(r["hw_med_median"])
    for r in read_csv("e7_cifar_summary.csv"):
        if r["arm"] == "fg" and r["interval_variant"] == "z":
            out[("cifar10n", "all", r["coding"], "fg")] = float(r["hw_med"])
    for r in read_csv("e4_summeval_summary.csv"):
        if r["estimand"] == "i_fixed_1600" and r["model"] == HAIKU:
            out[("summeval", HAIKU, "consistency >= 4", r["arm"])] = float(r["hw_median"])
    return out


def summary_lines(rows):
    widths = reported_widths()
    lines = []
    groups = {}
    for r in rows:
        proxy = "all" if r["dataset"] == "cifar10n" else r["proxy"]
        groups.setdefault((r["dataset"], proxy, r["coding"]), []).append(r)
    for (ds, proxy, coding), rs in groups.items():
        s = np.array([r["slope"] for r in rs])
        sh = np.array([r["share_anchor_with_gold"] for r in rs])
        hw_fg = np.median([r["hw_fg_plugin"] for r in rs])
        hw_pa = np.median([r["hw_ppi_anchor_plugin"] for r in rs])
        rep_fg = widths.get((ds, proxy, coding, "fg"))
        rep_pa = widths.get((ds, proxy, coding, "ppi_anchor"))
        lines.append(
            f"{ds} | {proxy} | {coding} | units {len(rs)} | N n m0 "
            f"{rs[0]['N']} {rs[0]['n']} {rs[0]['m0']} | threshold {rs[0]['threshold']:.4f} | "
            f"slope median {np.median(s):.4f} p05 {np.quantile(s, 0.05):.4f} "
            f"p95 {np.quantile(s, 0.95):.4f} min {s.min():.4f} max {s.max():.4f} | "
            f"units above threshold {int((s > rs[0]['threshold']).sum())} | "
            f"share median {np.median(sh):.4f} min {sh.min():.4f} max {sh.max():.4f} | "
            f"E[g]-E[f] median {np.median([r['mean_g_minus_f'] for r in rs]):+.4f} | "
            f"plug-in half-width fg {hw_fg:.4f} (result file {rep_fg if rep_fg is not None else 'not run'}), "
            f"ppi_anchor {hw_pa:.4f} (result file {rep_pa if rep_pa is not None else 'not run'})")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chaosnli-dir", default=str(exp3_chaosnli.DATA),
                    help="folder with chaosNLI_v1.0 and model_predictions")
    ap.add_argument("--cifar-file", default=str(HERE / "data" / "CIFAR-10_human.pt"))
    args = ap.parse_args()
    # the ChaosNLI loaders read the folder from a module constant
    exp3_chaosnli.DATA = exp8_llm_proxy.DATA = Path(args.chaosnli_dir)

    rows = chaosnli_rows() + cifar_rows(args.cifar_file) + summeval_rows()
    with open(OUT / "e8_slope.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(float(r[k]), 6) if isinstance(r[k], (float, np.floating)) else r[k])
                        for k in FIELDS})

    cdir = Path(args.chaosnli_dir)
    head = [
        "E8 slope behind 'when the gold labels help', exp18_e8_slope.py",
        f"script sha256 {sha(__file__)}",
        f"data chaosNLI_snli.jsonl sha256 {sha(cdir / 'chaosNLI_v1.0' / 'chaosNLI_snli.jsonl')}",
        f"data chaosNLI_mnli_m.jsonl sha256 {sha(cdir / 'chaosNLI_v1.0' / 'chaosNLI_mnli_m.jsonl')}",
        f"data model_predictions_for_snli_mnli.json sha256 "
        f"{sha(cdir / 'model_predictions' / 'model_predictions_for_snli_mnli.json')}",
        f"data CIFAR-10_human.pt sha256 {sha(args.cifar_file)}",
        f"data summeval_fields.jsonl sha256 {sha(HERE / 'data' / 'summeval' / 'summeval_fields.jsonl')}",
        f"data summeval judge_cache.jsonl sha256 {sha(HERE / 'data' / 'summeval' / 'judge_cache.jsonl')}",
        f"data chaosnli_judge_cache.jsonl sha256 {sha(HERE / 'data' / 'chaosnli_judge_cache.jsonl')}",
        "no resampling: moments are taken over the full item set (divide by the item count)",
        "slope = Cov(a-f, g-f) / Var(g-f); threshold = (1 + m0/n) / 2",
        "checks: slope from three variances and the exact 0/1 link to the share agree to 1e-9 in every row",
        "plug-in half-widths use z = 1.96; result-file half-widths are medians over replications "
        "(and over splits for ChaosNLI, over rotations for CIFAR-10N and SummEval)",
        "CIFAR-10N: swapped role pairs have slopes that add to one, so the median over the six "
        "assignments is 0.5 by construction; read the range",
        "CIFAR-10N ran no PPI on anchor, so its result-file column for that method says 'not run'",
        "",
        "summary (dataset | proxy | coding | ...):",
    ] + summary_lines(rows)
    (OUT / "e8_slope_header.txt").write_text("\n".join(head) + "\n")
    print("\n".join(head))


if __name__ == "__main__":
    main()
