# Fallible Gold PPI: reproduction package

Code and minimal data to reproduce the results in the paper "Fallible
Gold: Prediction-Powered Inference When the Reference Labels Are Wrong"
by Tao Wang (AAAI-27).

- Paper: to appear in the AAAI-27 proceedings.

The code and documentation are released under the MIT License; see
LICENSE. The third-party datasets and the derived data products remain
under their own terms; see THIRD_PARTY_NOTICES.md.

## Layout

| File | Purpose |
|---|---|
| estimators.py | The shared estimators and the simulation data generators (exp10 and exp16 define a few extra arms locally: fg_split, fg_oracle, and the stratified anchor estimator) |
| exp1_simulations.py | Working-DGP simulation for the line figures |
| exp2_heatmap.py | Grid of gold bias by error covariance (two parameters) for the heatmap figures |
| exp3_chaosnli.py | ChaosNLI loader and split-vote helpers (used by E2, E5, E6, E8) |
| exp4_cifar10n.py | CIFAR-10N label loader and class groups (used by E3, E7) |
| exp8_llm_proxy.py | ChaosNLI judge prompt and text loader (used by E6 and E8). The file also contains the pilot, judge, and estimate stages of an earlier single-split version of the E6 study; reproduce.sh does not run them |
| exp9_summeval.py | SummEval loader, prompt, and threshold (used by E3, E4) |
| exp10_e1_matrix.py | E1 estimator coverage and width matrix |
| exp11_e2_strict.py | E2 ChaosNLI strict split-vote protocol and the vote budget tables (Tables 3 and 4 of the supplement; its files are named e2_table1) |
| exp12_e3_a3.py | E3 stress test: injection, negative controls, bias-aware bands |
| exp13_e4_summeval.py | E4 SummEval three estimands |
| exp14_e5_table2.py | E5 pairwise sign certification with Westfall-Young control |
| exp16_e7_cifar.py | E7 CIFAR-10N per-class shares with annotator rotations |
| exp17_e6_llmproxy.py | E6 LLM judge as proxy on ChaosNLI |
| exp18_e8_slope.py | E8 slope and threshold behind the rule for when the gold labels help, for each real data set (descriptive, no resampling) |
| judge_cache.py | Disk-cached LLM judge client (the analysis reads the shipped cache) |
| summeval_build.py | Builds the field-only summeval_fields.jsonl from the paired source |
| results/make_b2b6_summary.py | Regenerates the B2/B6 bias-aware summary from the E1 matrix |
| make_figures.py | Builds the six paper figures (two in the main text, four in the supplement) from the result files |
| reproduce.sh | Runs the premise stages, E1 to E8, and the figures in order |
| download_data.sh | Fetches the two public source datasets |
| requirements.txt | Pinned numpy, scipy, matplotlib |
| REPRODUCIBILITY.md | Exact per-experiment protocol and constants |
| THIRD_PARTY_NOTICES.md | Data sources, licenses, and what is not redistributed |
| LICENSE | MIT License for the code and documentation |
| MANIFEST.sha256 | SHA-256 of every other file in the package; check with `shasum -a 256 -c MANIFEST.sha256` (or `sha256sum -c MANIFEST.sha256`) |

Results are written to `results/` as CSV and plain-text header files.
Figures are written to `figures/` as PDF.

## Reproduce

Requirements: Python 3.12 with the versions pinned in requirements.txt
(`pip install -r requirements.txt`). No GPU and no model training are
needed. The scripts are run with `python3`, so `python3` must be the
interpreter with these pinned versions.

```
bash download_data.sh
bash reproduce.sh
```

`download_data.sh` fetches ChaosNLI to `../data/chaosnli` (one level above
this folder) and the CIFAR-10N label file to `data/` inside this folder,
each checked against a pinned SHA-256. `reproduce.sh` then writes the
dataset motivation (premise) statistics, runs experiments E1 to E7 and
the E8 summary, and rebuilds the six figures. The random streams of
every experiment derive from the master seed 20260707; see
REPRODUCIBILITY.md for the exact per-experiment key construction and
all constants. E8 draws no new samples: its ChaosNLI units are the 100
splits of E2 and E6. The self-checks in exp10, exp11, exp13, exp14, and
exp17 use fixed local seeds (12345 or 0) that enter no result. A full
run also writes eight files that are not shipped; REPRODUCIBILITY.md
lists them.

Verified environment: Python 3.12.13, numpy 2.4.4, scipy 1.17.1,
matplotlib 3.10.9.

## Computational Environment

The local computational experiments were conducted on a MacBook Pro with the following hardware and software configuration:

| Component | Specification |
|---|---|
| Hardware | Apple MacBook Pro (Mac17,8) |
| Processor | Apple M5 Pro, 18-core CPU |
| Memory | 64 GB unified memory |
| Operating system | macOS 26.5.2 (Build 25F84) |
| Python | 3.12.13 |
| NumPy | 2.4.4 |
| SciPy | 1.17.1 |
| Matplotlib | 3.10.9 |
| Ghostscript | 10.07.1 |

All local statistical simulations, estimation procedures, and result analyses were performed on the CPU. No GPU acceleration or model training was required.

LLM judge inference was performed through the Anthropic API (Claude Haiku 4.5, Claude Sonnet 5, Claude Opus 4.8). The supplied judge caches allow the statistical analyses to be reproduced without additional API calls or GPU resources.

## Offline analysis and the judge caches

The two LLM-judge experiments (E4 SummEval, E6 ChaosNLI) read cached judge
outputs from `data/summeval/judge_cache.jsonl` and
`data/chaosnli_judge_cache.jsonl`. These caches are outputs the author
obtained by running the judge once; each entry stores an item id, the
model name, a prompt hash, an answer minimized to its first
whitespace-delimited token (the token the parsers consume), and the
input and output token counts of the call. The entries of two of the
three models also store the resolved model identifier. They let the
analysis run with no API key and no network. They are derived model
outputs, not a dataset introduced by this paper; see
THIRD_PARTY_NOTICES.md. Rebuilding a cache from scratch is optional. The
`judge` stages in `exp8_llm_proxy.py` (ChaosNLI) and `exp9_summeval.py`
(SummEval) can rebuild only the Haiku entries. Rebuilding requires
`ANTHROPIC_API_KEY` and the `anthropic` Python package, which is absent
from `requirements.txt`. The SummEval stage also needs the original
articles and summaries, which are absent from the shipped
`summeval_fields.jsonl`. When a reply contains a text block, the client
stores the stripped text of the first block as the answer. In the
`judge_cache.py` docstring, "the dataset" means the cache file that
reruns read. The shipped caches keep only the first token of that text.

## Data

ChaosNLI (Nie, Zhou, and Bansal 2020) and CIFAR-10N (Wei et al. 2022) are
public and fetched by `download_data.sh` from their official sources; they
are not redistributed in this package. SummEval (Fabbri et al. 2021) is
used only through the field-only derivative
`data/summeval/summeval_fields.jsonl` (identifiers, expert and crowd
consistency scores, and a prompt hash; no article or summary text), built
by `summeval_build.py`; the 25 MB paired source-text file is not included.
See THIRD_PARTY_NOTICES.md for details.

The CIFAR-10N label file is a torch archive that stores only numpy arrays,
so the loader reads it with the standard pickle module; torch is not
required.

## Figures

`make_figures.py` builds six figures from `results/simulations.csv` and
`results/heatmap.csv` (the schematic uses no data):

| File | Place in the paper |
|---|---|
| figures/fig_schematic.pdf | main text, Figure 1 |
| figures/fig_mechanism.pdf | main text, Figure 2 |
| figures/fig_hook.pdf | supplement, Figure 1 |
| figures/fig_m0_frontier.pdf | supplement, Figure 2 |
| figures/fig_heatmap.pdf | supplement, Figure 3 |
| figures/fig_profiles.pdf | supplement, Figure 4 |

The message that `make_figures.py` prints when it finishes counts the
hook figure as a main-text figure. The table above gives the placement
in the paper.

The six figure PDFs in `figures/` have their text converted to outlines,
so they carry no embedded fonts. `make_figures.py` writes standard
matplotlib PDFs; the shipped files were then converted with Ghostscript
10.07.1:

```
gs -dNoOutputFonts -sDEVICE=pdfwrite -o figure_outlined.pdf figure.pdf
```

After this conversion, the regenerated figures match the shipped ones
pixel for pixel when rendered at 300 dpi in the verified environment. The
figures use the system font Times New Roman and fall back to STIXGeneral
or DejaVu Serif when it is not installed. With another font the text in
the figures looks slightly different; the plotted numbers do not change.

## Script numbers and experiment numbers

| Experiment | Script |
|---|---|
| Simulation designs behind the figures | exp1_simulations.py, exp2_heatmap.py |
| E1 | exp10_e1_matrix.py |
| E2 | exp11_e2_strict.py |
| E3 | exp12_e3_a3.py |
| E4 | exp13_e4_summeval.py |
| E5 | exp14_e5_table2.py |
| E6 | exp17_e6_llmproxy.py |
| E7 | exp16_e7_cifar.py |
| E8 | exp18_e8_slope.py |

E1 to E8 are labels used in this package; the paper does not use them.
The script numbers have gaps (there is no exp5, exp6, exp7, or exp15)
and do not follow the experiment numbers. exp3, exp4, and exp9 are
loaders that also write the premise statistics. exp8 holds the ChaosNLI
judge prompt and text loader.

## Names used in the code and the result files

Some names in the code and in the result files differ from the names in
the paper, or differ between files.

- `fg_full3`, `post_selection_guard`, and `fg_guard` are one estimator
  (`est_fg_full3` in `estimators.py`), the min-of-candidates guard. It
  is reported for comparison only.
- `t_primary`, `tprim`, and `t_primary_exploratory` are one interval,
  the t interval with `m0/2 - 1` degrees of freedom. It is the primary
  interval only for fg, fg_ridge, and fg_composite in the E1 mean and
  binary cells with `m0` 25 or 50. In E2 and E7 it is an exploratory
  sensitivity. In E1, `tws` and `tm1` are the Welch-Satterthwaite and
  the `m0 - 1` variants.
- `legacy` in the CSV columns `legacy_votes_L` and `legacy_votes_A`
  means the same as "old label" in the documentation: the votes behind
  the released dataset labels.
- The `slice` column of `e1_matrix.csv` names the blocks of E1: core
  (24 cells), B1 exact enumeration (5), B2 local gold bias (3), B3
  singular or nearly singular tuning system (4), B4 zero variance
  component (4), B5 heavy-tailed or skewed outcomes (12), B6 biased
  anchor with bias-aware intervals (6), B7 nested samples (4), B8 `N`
  much smaller than `n` (2), B9 win rate and regression (8), B11
  unbiased noisy anchor (8), and B12 skewed gold error (2). There is no
  B10. `e1_b2b6_summary.txt` summarizes blocks B2 and B6.
- The file names `e2_table1` and `e5_table2` do not follow the table
  numbers of the paper. `e2_table1` holds the vote budget experiment
  (Tables 3 and 4 of the supplement); `e5_table2` holds the model-pair
  experiment E5 (Table 5 of the supplement).
- "Parser v2" is the leading-token rule used for the judge analyses of
  E4, E6, and E8. The SummEval part of E3 and the SummEval judge premise
  (`summeval_premise.txt`) use the v1 digit rule, which reads the first
  digit of the answer (`judge_scores` in `exp9_summeval.py`). Both use
  only the Haiku judge, and each of its 1,600 shipped answers is a
  single digit, so the two rules give the same labels there. E4 and E6
  use v1 only for the reported diagnostics. The E6 version reads the
  first `e`, `n`, or `c` anywhere in the answer.
- `--table1-tiekey implemented` (the default) and `registered` are the
  two tie-coin keys of the vote budget experiment. `implemented` is the
  key of four fields that includes the draw index. `registered` is the
  prespecified key of three fields; the paper reports the rerun with it
  as a sensitivity check.
- "Premise" means the dataset motivation statistics in
  `results/*_premise.txt`. "Working DGP" means the simulation models of
  exp1 and exp2. `a3` in the file names `e3_a3` refers to condition (A3)
  of the paper, the unbiased anchor.
