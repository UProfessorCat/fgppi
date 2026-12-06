# Reproducibility protocol

This file records the exact protocol for experiments E1 to E7, the E8
summary, and the six figures (two in the main text, four in the
supplement). Every constant below is taken from the experiment scripts
and the header files they write (`results/*_header.txt`). Running
`bash reproduce.sh` regenerates every result file, every header, and
every figure. Each header records the SHA-256 of the script that wrote
it, so the pairing of code and results can be checked. All headers
except `e8_slope_header.txt` also record the SHA-256 of `estimators.py`,
the numpy and Python versions, and a timestamp.

A full run also writes eight files that the package does not ship: the
detail files `e2_strict.csv`, `e2_kvote.csv`, `e2_table1.csv`,
`e4_summeval.csv`, `e6_llmproxy.csv`, and `e7_cifar.csv`, and, from the
tie-key sensitivity run, `e2_table1_tiekey_sensitivity.csv` and
`e2_table1_tiekey_sensitivity_header.txt`.

## Randomness

All random streams of the experiments derive from the single master
seed `20260707`. Each experiment builds its own keyed stream, listed per
experiment below. Every stream is keyed by its cell, split, or replicate
index and never by the worker process, so running serially or with
`--procs` does not change any drawn number. In E4 the three rotations
share one drawn sample by design. The self-checks in exp10, exp11,
exp13, exp14, and exp17 use fixed local seeds (12345 or 0) that enter
no result.

`Z = 1.959963984540054` is the 0.975 normal quantile used for the
normal intervals. The plug-in half-widths of E8 and the exact B1 cells
of E1 use 1.96.
The t quantiles are computed with a two-term Cornish-Fisher expansion
(`t_quantile` in `estimators.py`), not with an exact inverse. At 11.5
degrees of freedom it gives 2.1876 (exact 2.1894); at 24 it gives
2.0637 (exact 2.0639); at 39 it gives 2.0226 (exact 2.0227).

## Tuning constants (estimators.py)

- Fixed ridge floor `RIDGE_C = 0.05` (Tikhonov floor `c * trace(A)/3`).
- Weight box `BOX_L = 2.0`, weights clipped to `[-2, 2]^3`.
- Selection-safe composite margin `rho = n^(-1/4)` on the full labeled
  sample: PASS (same-data boxed ridge) iff every unclipped ridge weight
  has `abs(weight) + n^(-1/4) < BOX_L`, otherwise FAIL to the fold-local
  boxed cross-fit with the sharp variance.
- `post_selection_guard` (`est_fg_full3`) is the min-of-candidates guard,
  reported for comparison only; it is not a recommended method.

## LLM judge (judge_cache.py, exp9 prompt, exp13/exp17 parsers)

- Models: `claude-haiku-4-5-20251001` is the primary judge. It was fixed
  in advance by cost and was not chosen from the results.
  `claude-sonnet-5` and `claude-opus-4-8` are robustness arms. All three
  are read from the same cache and all three are reported.
- Request: `max_tokens = 8`; `temperature = 0` and `thinking = disabled`
  are requested only when the model and API accept them. The client
  learns each capability once per model and, if a parameter is rejected,
  drops it and retries, so an environment that does not support these
  flags still runs and the fallback is per model.
- Cache: each answer is keyed by `(item id, model, prompt_hash)` with
  `prompt_hash = sha256(prompt)[:16]`. A cache hit makes no API call, so
  the analysis runs fully offline from the shipped caches; only rebuilding
  a cache from scratch needs a key. Each shipped cached answer stores only its
  first whitespace-delimited token, the token the parsers consume; see
  THIRD_PARTY_NOTICES.md.
- Parser v2 (the analysis rule), digit form (E4) and letter form (E6):
  the leading-token rule reads the first whitespace-delimited token; for
  E4 it must be exactly one digit 1 to 5, for E6 exactly one of `e`, `n`,
  `c` (lowercased, trailing punctuation on that token stripped). Text
  before the first token makes the row MISSING; explanation after a valid
  leading token does not.
- Missingness policy: rows with a missing judge label are dropped
  symmetrically across all arms (one shared data dict per replicate), so
  the drop count is identical across arms by construction and each model's
  post-drop universe is its analysis universe.

## Motivation statistics (premise files)

`reproduce.sh` first runs the ChaosNLI, CIFAR-10N, and SummEval loaders
(exp3, exp4, exp9) to write `results/*_premise.txt`: ChaosNLI annotator
disagreement and the roberta-large proxy error (chaosnli_premise.txt),
CIFAR-10N annotator error (cifar10n_premise.txt), and SummEval
crowd-versus-expert bias plus the judge premise (summeval_premise.txt).
The judge-based premise reads the shipped cache, so it needs no API key.
The LLM-judge proxy-error correlation on ChaosNLI is reported by E6, not
as a separate premise file. `results/e2_premise.txt` is written later
by E2 (exp11). These stages also write a few small CSVs that no other
script reads; `reproduce.sh` deletes them.

## Per-experiment protocol

### E1 -- estimator coverage and width matrix (exp10_e1_matrix.py)
- Output: `results/e1_matrix.csv` (+ header); derived
  `results/e1_b2b6_summary.txt` via `results/make_b2b6_summary.py`.
- Input: none; pure simulation from the generators in `estimators.py`.
- 82 cells (77 Monte Carlo cells and the 5 exact-enumeration cells of
  block B1; README.md lists the blocks). `S = 10000` per Monte Carlo
  cell. `sigma_ref_B2 = 0.1405987198` (reference value 0.14060).
- Seed: `numpy SeedSequence(20260707).spawn(82)`, one child per cell in
  the fixed cell-listing order.
- Interval variants: `z` for every arm in the Monte Carlo cells; the
  exact B1 cells report `exact` and `mc_check` instead. In the mean and
  binary cells with `m0` 25 or 50, fg, fg_ridge, fg_crossfit, and
  fg_composite also report `tprim` (t quantile with `m0/2 - 1` degrees
  of freedom), `tws` (Welch-Satterthwaite degrees of freedom), and `tm1`
  (`m0 - 1` degrees of freedom). In these cells the paper takes `tprim`
  as the primary interval of fg, fg_ridge, and fg_composite, and `tws`
  and `tm1` as sensitivity variants; in all other Monte Carlo cells `z`
  is primary. The bias-aware B6 cells add `bias_aware`
  (`theta_hat +/- (z se + B)`) and `bias_aware_sharp`
  (`theta_hat +/- se cv_alpha(B/se)`).
- B2 local-bias cells: `kappa in {0, 1, 2}`, arms gold_only, ppi, ppi_pp.
- B6 band cells: `delta_a in {0.01, 0.05}`, `B in {0.01, 0.02, 0.05}`,
  arms fg, fg_ridge; in-band iff `delta_a <= B`.

### E2 -- ChaosNLI strict split-vote protocol (exp11_e2_strict.py)
- Output: `results/e2_strict{,_summary}.csv`, `results/e2_table1{,_summary}.csv`,
  `results/e2_kvote{,_summary}.csv` (+ headers). The three files without
  `_summary` are written by a full run and are not shipped.
- Prevalence block (e2_strict): 100 splits (0..99), `S = 2000`; design
  `N 2000, n 300, m0 80`, with replacement from the 3113-item universe;
  proxies roberta-large and bert-base; estimand `theta_s` = entailment
  share of the scoring-half 50-vote majority. Split `i` uses
  `default_rng(20260707 + i)`; ties broken by a fair coin
  `default_rng([split_seed, item_index, half])` (half 0 anchor, 1
  scoring).
- Budget accounting: every arm carries the same common supplied-and-billed
  budget of 5900 votes, asserted equal across all 16 arms per replication.
  The comparison fixes the supplied budget, not the cost actually
  used: the number of votes an arm reads depends on the arm. Gold-only
  reads 1500, the anchor-only and anchor-family arms read 4000, and the
  fallible-gold arms that use both the labeled and anchor votes read the
  full 5900.
- Vote budget block (e2_table1; Tables 3 and 4 of the supplement): 100 splits, `S = 1000` per split per family
  per k; ANCHOR family `k in {5, 10, 25, 50}`, `m0 = 4000/k`; anchor label
  is the majority of k votes drawn without replacement from the item's
  50-vote anchor half; stream `default_rng([20260707, split_index, 41, k])`;
  anchor-label tie coin `default_rng([split_seed, item_index, k, draw_index])`.
  An alternate tie key runs under `python3 exp11_e2_strict.py --modules
  table1 --table1-tiekey registered` (sensitivity); that run writes
  `e2_table1_tiekey_sensitivity.csv`, `..._summary.csv`, and
  `..._header.txt`, of which only the summary ships. The total old-label
  supply per k (the 1500 labeled-sample g_l votes plus the k-dependent g_a
  anchor votes, 5*m0) is 5500, 3500, 2300, 1900 for k = 5, 10, 25, 50.
- Interval variant: `z` is primary for every arm; the `t_primary` rows
  (df `m0/2 - 1`; named `t_primary_exploratory` in the e2_table1 files)
  are an exploratory sensitivity only.

### E3 -- stress test of condition (A3) (exp12_e3_a3.py)
- Output: `results/e3_a3{,_summary}.csv` (+ header).
- Arms (5): anchor_only, fg, fg_ridge, fg_crossfit, fg_composite.
  `S = 2000` resampling replications per configuration. Sizes: chaosnli
  and cifar10n `N 2000, n 300, m0 80`; summeval `N 1000, n 300, m0 100`.
- Equivalence (TOST) at level 0.05: `tost_lo/hi` are the 90 percent CI
  `delta_hat +/- 1.6448536 se`; pass iff the CI lies inside
  `[-margin, margin]`. Margins: ChaosNLI `0.0252`, CIFAR-10N `0.0133`,
  SummEval `0.0153`.
- Where the margins come from: each margin is 0.25 times the median
  half-width (column `hw`) of seven methods that use the anchor
  (`anchor_only`, `ppi_anchor`, `fg`, `fg_l21`, `fg_full`, `fg_full3`,
  `ppi_anchor_tuned`) in the tables of the first runs on that dataset.
  The margins were fixed before E3 was run. ChaosNLI: the `prevalence`
  rows of `results/chaosnli.csv`, both proxies (14 rows), median
  0.10075. CIFAR-10N: the `animal` rows of `results/cifar10n.csv`
  (7 rows), median 0.0532. SummEval: `results/summeval.csv` (6 rows;
  this table has no `fg_full`), median 0.0614, which gives 0.01535 and
  was recorded as 0.0153. The three files are written by
  `exp3_chaosnli.py`, `exp4_cifar10n.py`, and
  `exp9_summeval.py estimate`. `reproduce.sh` deletes them after these
  scripts finish, so run the three scripts by hand to see them.
- Bias injection grid `delta_inj in {0.01, 0.02, 0.05}` (one-directional
  Bernoulli flips of positive anchor labels; induced bias `-delta_inj` in
  expectation); flip stream
  `default_rng([20260707, dataset_id, delta_code, split_or_rotation])`
  with `dataset_id` chaosnli 1, cifar10n 2, summeval 3 and
  `delta_code = round(100 * delta_inj) in {1, 2, 5}`. Control resampling
  `default_rng([20260707, dataset_id, 7, split_or_rotation])`; SummEval
  article-cluster bootstrap `default_rng([20260707, 3, 77, rotation])`,
  `B 2000`.
- Layout: chaosnli 100 splits (`default_rng(20260707 + i)`, roberta-large
  proxy); cifar10n annotator rotations 1/2/3 (animal coding primary, all
  ten class codings as supplement rows); summeval rotations 0/1/2.
- Negative controls (one per dataset) run the same TOST and must FAIL; a
  passing control is printed as a control surprise and kept.
- Bias-aware bands: pre-specified grid `B_total in {0.02, 0.05, 0.1, 0.2}`,
  `B_total` = the smallest grid value `>= |delta_total|` per finest unit.

### E4 -- SummEval three estimands (exp13_e4_summeval.py)
- Output: `results/e4_summeval{,_summary}.csv` (+ header). The file
  `e4_summeval.csv` is written by a full run and is not shipped.
- Universe 1600 pairs (100 articles x 16 systems), consistency dimension,
  binarization threshold `4.0`. Models haiku (primary), sonnet, opus.
  Rotations 0/1/2 (rotation r holds out expert r as the anchor; `Y = 1`
  iff the mean of the other two experts `>= 4`). Parser v2 leading-token
  digit rule; leading-token missing counts 0 (haiku), 18 (sonnet), 0
  (opus) of 1600.
- Estimand (i) fixed-1600: row-iid `N 1000, n 300, m0 100`, `S = 2000`,
  `z` intervals. In the result file its rows are `i_fixed_1600`. The
  Sonnet rows are `i_fixed_1582_completecase`, because 18 of its judge
  labels are missing; the block `i_common1582_sensitivity` repeats the
  analysis for all three models on the 1582 common rows.
- Estimand (ii) new articles (`ii_new_articles`): article-cluster
  bootstrap `B = 2000`, percentile `(2.5, 97.5)`. Estimand (iii) new
  articles and systems (`iii_new_articles_systems`): two-way cluster
  bootstrap `B = 2000`, percentile `(2.5, 97.5)`; its inference label in
  the result file is `twoway_pigeonhole_boot_percentile`.
- Seeds: replicate b of estimand e uses `default_rng([20260707, e, b])`,
  `e in {1, 2, 3, 4}` (4 = the common-universe sensitivity block).

### E5 -- pairwise sign certification (exp14_e5_table2.py)
- Output: `results/e5_table2.csv`, `results/e5_table2_summary.csv` (+ header).
- 100 splits, `S = 2000` design replications per split per n; design
  `N 2000, n in {2000 primary, 500 sensitivity}, m0 80`, with replacement
  from the 3113-item universe; all 36 system pairs estimated on the same
  drawn indices per replication (joint resampling). Split `i` uses the
  strict splitter `default_rng(20260707 + i)`; design draws use
  `default_rng([20260707, i, c])` with `c = 0` (n 2000), `c = 1` (n 500).
- Multiplicity: Westfall-Young step-down max-T (PRIMARY) at n 2000, with
  the plus-one correction `(count + 1)/(B + 1)`; a pair is certified if
  the adjusted p `< 0.05`. Holm on the normal marginal p-values is the
  SENSITIVITY column; the unadjusted per-pair z test is reported alongside.
- The 4 near-tied pairs (|median true gap| < 0.01) are reported with an
  exploratory flag only.
- Exact-null calibration of the familywise error rate: 100 null
  datasets, `S = 500` design draws at n 2000, 50 observed studies each,
  `default_rng([20260707, 777, null_idx])`. Realized global-null (weak)
  FWER: gold_only `0.0500 +/- 0.0028`, fg `0.0482 +/- 0.0030`, fg_ridge
  `0.0486 +/- 0.0029`.

### E6 -- LLM judge as proxy on ChaosNLI (exp17_e6_llmproxy.py)
- Output: `results/e6_llmproxy{,_summary}.csv` (+ header). The file
  `e6_llmproxy.csv` is written by a full run and is not shipped.
- Universe 3113 ChaosNLI items (SNLI + MNLI-m), 100 votes each. Models
  haiku (primary), sonnet, opus. 100 splits, `S = 2000`; design
  `N 2000, n 300, m0 80` from each model's post-drop universe; `z`
  intervals; estimand `theta_s` = scoring-half majority entailment share.
  Split `i` uses `default_rng(20260707 + i)`, continuing into the
  resampling draws.
- Parser v2 e/n/c leading-token rule; leading-token missing 17 (haiku),
  12 (sonnet), 1 (opus); retained universes 3096, 3101, 3112; common
  intersection universe 3087. Signed-error proxy-truth correlation
  (haiku, cross-split median) 0.4335.

### E7 -- CIFAR-10N per-class shares (exp16_e7_cifar.py)
- Output: `results/e7_cifar{,_summary}.csv` (+ header). The file
  `e7_cifar.csv` is written by a full run and is not shipped.
- `N 2000, n 300, m0 80`; `S = 2000` resampling replications per cell;
  bootstrap `B 2000` percentile. Six ordered (proxy, gold) annotator
  rotations from {1, 2, 3}: (1,2), (1,3), (2,1), (2,3), (3,1), (3,2);
  anchor = official label (delta 0 by construction, stated not tested).
- Codings: all ten per-class shares (each 0.10, all rare) plus animal
  (0.60); deer (class 4) is the pre-specified rare-class case. 66 cells
  (6 rotations x 11 codings).
- Reference-share arms (anchor_only, gold_only): Wilson (PRIMARY),
  Clopper-Pearson, bootstrap (B percentile), Wald (comparison). Anchored
  family (fg, fg_ridge, fg_crossfit, fg_composite, post_selection_guard):
  `z` Wald primary and `t_primary` exploratory (df `m0/2 - 1 = 39`). A
  stratified-anchor arm is reported next to anchor_only.
- Seed: each (rotation, coding) cell keyed
  `default_rng([20260707, f_ann, g_ann, coding_id, salt])` with salt 0
  (main resampling), 77 (bootstrap), 88 (stratified draw).

### E8 -- slope behind the gold-label rule (exp18_e8_slope.py)
- Output: `results/e8_slope.csv` (+ header). E8 draws no new samples.
  Its ChaosNLI units are the 100 splits of E2 and E6 (split `i` uses
  `default_rng(20260707 + i)`); within each unit the moments are taken
  over the full item set.
- Per unit it reports `slope = Cov(a - f, g - f) / Var(g - f)` and the
  threshold `(1 + m0/n) / 2`. Units: the 100 ChaosNLI splits for the
  roberta-large proxy (3113 items) and for the Haiku judge (the 3096
  items whose response starts with a valid label, e, n, or c); the 6
  CIFAR-10N role assignments x 11 codings;
  the 3 SummEval rotations with the Haiku judge. f, g and a are built
  with the functions of exp11, exp17, exp16 and exp13.
- Checks: the slope recomputed from three variances, the exact link to
  the share `P(a = g | g != f)` for 0/1 labels, and plug-in half-widths
  next to the half-widths in the E2, E6, E7 and E4 result files.
- CIFAR-10N: role pairs that swap f and g have slopes adding to one, so
  read the range over the six assignments, not the median.

## Figures and tables

Figure sources use the working-DGP simulation with `N 5000, n 500,
m0 100` and master seed `20260707`. `simulations.csv` holds six blocks:
A, the mean design (S 2000); B, the anchor-size sweep at gamma 0.5
(S 1500); C, the comparison over `n` at gamma 0.5 (S 1500); D, the win
rate design (S 2000); E, the regression design (S 1500); and F, one row
named `fg_t25` (untuned FG-PPI at `m0 = 25` with the exact t quantile at
24 degrees of freedom, S 1500), which the paper does not use.

| Paper item | Generator | Result file (script) | Key settings |
|---|---|---|---|
| Figure 1, main text (schematic) | make_figures.py | none (design sketch, no data) | samples U, L, A and the terms of Eq. (4) |
| Figure 2, main text (mechanism) | make_figures.py | simulations.csv (exp1_simulations.py) | mean block, S 2000, five arms |
| Figure 1, supplement (hook) | make_figures.py | simulations.csv (exp1_simulations.py) | mean block, S 2000, arms ppi and fg |
| Figure 2, supplement (m0-frontier) | make_figures.py | simulations.csv (exp1_simulations.py) | anchor-size sweep at gamma 0.5, S 1500 |
| Figure 3, supplement (heatmap) | make_figures.py | heatmap.csv (exp2_heatmap.py) | 49 cells, S 800, coverage on Blues, half-width on Oranges |
| Figure 4, supplement (profiles) | make_figures.py | heatmap.csv (exp2_heatmap.py) | 49 cells (7x7 delta by rho grid), S 800, ppi |
| Tables 3 and 4, supplement (vote budget) | (read from results) | e2_table1_summary.csv (exp11_e2_strict.py) | ANCHOR family k in {5,10,25,50} |
| Table 5, supplement (near-zero pairs) | (read from results) | e5_table2.csv, e5_table2_summary.csv (exp14_e5_table2.py) | 36 pairs, Westfall-Young |
| Table 8, supplement (slope) | (read from results) | e8_slope.csv, e8_slope_header.txt (exp18_e8_slope.py) | population moments, no resampling |
| Table 7, supplement (SummEval) | (read from results) | e4_summeval_summary.csv (exp13_e4_summeval.py) | three estimands, three judge models |

The six shipped figure PDFs have their text converted to outlines (no
embedded fonts). `make_figures.py` regenerates the same figures as
standard matplotlib PDFs; README.md gives the Ghostscript command used
for the conversion and the note on fonts.
