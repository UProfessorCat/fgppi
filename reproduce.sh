#!/usr/bin/env bash
# Reproduces every E1-E8 result and the six figures (two main-text,
# four supplement) in order.
#
# Run "bash download_data.sh" first to fetch the two public source
# datasets (ChaosNLI and the CIFAR-10N label file). The SummEval field
# file and both judge caches ship with this package, so the analysis
# needs no API key and no network once the two sources are in place.
#
# Every script derives its random streams from the master seed 20260707
# and runs serially by default; see REPRODUCIBILITY.md for the exact
# per-experiment key construction and constants.
set -e
cd "$(dirname "$0")"

# Motivation (premise) statistics reported in the paper. These run the
# ChaosNLI, CIFAR-10N, and SummEval loaders and the shipped judge caches,
# and write results/*_premise.txt.
python3 exp3_chaosnli.py               # ChaosNLI disagreement and proxy-error premise
python3 exp4_cifar10n.py               # CIFAR-10N annotator-error premise
python3 exp9_summeval.py premise       # SummEval crowd-vs-expert premise
python3 exp9_summeval.py estimate      # SummEval judge premise (from cache)
# The premise loaders write a few small CSVs that nothing else reads;
# remove them.
rm -f results/chaosnli.csv results/cifar10n.csv results/llm_proxy.csv results/summeval.csv

python3 exp1_simulations.py            # figure source -> results/simulations.csv
python3 exp2_heatmap.py                # figure source -> results/heatmap.csv
python3 exp10_e1_matrix.py             # E1 coverage/width matrix over estimands
python3 exp11_e2_strict.py             # E2 ChaosNLI strict split-vote protocol
python3 exp11_e2_strict.py --modules table1 --table1-tiekey registered  # E2 tie-key sensitivity -> results/e2_table1_tiekey_sensitivity*
python3 exp12_e3_a3.py                 # E3 stress: injection, controls, bias-aware bands
python3 exp13_e4_summeval.py           # E4 SummEval three estimands
python3 exp14_e5_table2.py             # E5 pairwise sign certification, Westfall-Young
python3 exp16_e7_cifar.py              # E7 CIFAR-10N per-class shares, annotator rotations
python3 exp17_e6_llmproxy.py           # E6 LLM judge as proxy on ChaosNLI
python3 exp18_e8_slope.py              # E8 slope and threshold per real data set (descriptive)
python3 results/make_b2b6_summary.py   # B2/B6 bias-aware summary from the E1 matrix
python3 make_figures.py                # six paper figures -> figures/

echo ALL DONE
