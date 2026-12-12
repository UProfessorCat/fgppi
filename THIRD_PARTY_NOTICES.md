# Third-party notices

This package uses three public datasets. Each remains under its own
license at its original source; nothing here relicenses them. The two
source datasets are fetched by `download_data.sh` and are not
redistributed in this package. What ships is the author's code, a
field-only SummEval derivative, and the author's own judge-output caches.

The author's original code and documentation are released under the
MIT License (see LICENSE). That MIT license covers only the author's
original code and documentation; it does not cover the
third-party datasets below or the derived data products, which remain
governed by the terms recorded here.

## ChaosNLI (Nie, Zhou, and Bansal 2020)

- One hundred human votes per item for NLI examples, with the original
  dataset labels and released model predictions.
- Not redistributed here. `download_data.sh` fetches it from the official
  ChaosNLI release and verifies pinned SHA-256 checksums. Its license and
  terms are those of the ChaosNLI release.
- Used by E2, E5, E6, and E8, by the motivation (premise) statistics,
  and as one dataset in the E3 stress test.

## CIFAR-10N (Wei et al. 2022)

- Human re-annotations of the CIFAR-10 training images
  (`CIFAR-10_human.pt`).
- Not redistributed here. `download_data.sh` fetches the label file from
  the official CIFAR-10N repository (UCSC-REAL/cifar-10-100n) and verifies
  a pinned SHA-256. Its license and terms are those of that release. The
  underlying CIFAR-10 images are not needed and are not fetched.
- Used by E7 and E8, by the motivation (premise) statistics, and as one
  dataset in the E3 stress test.

## SummEval (Fabbri et al. 2021)

- Expert and crowd consistency annotations for 1600 summaries; a paired
  source file aligns them with CNN/DailyMail source articles.
- The 25 MB paired source-text file is NOT included. Provenance of that
  source: the Hugging Face dataset `KnutJaegersberg/summeval_pairs`,
  commit `bdd83ca3b139f959e3ca12987fb2b111bfa21abd`, file
  `model_annotations.aligned.paired.scored.jsonl`, sha256
  `dc7ea10399e76c52136f838727a46f0e2687fd584626c34b6e85b73698417853`;
  its source articles are CNN/DailyMail.
- What ships is `data/summeval/summeval_fields.jsonl`, a field-only
  derivative built by `summeval_build.py` from that source. Each record
  holds exactly six fields: `uid`, `article_id`, `system_id`, the expert
  score list, the turker score list, and a prompt hash (`phash`). It
  contains no CNN/DailyMail article text and no summary text.
- Redistribution basis for the derivative (checked on 2026-07-20): the
  official SummEval repository (Yale-LILY/SummEval) is
  MIT-licensed and its README states the human annotations are shared
  WITHOUT the source articles; the pinned Hugging Face source above is
  likewise labeled MIT on its dataset card. The shipped derivative
  carries only the numeric SummEval consistency scores and identifiers
  listed above and none of the CNN/DailyMail article or summary text, so
  it redistributes only annotation values that the SummEval authors
  themselves release under MIT.
- Used by E4 and E8, by the motivation (premise) statistics, and as one
  dataset in the E3 stress test.

## Judge-output caches (the author's derived artifacts)

- `data/chaosnli_judge_cache.jsonl` and `data/summeval/judge_cache.jsonl`
  are outputs the author obtained by running an LLM judge once over the
  items above. Each record holds an item id (`uid`), the judge model name
  (`model`), a prompt hash (`phash`), an answer (`answer`), and the judge
  call's input and output token counts (`in_tokens`, `out_tokens`);
  two-thirds of the records additionally carry a resolved model identifier
  (`resolved`). The token counts and model identifiers are metadata, not
  reply content.
- Each stored answer contains only the first whitespace-delimited token
  of the original reply. When valid, that token is 1-5 for SummEval or
  e/n/c for ChaosNLI. The 18 SummEval records and 30 ChaosNLI records
  whose first token is not a valid label retain that first token and are
  treated as missing by the leading-token parser. All text after the first
  token has been removed. This preserves exactly the outputs and
  missingness of the leading-token parser, the rule used for the judge
  analyses of E4, E6, and E8. The SummEval part of E3 and the SummEval
  judge premise read the first digit of the answer instead
  (`judge_scores` in `exp9_summeval.py`); they use only the Haiku
  records, each of whose 1,600 stored answers is a single digit, so
  their labels are also unchanged. Keeping only the first token does not
  preserve the historical whole-response diagnostics (the strict
  single-token reading and the v1 first-letter-anywhere parser applied
  to full replies), which cannot be recovered from the shipped caches;
  on the shipped caches those readings operate on the first token only,
  and the strict reading was verified directly to coincide with the
  leading-token rule there, because every accepted leading token is a
  bare single label.
- The caches are shipped so the analysis runs offline with no API key.
  They are derived model outputs used as the paper's proxy/judge, not a
  dataset introduced by this paper. The model names are third-party model
  identifiers.
