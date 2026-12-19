# Evaluation protocol (Phase 3 preparation)

**Status: implemented and unit-tested on synthetic examples. No dataset has been downloaded and no
model has been evaluated with this infrastructure.**

## Components

| Module | Purpose |
|---|---|
| `configs/datasets.yaml` | Registry: Hub repository, pinned revision SHA, config, evaluation split, split sizes, license, gating, paper, task type, prompt protocol. Each entry has `kind: benchmark` or `generated`; generated data must never enter benchmark scores. |
| `llmlab.evals.registry` | Registry validation and **adapters**: pure functions from a raw dataset row to chat messages, gold answer and choice metadata |
| `llmlab.evals.extract` | Answer extraction in **strict** and **normalized** modes with an explicit outcome taxonomy |
| `llmlab.evals.ifeval` | Partial IFEval checker subset with fidelity labels |
| `llmlab.evals.records` | Prediction records (raw output stored verbatim) and summary metrics with Wilson 95% CIs |
| `tests/test_evals.py` | 29 synthetic tests (extraction edge cases, adapters, IFEval checkers, metrics) |

## Datasets (metadata verified 2026-12-19 from the Hub API; no data downloaded)

| Key | Repository @ revision | Eval split (n) | License (Hub card) | Task type |
|---|---|---|---|---|
| gsm8k | openai/gsm8k @ 740312ad… (config `main`) | test (1319) | MIT | numeric |
| arc_easy | allenai/ai2_arc @ 210d026f… (`ARC-Easy`) | test (2376) | CC-BY-SA-4.0 | multiple choice |
| arc_challenge | allenai/ai2_arc @ 210d026f… (`ARC-Challenge`) | test (1172) | CC-BY-SA-4.0 | multiple choice |
| boolq | google/boolq @ 35b264d0… | validation (3270) | CC-BY-SA-3.0 | yes / no |
| hellaswag | Rowan/hellaswag @ 218ec52e… | validation (10042) | **not stated on the card**; verify upstream before redistribution | multiple choice (generative) |
| mmlu | cais/mmlu @ c30699e8… (`all`) | test (14042) | MIT | multiple choice |
| ifeval | google/IFEval @ 966cd895… | train (count unknown; record after download) | Apache-2.0 | instruction following |

## Scoring rules

Each prediction is scored in two modes:

* **Strict**: the answer must be in the format the prompt asked for (`The answer is <n>`, a
  bare or marked letter, `yes`/`no`).
* **Normalized**: deterministic, lenient fallbacks (last number; "answer is X" anywhere; a unique
  *marked* letter such as `(B)`, `B)` or `option B`; a unique exact choice text; a unique yes/no).

The outcome taxonomy separates the failure types:

| Outcome | Meaning |
|---|---|
| `correct` | An answer was extracted and it matches the gold answer |
| `incorrect` | An answer was extracted and it is wrong (a reasoning or knowledge failure) |
| `format_failure` | No answer could be extracted (an instruction-following or format failure) |
| `ambiguous` | Conflicting answers were found; never guessed, counted as not correct |

Reported for each mode: accuracy with a Wilson 95% CI, the counts of each outcome, and
**accuracy given an answer** = correct / (correct + incorrect). The gap between strict and
normalized accuracy measures how much a score depends on format compliance.

Design choices tested on synthetic cases:

* A bare `A` followed by a word is *not* read as option A, because it is usually the English article.
* Conflicting stated answers (`The answer is 4 … the answer is 5`) are `ambiguous`, not "last one wins".
* Numbers: commas, `$`, trailing zeros, fractions and percentages are normalized with exact decimal arithmetic.
* ARC items with numeric labels (`1`–`4`) are relabelled A–E in dataset order, and the original labels are kept.

## IFEval coverage

22 of the 25 instruction types are implemented (18 `exact`, 4 `approximate`: word count and three
capitalization checks). Not implemented: `language:response_language` (needs a language detector),
`length_constraints:number_sentences` (needs the reference sentence splitter) and
`length_constraints:nth_paragraph_first_word`. A prompt that contains any unsupported instruction is
**unscorable** at prompt level, and the number of such prompts is reported. Strict and loose (IFEval-style
response variants) accuracies are computed at prompt and instruction level.

**This subset has not been validated against the reference implementation.** Before IFEval numbers
are reported, both checkers must score the same responses and their agreement must be recorded here.
Scores are not comparable to published IFEval results.

## Comparability caveats

* HellaSwag is scored generatively (choose a letter), not by log-likelihood ranking of endings, so
  scores are not comparable to leaderboards.
* MMLU and ARC use zero-shot chat prompting. 5-shot MMLU is a separate protocol.
* Small models often fail the strict format. Read strict and normalized scores together.

## Next steps (not started)

1. Download the evaluation splits at the pinned revisions (needs approval if large; total size to be
   checked first) into a cache kept separate from `datasets/` (legacy, generated).
2. Validation run: 20 items per dataset, one model, then inspect raw outputs by hand before any full run.
3. Pre-register model comparisons (paired McNemar with Holm across datasets) before full runs.
