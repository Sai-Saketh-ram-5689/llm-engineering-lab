# Evaluation protocol (Phase 3 preparation)

**Status (2026-12-19): implemented and unit-tested on synthetic examples. The pilot runner, dataset fetcher
and IFEval reference validation are implemented but not yet executed. No dataset has been downloaded and
no model has been evaluated with this infrastructure.**

## Components

| Module | Purpose |
|---|---|
| `configs/datasets.yaml` | Registry: Hub repository, pinned revision SHA, config, evaluation split, split sizes, license, gating, paper, task type, prompt protocol. Each entry has `kind: benchmark` or `generated`; generated data must never enter benchmark scores. |
| `llmlab.evals.registry` | Registry validation and **adapters**: pure functions from a raw dataset row to chat messages, gold answer and choice metadata |
| `llmlab.evals.extract` | Answer extraction in **strict** and **normalized** modes with an explicit outcome taxonomy |
| `llmlab.evals.ifeval` | Port of all 25 reference IFEval checkers (logic mirrored line by line from the official `instructions.py`) |
| `llmlab.evals.ifeval_validate` | Agreement of the port with the unmodified reference evaluator in `third_party/instruction_following_eval` |
| `llmlab.evals.data` | Fetches benchmark files at the pinned revisions into the HF cache; manifest with SHA-256 and row counts |
| `llmlab.evals.pilot` | Pilot runner on the frozen validation pool; per-item tokens, latency, VRAM, energy |
| `llmlab.evals.records` | Prediction records (raw output stored verbatim) and summary metrics with Wilson 95% CIs |
| `tests/test_evals.py` | Synthetic tests (extraction edge cases, adapters, IFEval checkers, metrics, sample partition, thinking split) |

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
* **Normalized**: deterministic, lenient fallbacks (a LaTeX `\boxed{...}` answer; last number; "answer is X" anywhere; a unique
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

### Amendment 2027-01-01: boxed answers and the spill limit (post hoc)

Made after looking at the seven pilots of 2026-12-31, before any confirmatory item was used.

* Qwen3 in thinking mode often ends with `\boxed{B}`. The normalized scorer did not read boxes, so on ARC-Easy
  it marked such answers `ambiguous` whenever the text also discussed other options. A box is now read directly
  after the strict rule, for all task types. Boxes that disagree are `ambiguous`. Strict scoring is unchanged.
* `llmlab.evals.pilot rescore` writes corrected summaries and a per-item change list to
  `results/evals/pilot_rescored/`. The recorded runs are not modified. ARC-Easy normalized accuracy changes from
  42% to 74% (qwen3-0.6b thinking) and from 22% to 68% (qwen3-1.7b thinking); no other accuracy changes.
* `spill_items` now counts items above 128 MiB of shared GPU memory instead of 64. Every pilot reading was a
  constant 78 MiB regardless of model size, which is fixed overhead.
* The pilot figures show normalized accuracy, from the rescored summaries where they exist.

## IFEval coverage

All 25 instruction types registered in the reference `INSTRUCTION_DICT` are ported. Each
`check_following` reproduces the reference logic, including its quirks:
* keywords are used as unescaped regular expressions;
* words are counted as `\w+` tokens, so "don't" counts as two words;
* paragraphs are split on `\n\n` for `nth_paragraph_first_word`;
* an undetectable language counts as "followed".

Strict and loose (the reference's eight response variants) results are computed at prompt and instruction level.

Five checkers need optional libraries, as the reference does: `language:response_language`,
`change_case:english_capital` and `change_case:english_lowercase` need `langdetect`, and
`length_constraints:number_sentences` and `change_case:capital_word_frequency` need `nltk` with `punkt`.
Without them these checkers report `supported: false`, and their prompts are counted as **unscorable**,
never dropped. `langdetect` is randomized, and the reference does not seed it. This port sets
`DetectorFactory.seed = 0` and records that it did.

**Validation against the reference.** `python -m llmlab.evals.ifeval_validate --synthetic` scores a
deterministic edge-case suite (about 150 cases across all 25 types) with both evaluators. It uses the
unmodified reference files with recorded SHA-256 sums. `--responses` does the same for real model
outputs. Results go to `results/evals/ifeval_validation/`. **Status: not yet run** (it needs the optional
dependency group, which will be installed after the timing experiments). Until agreement is recorded here,
IFEval numbers from this lab are labelled unvalidated. Even after validation, scores on a 20- to 50-prompt
pilot sample are not comparable to published full-set IFEval results.

## Pilot protocol (Phase 3, validation pool only)

* **Sample separation.** For each dataset, a seeded permutation of the evaluation split (seed 2026121950
  plus the CRC32 of the dataset key) defines a **validation pool** (the first 50 items, for pilots and
  development) and a **confirmatory pool** (the next 300 items, reserved). Both are frozen in
  `results/evals/samples/<dataset>.json` together with the SHA-256 of the rows. The pilot runner refuses
  to run if the data differ, and never touches the confirmatory pool.
* **Token budgets** (`max_new_tokens`; non-thinking / thinking): numeric (GSM8K) 512 / 2048; multiple
  choice 32 / 1024; yes/no 16 / 1024; IFEval 1024 / 2048. Hitting the budget without an end-of-sequence
  token is recorded as `hit_budget`.
* **Qwen3 thinking.** The chat-template switch `enable_thinking` is set per run and recorded. Output is split at the
  `</think>` token ID, and only the text after it is scored. An unclosed block counts as a format failure,
  flagged `thinking_truncated`, and the thinking-token count is reported separately. Non-thinking runs
  decode greedily. Thinking runs use the model's own `generation_config` sampling (temperature 0.6, top-p 0.95,
  top-k 20 for Qwen3), because the vendor recommends against greedy decoding in thinking mode. Each item uses a
  fixed seed. Thinking-mode results are therefore single samples, not expectations.
* **Recorded per item:**
  * the raw output (full, verbatim) and the scored answer text;
  * strict and normalized outcomes, or IFEval strict and loose results;
  * prompt, generated and thinking tokens;
  * CUDA-synchronized latency;
  * peak allocated VRAM;
  * energy (NVML energy counter, otherwise integrated power);
  * GPU temperature and Windows shared-memory spill.
* **Summary per dataset:**
  * accuracy (strict, normalized and given an answer) with Wilson CIs;
  * format-failure rate;
  * **invalid-response rate**, where invalid means an empty answer, a budget hit or a generation error;
  * mean tokens, mean and median latency, maximum VRAM, and energy per item and per generated token.

## Comparability caveats

* HellaSwag is scored generatively (choose a letter), not by log-likelihood ranking of endings, so
  scores are not comparable to leaderboards.
* MMLU and ARC use zero-shot chat prompting. 5-shot MMLU is a separate protocol.
* Small models often fail the strict format. Read strict and normalized scores together.

## Next steps

1. After the timing experiments: install the optional `evals` and `ifeval` dependency groups (pyarrow;
   langdetect, nltk with punkt, absl-py, immutabledict), fetch GSM8K, ARC-Easy, BoolQ and IFEval at the
   pinned revisions (dry run first to check sizes), and run the IFEval reference validation.
2. Pilot: 20 validation items per dataset per model and mode, then inspect raw outputs by hand.
3. Pre-register model comparisons on the confirmatory pool (paired McNemar with Holm across datasets)
   before any confirmatory run. First comparison: [protocols/phase3_model_comparison.md](protocols/phase3_model_comparison.md).
