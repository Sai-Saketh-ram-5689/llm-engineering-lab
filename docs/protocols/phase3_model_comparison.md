# Pre-registration: Phase 3 comparison M1, Qwen2.5-1.5B vs Qwen3-1.7B at 4-bit

| | |
|---|---|
| Status | **Pre-registered** before any confirmatory item was evaluated |
| Registered | 2027-01-01 (the commit that adds this file) |
| Code | `src/llmlab/confirmatory/model_comparison.py` (design constants, runner, analysis) |
| Launcher | `scripts/run_model_comparison.py` |
| Tests | `tests/test_model_comparison.py` (synthetic data) |

## 1. Question

On a 4 GiB laptop GPU, which is the better small general model when both are quantized to NF4 and neither
uses a thinking mode: Qwen2.5-1.5B-Instruct or Qwen3-1.7B?

## 2. Why this comparison

The pilot of 2026-12-31 (50 items per dataset, a separate pool) covered seven configurations. Repeating all seven
on 300 items would take about 50 GPU hours, so the design is limited to one question that fits in 2–3 hours.
These two were the strongest non-thinking configurations, and the pilot suggests that neither wins everywhere:

| Pilot, n = 50 | Qwen2.5-1.5B | Qwen3-1.7B | Only Qwen2.5 correct | Only Qwen3 correct |
|---|---:|---:|---:|---:|
| GSM8K | 60% | 78% | 2 | 11 |
| ARC-Easy | 94% | 90% | 3 | 1 |
| BoolQ | 72% | 56% | 10 | 2 |

The pair was chosen *because of* these results, so the pilot gaps are likely to be overestimates. That is the reason for
testing on new items. Pilot items are not reused or pooled with the new data.

IFEval is left out. It costs over 20 s per item for both models, and the pilot gap (36% vs 72%) was too large to be worth
the time. No confirmatory claim about instruction following will be made.

## 3. Design

| Factor | Value |
|---|---|
| Models | `qwen2.5-1.5b-instruct`, `qwen3-1.7b`, at the revisions pinned in `configs/models.yaml` |
| Weights | NF4, FP16 compute, default SDPA, batch size 1 |
| Decoding | Greedy; Qwen3 with `enable_thinking=False` |
| Prompts and token budgets | Unchanged from the pilot (GSM8K 512, ARC-Easy 32, BoolQ 16 new tokens) |
| Items | The first 200 (GSM8K), 300 (ARC-Easy) and 300 (BoolQ) of the frozen confirmatory pool, in its seeded random order |
| Pairing | Both models answer the same items |
| Order | Qwen2.5 then Qwen3; within a model ARC-Easy, BoolQ, GSM8K |

The other 100 GSM8K items, and all 300 IFEval items, stay reserved.

**Time.** From pilot mean latencies: 46 min for Qwen2.5-1.5B and 70 min for Qwen3-1.7B, plus loading and a 5-minute
cooling gap, about 2 h 5 min. One non-thinking pilot configuration took 60% longer than its estimate, so 3 hours are allowed.

**Power** (simulated, exact McNemar at the strictest Holm step, α = 0.05/3, with the pilot's discordance rates):

| Dataset | n | Power at a true gap of 8 points | 10 points | 12 points | 15 points |
|---|---:|---:|---:|---:|---:|
| GSM8K | 200 | 39% | 61% | 82% | 97% |
| BoolQ | 300 | 63% | 86% | 97% | > 99% |

For ARC-Easy (n = 300, fewer discordant items) power is 46% at 4 points and 91% at 6 points. Smaller true gaps than
these are likely to be missed.

## 4. Hypotheses

* **H-M1.** Qwen3-1.7B has higher accuracy than Qwen2.5-1.5B on GSM8K.
* **H-M2.** Qwen2.5-1.5B has higher accuracy than Qwen3-1.7B on BoolQ.
* **H-M3.** ARC-Easy: no direction is predicted.

## 5. Analysis

* **Primary metric:** normalized accuracy, with the scorer as committed here. It includes the `\boxed{}` rule added on
  2027-01-01, which changed no pilot outcome for either of these two models.
* **Test:** exact two-sided McNemar per dataset, Holm-adjusted over the three datasets, α = 0.05.
* **Effect size:** paired accuracy difference (Qwen3 − Qwen2.5) with a 95% percentile bootstrap CI over items
  (10,000 resamples, seed 2027010101), plus the discordant counts.
* **Decision:** H-M1 and H-M2 are *supported* if the Holm-adjusted p < 0.05 in the predicted direction, *contradicted* if
  p < 0.05 in the opposite direction, and otherwise "no difference detected". The last is not evidence that the models are equal.
* **Secondary, descriptive only:** strict accuracy, median latency per item, peak memory, format failures.

## 6. Exclusions, failures and stopping

* No item is excluded. An empty answer, a format failure, an ambiguous answer or a generation error counts as not correct.
* If either model has generation errors on more than 2% of a dataset's items, that dataset is *not evaluable*. It stays in the
  Holm family with p = 1.
* Fixed n. The analysis refuses to run until both models have every registered item, so there are no interim looks.
* An interrupted run resumes item by item, and finished items are never regenerated. If only part of the run is finished in one
  session, it continues in the next.
* The runner opens the confirmatory pool only when this protocol, the scorer, the runner and the analysis are committed and unmodified.

## 7. Limits of the conclusion

* It covers these two checkpoints, this quantization, zero-shot prompts and greedy decoding. It says nothing about thinking mode.
* The benchmarks are public, so either model may have seen some items in training.
* Scores come from a subset with this lab's prompts and are not comparable to published leaderboards.

## 8. Deviations

* **2027-01-01, during data collection, before any analysis.** The completeness check compared item IDs in two formats
  (`gsm8k:970` in the frozen manifest, `gsm8k-970` in the records), so it reported "0 of 300" for a complete model and
  blocked the analysis. `record_ids` now converts them. The run itself was not affected: every record was checked to be a
  registered item, in the registered order. Hypotheses, items, n, prompts, scorer and tests are unchanged.
* While this was being traced, the end of the runner's log showed three individual Qwen2.5-1.5B GSM8K outcomes. No accuracy,
  count or comparison was computed or seen before both models were complete.
