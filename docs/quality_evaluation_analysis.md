# Structured LLM Quality Evaluation

## Objective

Evaluate whether increasing model capacity improves answer correctness and instruction following under memory-constrained NF4 inference.

## Methodology

Two Qwen2.5 instruction-tuned models were evaluated using a custom dataset of 50 questions distributed equally across five categories.

Both models used greedy decoding, a maximum generation budget of 128 tokens, NF4 quantization and KV caching.

The scoring engine implemented normalized exact matching, numerical validation, multiple-choice validation and case-sensitive matching.

## Results

| Metric | Qwen 0.5B | Qwen 1.5B |
|---|---:|---:|
| Evaluated questions | 50 | 50 |
| Strictly correct | 23 | 35 |
| Strict accuracy | 46% | 70% |
| Model allocation | 452.20 MiB | 1159.59 MiB |

The larger model improved strict accuracy by 24 percentage points.

The largest improvement occurred in Python output prediction, followed by mathematical reasoning.

## Scoring Limitations

The multiple-choice scorer rejects answers containing additional option descriptions, even when the selected option is correct.

Consequently, strict accuracy measures both answer correctness and formatting compliance.

The original scoring protocol was retained to preserve experimental consistency.

## Conclusion

Increasing model capacity improved overall strict correctness on the custom evaluation dataset, while increasing GPU memory requirements.

The results motivate further investigation into parameter-efficient fine-tuning, instruction following and evaluation methodology.

## Limitations

The dataset is small, custom-built and not independently held out. Results cannot establish general model intelligence or standardized benchmark performance. Further evaluation on independent datasets is necessary.