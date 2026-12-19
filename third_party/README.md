# Third-party code (unmodified)

## instruction_following_eval

* Source: https://github.com/google-research/google-research/tree/master/instruction_following_eval
  (files `instructions.py`, `instructions_util.py`, `instructions_registry.py`, `evaluation_lib.py`),
  fetched from the `master` branch on 2026-12-19.
* License: Apache License 2.0 (headers retained in each file). Copyright The Google Research Authors.
* Use: reference evaluator for validating `llmlab.evals.ifeval` (see `llmlab.evals.ifeval_validate`).
  It is never imported by the lab's own scoring code.
* Not modified. `__init__.py` was added (empty) so the directory is importable under its original package
  name. File hashes are in `SHA256SUMS`.
* Runtime needs: `absl-py`, `langdetect`, `nltk` (plus `punkt` data) and `immutabledict` (optional `ifeval` dependency group).
