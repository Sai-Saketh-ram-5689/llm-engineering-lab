"""Phase 3 evaluation infrastructure (no dataset is downloaded by this package).

* ``extract``: answer extraction with strict and normalized modes and an
  explicit extraction status, so formatting failures stay separate from
  reasoning failures.
* ``ifeval``: a documented partial subset of IFEval instruction checkers.
* ``registry``: dataset registry (licenses, pinned revisions, sample counts).
* ``records``: prediction records that keep raw model output, plus metrics.
"""
