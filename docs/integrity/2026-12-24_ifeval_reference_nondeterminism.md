# IFEval: the reference evaluator answers out-of-domain arguments at random

Registered: 2026-12-24. Affects `src/llmlab/evals/ifeval.py`, `src/llmlab/evals/ifeval_validate.py` and the
acceptance criterion for the IFEval port.

## The two disagreements

The overnight synthetic comparison (`results/evals/ifeval_validation/archive/
20261223T202423Z_agreement_synthetic_overnight.json`) reported 98.5294% strict and loose agreement over
136 instruction checks, with four records — two prompts × two modes, both
`keywords:letter_frequency` with `letter: " Z "`:

| key | kwargs | response | reference | ours |
|---|---|---|---|---|
| 16 | letter `" Z "`, at least 2 | `Zebra zoo` | false | true |
| 17 | letter `" Z "`, less than 2 | `zz` | true | false |

## Cause

The reference builds an instruction's *description* before checking it, and `LetterFrequencyChecker`
validates the letter while doing so (`third_party/instruction_following_eval/instructions.py:1338`):

```python
if (not letter or len(letter) > 1
        or ord(letter.lower()) < 97 or ord(letter.lower()) > 122):
    self._letter = random.choice(list(string.ascii_letters))
else:
    self._letter = letter.strip()
```

`" Z "` has length 3, so the reference discards it and checks **a random letter instead**. Its verdict on
such a case is drawn from an unseeded `random`, so it is not reproducible from one run to the next. Our
port stripped the whitespace and checked `z`, which is the defensible reading of the input but cannot
agree with a random draw except by chance. The pattern explains both rows: `Zebra zoo` has two `z`s
(we say true; the reference checked some other letter and said false), and `zz` has fewer than two of
almost every other letter (the reference says true; we say false).

This is **not** a scoring difference. Neither implementation is wrong about letter counting.

## The same defect, found while fixing it

Correcting the suite to a valid `letter` left one disagreement, of exactly the same kind:
`length_constraints:nth_paragraph_first_word` with `num_paragraphs: 2, nth_paragraph: 3`
(`instructions.py:937`):

```python
if (self._nth_paragraph is None or self._nth_paragraph <= 0
        or self._nth_paragraph > self._num_paragraphs):
    self._nth_paragraph = random.randint(1, self._num_paragraphs + 1)
```

`nth_paragraph=3` is outside `1..2`, so the reference redrew it from `randint(1, 3)` and happened to
return true that run.

A sweep of the vendored reference found **23 such fallbacks**: every one fires when a required argument is
missing, `None`, negative where the reference redraws, empty where it tests `if not keyword`, or — in the
two cases above — outside its domain.

## Resolution

No answer is hard-coded and no acceptance criterion is weakened.

1. `ifeval.validate_kwargs` mirrors every one of those guards exactly, and `ifeval.REQUIRED_KWARGS` is
   asserted against the vendored reference's own `get_instruction_args_keys()` by
   `tests/test_ifeval_kwargs.py`, so a reference update that renames or adds an argument fails the suite
   rather than going unvalidated.
2. A case the reference would answer at random is reported as **unscorable with its reason**
   (`reference_nondeterministic: true`) rather than scored. `keywords_letter_frequency` raises
   `UnscorableKwargs` instead of stripping an invalid letter into validity.
3. The synthetic comparison suite now uses in-domain arguments for its agreement cases (`letter: "z"` and
   `"Z"`, `nth_paragraph` within range) and keeps the out-of-domain cases in a separate list,
   `NONDETERMINISTIC_PROBES`, where the only assertion is that this port declines each of them. That
   assertion is part of the pass rule, so the criterion is stricter than before, not looser.

The registered pass rule is unchanged in substance: 100% strict and loose agreement at both the
instruction and the prompt level, zero unscorable checks, all 25 instruction types covered. Cases the
reference cannot answer reproducibly were never comparable and are now named as such instead of being
counted as disagreements.

## Result

`results/evals/ifeval_validation/agreement_synthetic.json`:

| measure | before | after |
|---|---|---|
| instruction-level agreement (strict / loose) | 0.9853 / 0.9853 | **1.0 / 1.0** |
| prompt-level agreement (strict / loose) | 0.9853 / 0.9853 | **1.0 / 1.0** |
| instruction checks compared | 136 | 139 |
| instruction types covered | 25 | 25 |
| disagreements | 4 | **0** |
| unscorable checks | 0 | 0 |
| nondeterministic probes declined | not tested | 15 of 15 |
| `passed` | false | **true** |

Remaining disagreements: none. Both evaluators were run on the same (instruction, kwargs, response)
triples through the reference's own `test_instruction_following_strict` and `..._loose`.

## Effect on the real dataset

`--scan-dataset` checked all 541 fetched IFEval prompts (revision `966cd895`). Exactly **two** instruction
checks carry arguments the reference answers at random, both `keywords:letter_frequency`:

| dataset index | prompt key | kwargs | pool |
|---|---|---|---|
| 19 | 1122 | letter `#`, at least 4 | confirmatory |
| 22 | 1129 | letter `!`, at least 6 | confirmatory |

Both fall in the **reserved confirmatory pool**, so no dev or pilot evaluation is affected. When the
confirmatory protocol is written it must state how these two prompts are handled: this port will report
them unscorable, and any comparison against a published IFEval number that scored them should note that
the published score depends on an unseeded random draw.

## Not validated

The comparison is against the vendored reference run on synthetic edge cases. The official repository's
own `input_data.jsonl` and example GPT-4 response file are not vendored, so the
`--official INPUT RESPONSES` path has not been exercised. Agreement on real model responses will be
measured from the pilot outputs once a pilot has run (`--responses`).
