"""Answer extraction and scoring with an explicit failure taxonomy.

Every scored prediction gets one ``outcome``:

* ``correct``: the extracted answer matches the gold answer.
* ``incorrect``: a valid answer was extracted and it is wrong (a reasoning or knowledge failure).
* ``format_failure``: no valid answer could be extracted.
* ``ambiguous``: several different valid answers were found and the protocol
  forbids guessing. Reported separately; counted as not correct.

Two modes are scored side by side:

* **strict**: the answer must appear in the format the prompt asked for
  (for example ``The answer is 42`` / ``#### 42`` for GSM8K, or a single letter for
  multiple choice).
* **normalized**: a lenient but deterministic fallback (a LaTeX ``\\boxed{...}``
  answer; last number in the text; a unique standalone choice letter; a unique yes/no).

The pair (strict, normalized) shows how much of a score depends on format
compliance rather than on the answer itself.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

CORRECT, INCORRECT, FORMAT_FAILURE, AMBIGUOUS = "correct", "incorrect", "format_failure", "ambiguous"

_NUM = r"[-+]?\$?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?"


@dataclass
class Extraction:
    """Result of extracting one answer in one mode."""

    mode: str
    value: str | None
    status: str  # "ok" | "no_answer" | "ambiguous"
    span: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _clean(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    # Remove common markdown emphasis that wraps answers.
    return text.replace("**", "").replace("__", "")


# ------------------------------------------------------------------ \boxed{...}
def _boxed_contents(text: str) -> list[str]:
    """Contents of every closed ``\\boxed{...}``, with nested braces balanced."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        depth, i = 1, m.end()
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end():i - 1])
    return out


def _plain_latex(text: str) -> str:
    """Drop the LaTeX wrappers models put around a boxed answer."""
    t = re.sub(r"\\[dt]?frac\s*\{(\d+)\}\s*\{(\d+)\}", r"\1/\2", text)
    t = t.replace("{,}", ",").replace("\\$", "").replace("\\%", "")
    t = re.sub(r"\\(?:text|textbf|mathbf|mathrm|boldsymbol)\s*(?=\{)", "", t)
    t = re.sub(r"\\[,;:! ]", " ", t)
    return t.replace("{", "").replace("}", "").strip()


def extract_boxed(task_type: str, text: str, labels: Sequence[str] | None = None) -> Extraction | None:
    """The answer stated in ``\\boxed{...}``, or None when no box holds a readable answer.

    Used by the normalized mode only: a box is an explicit final answer, but it is not the format
    the prompts ask for, so it never counts as strict. Boxes that disagree are ambiguous.
    """
    values: list[str] = []
    for content in _boxed_contents(_clean(text)):
        t = _plain_latex(content)
        if task_type == "numeric":
            found = [f for f in re.findall(_NUM, t) if parse_number(f) is not None]
            if len(found) == 1:
                values.append(found[0].replace(",", "").replace("$", "").strip())
        elif task_type == "multiple_choice":
            alt = "|".join(re.escape(label) for label in labels or ())
            m = re.fullmatch(rf"(?:option\s+)?\(?({alt})\)?(?:[.):].*)?", t, flags=re.IGNORECASE | re.DOTALL)
            if alt and m:
                values.append(m.group(1).upper())
        elif task_type == "yes_no":
            m = re.fullmatch(r"(yes|no|true|false)[.!]?", t.casefold())
            if m:
                values.append("yes" if m.group(1) in _YES else "no")
    if not values:
        return None
    distinct = {str(parse_number(v)) for v in values} if task_type == "numeric" else set(values)
    if len(distinct) > 1:
        return Extraction("normalized", None, "ambiguous", ", ".join(values))
    return Extraction("normalized", values[-1], "ok", values[-1])


# ------------------------------------------------------------------ numbers
def parse_number(text: str) -> Decimal | None:
    """Parse '1,234', '$5', '12.50', '3/4', '45%' to a Decimal. None when not numeric."""
    t = str(text).strip().replace("$", "").replace(" ", "").rstrip(".")
    percent = t.endswith("%")
    t = t.rstrip("%").replace(",", "")
    try:
        if "/" in t:
            num, den = t.split("/", 1)
            value = Decimal(num) / Decimal(den)
        else:
            value = Decimal(t)
    except (InvalidOperation, ZeroDivisionError, ValueError):
        return None
    if not value.is_finite():
        return None
    return value / 100 if percent else value


def numbers_equal(a: str | None, b: str | None, tol: Decimal = Decimal("1e-6")) -> bool:
    if a is None or b is None:
        return False
    x, y = parse_number(a), parse_number(b)
    return x is not None and y is not None and abs(x - y) <= tol


def gsm8k_gold(answer_field: str) -> str:
    """Gold answer from a GSM8K ``answer`` field (text after '####')."""
    if "####" not in answer_field:
        raise ValueError("GSM8K answer field has no '####' marker")
    return answer_field.split("####")[-1].strip().replace(",", "")


def extract_number_strict(text: str) -> Extraction:
    """Number after 'The answer is' / 'Answer:' / '####' (the requested format)."""
    t = _clean(text)
    pattern = rf"(?:the\s+(?:final\s+)?answer\s+is|answer\s*:|####)\s*:?\s*({_NUM})"
    found = [m.group(1) for m in re.finditer(pattern, t, flags=re.IGNORECASE)]
    if not found:
        return Extraction("strict", None, "no_answer")
    values = {str(parse_number(v)) for v in found}
    if len(values) > 1:
        return Extraction("strict", None, "ambiguous", ", ".join(found))
    return Extraction("strict", found[-1].replace(",", "").replace("$", "").strip(), "ok", found[-1])


def extract_number_normalized(text: str) -> Extraction:
    """Strict match if present, else a boxed number, else the last number in the text."""
    strict = extract_number_strict(text)
    if strict.status != "no_answer":
        return Extraction("normalized", strict.value, strict.status, strict.span)
    boxed = extract_boxed("numeric", text)
    if boxed:
        return boxed
    found = re.findall(_NUM, _clean(text))
    found = [f for f in found if parse_number(f) is not None]
    if not found:
        return Extraction("normalized", None, "no_answer")
    return Extraction("normalized", found[-1].replace(",", "").replace("$", "").strip(), "ok", found[-1])


# ------------------------------------------------------------------ multiple choice
def extract_choice_strict(text: str, labels: Sequence[str]) -> Extraction:
    """The response is just a label, optionally as '(B)', 'B.', 'Answer: B' or 'The answer is B'."""
    t = _clean(text).strip()
    alt = "|".join(re.escape(label) for label in labels)
    m = re.fullmatch(rf"(?:(?:the\s+)?answer(?:\s+is)?\s*:?\s*)?\(?({alt})\)?[.)]?", t, flags=re.IGNORECASE)
    if m:
        return Extraction("strict", m.group(1).upper(), "ok", m.group(0))
    # First line starting with a *marked* label ('B)', 'B.', '(B)', 'B:') or an
    # explicit 'Answer: B', followed by an explanation. A bare 'A ' is not
    # accepted (it is usually the article).
    first_line = t.splitlines()[0].strip() if t else ""
    patterns = (
        rf"(?:the\s+)?answer(?:\s+is)?\s*:?\s*\(?({alt})\)?(?:[.):]|\s|$).*",
        rf"\(({alt})\).*",
        rf"({alt})[.):](?:\s.*)?",
    )
    if len(first_line) <= 120:
        for pattern in patterns:
            m = re.fullmatch(pattern, first_line, flags=re.IGNORECASE if pattern is patterns[0] else 0)
            if m:
                return Extraction("strict", m.group(1).upper(), "ok", first_line)
    return Extraction("strict", None, "no_answer")


def extract_choice_normalized(text: str, labels: Sequence[str], choices: Sequence[str] | None = None) -> Extraction:
    """Strict, else a boxed label, 'answer is X' anywhere, a unique standalone label, or a unique exact choice text."""
    strict = extract_choice_strict(text, labels)
    if strict.status == "ok":
        return Extraction("normalized", strict.value, "ok", strict.span)
    boxed = extract_boxed("multiple_choice", text, labels)
    if boxed:
        return boxed
    t = _clean(text)
    alt = "|".join(re.escape(label) for label in labels)
    stated = re.findall(rf"answer\s*(?:is|:)\s*\(?({alt})\b\)?", t, flags=re.IGNORECASE)
    if stated:
        values = {s.upper() for s in stated}
        if len(values) == 1:
            return Extraction("normalized", values.pop(), "ok", stated[-1])
        return Extraction("normalized", None, "ambiguous", ", ".join(stated))
    # Marked labels only: '(B)', 'B)', 'B.', 'B:', 'option B', 'choice B', or a
    # label alone on its line. A bare 'A' followed by a space is usually the
    # English article, so it is not accepted.
    standalone = re.findall(rf"(?:^|[\s\[])\(({alt})\)", t)
    standalone += re.findall(rf"(?:^|[\s\[])({alt})[).:](?=\s|$)", t, flags=re.MULTILINE)
    standalone += re.findall(rf"\b(?:option|choice)\s+\(?({alt})\b", t, flags=re.IGNORECASE)
    standalone += re.findall(rf"^\s*({alt})\s*$", t, flags=re.MULTILINE)
    values = {s.upper() for s in standalone}
    if len(values) == 1:
        return Extraction("normalized", values.pop(), "ok", standalone[-1])
    if len(values) > 1:
        return Extraction("normalized", None, "ambiguous", ", ".join(sorted(values)))
    if choices:
        lowered = t.casefold()
        hits = [label for label, choice in zip(labels, choices)
                if choice and re.search(rf"(?<!\w){re.escape(choice.casefold())}(?!\w)", lowered)]
        if len(hits) == 1:
            return Extraction("normalized", hits[0].upper(), "ok", choices[list(labels).index(hits[0])])
        if len(hits) > 1:
            return Extraction("normalized", None, "ambiguous", ", ".join(hits))
    return Extraction("normalized", None, "no_answer")


# ------------------------------------------------------------------ yes / no
_YES, _NO = {"yes", "true"}, {"no", "false"}


def extract_yesno_strict(text: str) -> Extraction:
    t = _clean(text).strip().casefold()
    m = re.fullmatch(r"(?:answer\s*:\s*)?(yes|no|true|false)[.!]?", t)
    if m:
        return Extraction("strict", "yes" if m.group(1) in _YES else "no", "ok", m.group(0))
    return Extraction("strict", None, "no_answer")


def extract_yesno_normalized(text: str) -> Extraction:
    strict = extract_yesno_strict(text)
    if strict.status == "ok":
        return Extraction("normalized", strict.value, "ok", strict.span)
    boxed = extract_boxed("yes_no", text)
    if boxed:
        return boxed
    words = re.findall(r"\b(yes|no|true|false)\b", _clean(text).casefold())
    values = {"yes" if w in _YES else "no" for w in words}
    if len(values) == 1:
        return Extraction("normalized", values.pop(), "ok", words[0])
    if len(values) > 1:
        # Prefer the first word of the response when it is a verdict.
        first = re.match(r"\s*(yes|no|true|false)\b", _clean(text).casefold())
        if first:
            return Extraction("normalized", "yes" if first.group(1) in _YES else "no", "ok", first.group(1))
        return Extraction("normalized", None, "ambiguous", ", ".join(words))
    return Extraction("normalized", None, "no_answer")


# ------------------------------------------------------------------ scoring
def outcome(extraction: Extraction, gold: str, numeric: bool = False) -> str:
    if extraction.status == "no_answer":
        return FORMAT_FAILURE
    if extraction.status == "ambiguous":
        return AMBIGUOUS
    if numeric:
        return CORRECT if numbers_equal(extraction.value, gold) else INCORRECT
    return CORRECT if str(extraction.value).strip().casefold() == str(gold).strip().casefold() else INCORRECT


def score(task_type: str, raw_output: str, gold: str, labels: Sequence[str] | None = None,
          choices: Sequence[str] | None = None) -> dict[str, Any]:
    """Score one raw output in both modes. ``task_type``: numeric | multiple_choice | yes_no."""
    if task_type == "numeric":
        s, n = extract_number_strict(raw_output), extract_number_normalized(raw_output)
        numeric = True
    elif task_type == "multiple_choice":
        if not labels:
            raise ValueError("multiple_choice needs labels")
        s, n = extract_choice_strict(raw_output, labels), extract_choice_normalized(raw_output, labels, choices)
        numeric = False
    elif task_type == "yes_no":
        s, n = extract_yesno_strict(raw_output), extract_yesno_normalized(raw_output)
        numeric = False
    else:
        raise ValueError(f"unknown task_type {task_type!r}")
    return {
        "strict": {**s.as_dict(), "outcome": outcome(s, gold, numeric)},
        "normalized": {**n.as_dict(), "outcome": outcome(n, gold, numeric)},
        "gold": gold,
    }
