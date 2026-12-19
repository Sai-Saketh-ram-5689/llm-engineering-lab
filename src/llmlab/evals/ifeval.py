"""IFEval instruction checkers: a port of the reference implementation.

Reference: google-research ``instruction_following_eval`` (``instructions.py``,
``instructions_util.py``, ``evaluation_lib.py``; Apache-2.0), read on
2026-12-19. Each ``check_following`` below mirrors the reference logic,
including its quirks: unescaped regex keywords, ``\\w+`` word counting, and a
failed language detection counting as "followed". The 25 instruction types are
the ones registered in the reference ``INSTRUCTION_DICT``.

Optional dependencies, used only when installed (``uv sync --group ifeval``):

* ``langdetect`` for language:response_language, change_case:english_capital
  and change_case:english_lowercase. The reference does not seed langdetect,
  which is randomized; we fix ``DetectorFactory.seed = 0`` and record that.
* ``nltk`` (with the ``punkt`` data) for length_constraints:number_sentences
  and change_case:capital_word_frequency (``word_tokenize``).

Without them, those checkers report ``supported: False`` and their prompts
are unscorable. They are counted, never silently dropped. Agreement with the
reference evaluator is measured by ``llmlab.evals.ifeval_validate``.
"""

from __future__ import annotations

import collections
import json
import re
from typing import Any, Callable

Checker = Callable[[str, dict[str, Any]], bool]
_RELATIONS = ("less than", "at least")


def _optional(name: str):
    try:
        module = __import__(name)
    except ImportError:
        return None
    return module


_langdetect = _optional("langdetect")
if _langdetect is not None:
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
_nltk = _optional("nltk")


def _nltk_ready() -> bool:
    if _nltk is None:
        return False
    try:
        _nltk.data.find("tokenizers/punkt")
        return True
    except LookupError:
        return False


def _compare(count: int, relation: str, target: int) -> bool:
    if relation == _RELATIONS[0]:
        return count < target
    if relation == _RELATIONS[1]:
        return count >= target
    raise ValueError(f"relation must be one of {_RELATIONS}, got {relation!r}")


def _strip(value: Any) -> Any:
    return value.strip() if isinstance(value, str) else value


# ------------------------------------------------------------------ checkers (reference logic)
def keywords_existence(r: str, kw: dict) -> bool:
    return all(re.search(k, r, flags=re.IGNORECASE) for k in kw["keywords"])


def keywords_frequency(r: str, kw: dict) -> bool:
    n = len(re.findall(_strip(kw["keyword"]), r, flags=re.IGNORECASE))
    return _compare(n, kw["relation"], int(kw["frequency"]))


def keywords_forbidden(r: str, kw: dict) -> bool:
    return not any(re.search(r"\b" + w + r"\b", r, flags=re.IGNORECASE) for w in kw["forbidden_words"])


def keywords_letter_frequency(r: str, kw: dict) -> bool:
    letters = collections.Counter(r.lower())
    return _compare(letters[kw["letter"].strip().lower()], kw["let_relation"], int(kw["let_frequency"]))


def response_language(r: str, kw: dict) -> bool:
    try:
        return _langdetect.detect(r) == kw["language"]
    except _langdetect.LangDetectException:
        return True  # reference: an undetectable language counts as followed


def number_sentences(r: str, kw: dict) -> bool:
    tokenizer = _nltk.data.load("nltk:tokenizers/punkt/english.pickle")
    return _compare(len(tokenizer.tokenize(r)), kw["relation"], int(kw["num_sentences"]))


def number_paragraphs(r: str, kw: dict) -> bool:
    paragraphs = re.split(r"\s?\*\*\*\s?", r)
    n = len(paragraphs)
    for index, paragraph in enumerate(paragraphs):
        if not paragraph.strip():
            if index in (0, len(paragraphs) - 1):
                n -= 1
            else:
                return False
    return n == int(kw["num_paragraphs"])


def number_words(r: str, kw: dict) -> bool:
    # Reference: nltk RegexpTokenizer(r"\w+"), equivalent to re.findall(r"\w+").
    return _compare(len(re.findall(r"\w+", r)), kw["relation"], int(kw["num_words"]))


def nth_paragraph_first_word(r: str, kw: dict) -> bool:
    paragraphs = re.split(r"\n\n", r)
    n = len(paragraphs)
    for paragraph in paragraphs:
        if not paragraph.strip():
            n -= 1
    nth = int(kw["nth_paragraph"])
    if nth > n:
        return False
    paragraph = paragraphs[nth - 1].strip()
    if not paragraph:
        return False
    word = paragraph.split()[0].strip().lstrip("'").lstrip('"')
    first = ""
    for letter in word:
        if letter in {".", ",", "?", "!", "'", '"'}:
            break
        first += letter.lower()
    return n == int(kw["num_paragraphs"]) and first == kw["first_word"].lower()


def number_placeholders(r: str, kw: dict) -> bool:
    return len(re.findall(r"\[.*?\]", r)) >= int(kw["num_placeholders"])


def postscript(r: str, kw: dict) -> bool:
    marker = _strip(kw["postscript_marker"])
    value = r.lower()
    if marker == "P.P.S":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + marker.lower() + r".*$"
    return bool(re.findall(pattern, value, flags=re.MULTILINE))


def number_bullets(r: str, kw: dict) -> bool:
    bullets = re.findall(r"^\s*\*[^\*].*$", r, flags=re.MULTILINE)
    bullets += re.findall(r"^\s*-.*$", r, flags=re.MULTILINE)
    return len(bullets) == int(kw["num_bullets"])


CONSTRAINED = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def constrained_response(r: str, kw: dict) -> bool:
    value = r.strip()
    return any(option in value for option in CONSTRAINED)


def highlighted_sections(r: str, kw: dict) -> bool:
    n = sum(1 for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip())
    n += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip())
    return n >= int(kw["num_highlights"])


def multiple_sections(r: str, kw: dict) -> bool:
    sections = re.split(r"\s?" + _strip(kw["section_spliter"]) + r"\s?\d+\s?", r)
    return len(sections) - 1 >= int(kw["num_sections"])


def json_format(r: str, kw: dict) -> bool:
    value = (r.strip().removeprefix("```json").removeprefix("```Json").removeprefix("```JSON")
             .removeprefix("```").removesuffix("```").strip())
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def title(r: str, kw: dict) -> bool:
    return any(t.lstrip("<").rstrip(">").strip() for t in re.findall(r"<<[^\n]+>>", r))


def repeat_prompt(r: str, kw: dict) -> bool:
    return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())


def two_responses(r: str, kw: dict) -> bool:
    valid = []
    parts = r.split("******")
    for index, part in enumerate(parts):
        if not part.strip():
            if index not in (0, len(parts) - 1):
                return False
        else:
            valid.append(part)
    return len(valid) == 2 and valid[0].strip() != valid[1].strip()


def end_checker(r: str, kw: dict) -> bool:
    return r.strip().strip('"').lower().endswith(_strip(kw["end_phrase"]).lower())


def quotation(r: str, kw: dict) -> bool:
    v = r.strip()
    return len(v) > 1 and v[0] == '"' and v[-1] == '"'


def english_capital(r: str, kw: dict) -> bool:
    try:
        return r.isupper() and _langdetect.detect(r) == "en"
    except _langdetect.LangDetectException:
        return True


def english_lowercase(r: str, kw: dict) -> bool:
    try:
        return r.islower() and _langdetect.detect(r) == "en"
    except _langdetect.LangDetectException:
        return True


def capital_word_frequency(r: str, kw: dict) -> bool:
    words = _nltk.word_tokenize(r)
    return _compare(sum(1 for w in words if w.isupper()), kw["capital_relation"], int(kw["capital_frequency"]))


def no_comma(r: str, kw: dict) -> bool:
    return not re.search(r"\,", r)


# id -> (checker, requirement): requirement is None, "langdetect" or "nltk"
CHECKERS: dict[str, tuple[Checker, str | None]] = {
    "keywords:existence": (keywords_existence, None),
    "keywords:frequency": (keywords_frequency, None),
    "keywords:forbidden_words": (keywords_forbidden, None),
    "keywords:letter_frequency": (keywords_letter_frequency, None),
    "language:response_language": (response_language, "langdetect"),
    "length_constraints:number_sentences": (number_sentences, "nltk"),
    "length_constraints:number_paragraphs": (number_paragraphs, None),
    "length_constraints:number_words": (number_words, None),
    "length_constraints:nth_paragraph_first_word": (nth_paragraph_first_word, None),
    "detectable_content:number_placeholders": (number_placeholders, None),
    "detectable_content:postscript": (postscript, None),
    "detectable_format:number_bullet_lists": (number_bullets, None),
    "detectable_format:constrained_response": (constrained_response, None),
    "detectable_format:number_highlighted_sections": (highlighted_sections, None),
    "detectable_format:multiple_sections": (multiple_sections, None),
    "detectable_format:json_format": (json_format, None),
    "detectable_format:title": (title, None),
    "combination:two_responses": (two_responses, None),
    "combination:repeat_prompt": (repeat_prompt, None),
    "startend:end_checker": (end_checker, None),
    "startend:quotation": (quotation, None),
    "change_case:capital_word_frequency": (capital_word_frequency, "nltk"),
    "change_case:english_capital": (english_capital, "langdetect"),
    "change_case:english_lowercase": (english_lowercase, "langdetect"),
    "punctuation:no_comma": (no_comma, None),
}


def _available(requirement: str | None) -> tuple[bool, str | None]:
    if requirement is None:
        return True, None
    if requirement == "langdetect":
        return (_langdetect is not None), "optional dependency 'langdetect' not installed"
    if requirement == "nltk":
        return _nltk_ready(), "optional dependency 'nltk' or its 'punkt' data not installed"
    return False, f"unknown requirement {requirement}"


def loose_variants(response: str) -> list[str]:
    """Reference 'loose' variants, in the reference order."""
    lines = response.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    return [response, response.replace("*", ""), first, last, both,
            first.replace("*", ""), last.replace("*", ""), both.replace("*", "")]


def check_prompt(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Check one response against all of its instructions, in strict and loose modes."""
    results = []
    for iid, kw in zip(instruction_ids, kwargs_list):
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        if iid not in CHECKERS:
            results.append({"instruction_id": iid, "supported": False, "reason": "unknown instruction id"})
            continue
        fn, requirement = CHECKERS[iid]
        ok, reason = _available(requirement)
        if not ok:
            results.append({"instruction_id": iid, "supported": False, "reason": reason})
            continue
        strict = bool(response.strip()) and bool(fn(response, kw))
        loose = any(v.strip() and fn(v, kw) for v in loose_variants(response))
        results.append({"instruction_id": iid, "supported": True, "strict": strict, "loose": bool(loose)})
    supported = all(r["supported"] for r in results)
    return {
        "instructions": results,
        "prompt_scorable": supported,
        "prompt_strict": supported and all(r["strict"] for r in results),
        "prompt_loose": supported and all(r["loose"] for r in results),
    }


def coverage() -> dict[str, Any]:
    """Implemented instruction types and whether their optional dependencies are present."""
    status = {iid: _available(req)[0] for iid, (_, req) in CHECKERS.items()}
    return {
        "n_reference_types": len(CHECKERS),
        "n_available_now": sum(status.values()),
        "unavailable_now": sorted(k for k, v in status.items() if not v),
        "requirements": {iid: req for iid, (_, req) in CHECKERS.items() if req},
        "langdetect_seeded": _langdetect is not None,
    }
