"""Partial IFEval instruction checkers (deterministic, no extra dependencies).

IFEval (Zhou et al., 2023, dataset ``google/IFEval``) defines 25 verifiable
instruction types. This module reimplements a subset from the published
instruction definitions. **It has not yet been validated against the reference
implementation** (google-research ``instruction_following_eval``). Before IFEval
numbers are reported, agreement with the reference checker must be measured on
the same responses and recorded in ``docs/evaluation_protocol.md``.

Each checker has a fidelity label:

* ``exact``: the rule is fully specified by the instruction (counting a
  literal, checking a prefix or suffix, parsing JSON).
* ``approximate``: the reference uses a tokenizer or language detector that
  is not reproduced here (word counts, capital-letter checks).

Unsupported instructions make a prompt unscorable at prompt level. Such
prompts are counted and reported, never dropped silently.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

Checker = Callable[[str, dict[str, Any]], bool]


def _compare(count: int, relation: str, target: int) -> bool:
    relation = (relation or "").strip().lower()
    if relation in ("less than", "less_than"):
        return count < target
    if relation in ("at least", "at_least"):
        return count >= target
    raise ValueError(f"unknown relation {relation!r}")


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w+(?:['’]\w+)?\b", text)


def keywords_existence(r: str, kw: dict) -> bool:
    return all(re.search(re.escape(k), r, flags=re.IGNORECASE) for k in kw["keywords"])


def keywords_frequency(r: str, kw: dict) -> bool:
    n = len(re.findall(re.escape(kw["keyword"]), r, flags=re.IGNORECASE))
    return _compare(n, kw["relation"], int(kw["frequency"]))


def keywords_forbidden(r: str, kw: dict) -> bool:
    return not any(re.search(r"\b" + re.escape(w) + r"\b", r, flags=re.IGNORECASE) for w in kw["forbidden_words"])


def keywords_letter_frequency(r: str, kw: dict) -> bool:
    n = r.lower().count(kw["letter"].lower())
    return _compare(n, kw["let_relation"], int(kw["let_frequency"]))


def number_words(r: str, kw: dict) -> bool:
    return _compare(len(_words(r)), kw["relation"], int(kw["num_words"]))


def number_paragraphs(r: str, kw: dict) -> bool:
    paragraphs = [p for p in re.split(r"\s?\*\*\*\s?", r)]
    if any(not p.strip() for p in paragraphs[1:-1]):
        return False
    paragraphs = [p for p in paragraphs if p.strip()]
    return len(paragraphs) == int(kw["num_paragraphs"])


def number_placeholders(r: str, kw: dict) -> bool:
    return len(re.findall(r"\[.*?\]", r)) >= int(kw["num_placeholders"])


def postscript(r: str, kw: dict) -> bool:
    marker = kw["postscript_marker"].strip()
    if marker.lower() == "p.p.s":
        pattern = r"\s*p\.\s?p\.\s?s.*$"
    elif marker.lower() == "p.s.":
        pattern = r"\s*p\.\s?s\..*$"
    else:
        pattern = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(pattern, r.lower(), flags=re.MULTILINE))


def number_bullets(r: str, kw: dict) -> bool:
    bullets = re.findall(r"^\s*\*[^\*].*$", r, flags=re.MULTILINE)
    bullets += re.findall(r"^\s*-.*$", r, flags=re.MULTILINE)
    return len(bullets) == int(kw["num_bullets"])


CONSTRAINED = ("My answer is yes.", "My answer is no.", "My answer is maybe.")


def constrained_response(r: str, kw: dict) -> bool:
    return any(option in r.strip() for option in CONSTRAINED)


def highlighted_sections(r: str, kw: dict) -> bool:
    found = [h for h in re.findall(r"\*[^\n\*]*\*", r) if h.strip("*").strip()]
    found += [h for h in re.findall(r"\*\*[^\n\*]*\*\*", r) if h.removeprefix("**").removesuffix("**").strip()]
    return len(found) >= int(kw["num_highlights"])


def multiple_sections(r: str, kw: dict) -> bool:
    splitter = kw["section_spliter"].strip() + r"\s?\d+\s?"
    sections = re.split(r"\s?" + splitter, r)
    return len(sections) - 1 >= int(kw["num_sections"])


def json_format(r: str, kw: dict) -> bool:
    value = r.strip()
    for prefix in ("```json", "```Json", "```JSON", "```"):
        value = value.removeprefix(prefix)
    value = value.removesuffix("```").strip()
    try:
        json.loads(value)
    except ValueError:
        return False
    return True


def title(r: str, kw: dict) -> bool:
    return any(t.strip("<>").strip() for t in re.findall(r"<<[^\n]+>>", r))


def repeat_prompt(r: str, kw: dict) -> bool:
    return r.strip().lower().startswith(kw["prompt_to_repeat"].strip().lower())


def two_responses(r: str, kw: dict) -> bool:
    parts = r.split("******")
    valid = [p.strip() for p in parts]
    if len(parts) != 2 or not all(valid):
        return False
    return valid[0] != valid[1]


def end_checker(r: str, kw: dict) -> bool:
    return r.strip().strip('"').lower().endswith(kw["end_phrase"].strip().lower())


def quotation(r: str, kw: dict) -> bool:
    v = r.strip()
    return len(v) > 1 and v[0] == '"' and v[-1] == '"'


def english_capital(r: str, kw: dict) -> bool:
    return r.isupper()


def english_lowercase(r: str, kw: dict) -> bool:
    return r.islower()


def capital_word_frequency(r: str, kw: dict) -> bool:
    n = len([w for w in _words(r) if w.isupper()])
    return _compare(n, kw["capital_relation"], int(kw["capital_frequency"]))


def no_comma(r: str, kw: dict) -> bool:
    return "," not in r


CHECKERS: dict[str, tuple[Checker, str]] = {
    "keywords:existence": (keywords_existence, "exact"),
    "keywords:frequency": (keywords_frequency, "exact"),
    "keywords:forbidden_words": (keywords_forbidden, "exact"),
    "keywords:letter_frequency": (keywords_letter_frequency, "exact"),
    "length_constraints:number_words": (number_words, "approximate"),
    "length_constraints:number_paragraphs": (number_paragraphs, "exact"),
    "detectable_content:number_placeholders": (number_placeholders, "exact"),
    "detectable_content:postscript": (postscript, "exact"),
    "detectable_format:number_bullet_lists": (number_bullets, "exact"),
    "detectable_format:constrained_response": (constrained_response, "exact"),
    "detectable_format:number_highlighted_sections": (highlighted_sections, "exact"),
    "detectable_format:multiple_sections": (multiple_sections, "exact"),
    "detectable_format:json_format": (json_format, "exact"),
    "detectable_format:title": (title, "exact"),
    "combination:repeat_prompt": (repeat_prompt, "exact"),
    "combination:two_responses": (two_responses, "exact"),
    "startend:end_checker": (end_checker, "exact"),
    "startend:quotation": (quotation, "exact"),
    "change_case:english_capital": (english_capital, "approximate"),
    "change_case:english_lowercase": (english_lowercase, "approximate"),
    "change_case:capital_word_frequency": (capital_word_frequency, "approximate"),
    "punctuation:no_comma": (no_comma, "exact"),
}
UNSUPPORTED = {
    "language:response_language": "needs a language detector (reference uses langdetect)",
    "length_constraints:number_sentences": "needs the reference sentence splitter (nltk punkt)",
    "length_constraints:nth_paragraph_first_word": "needs the reference word tokenizer; not yet implemented",
}


def loose_variants(response: str) -> list[str]:
    """IFEval 'loose' variants: strip asterisks; remove the first line, the last line, or both."""
    lines = response.split("\n")
    no_first = "\n".join(lines[1:]).strip()
    no_last = "\n".join(lines[:-1]).strip()
    no_both = "\n".join(lines[1:-1]).strip()
    base = [response, no_first, no_last, no_both]
    return [v for b in base for v in (b, b.replace("*", ""))]


def check_prompt(response: str, instruction_ids: list[str], kwargs_list: list[dict[str, Any]]) -> dict[str, Any]:
    """Check one response against all of its instructions, in strict and loose modes."""
    results = []
    for iid, kw in zip(instruction_ids, kwargs_list):
        kw = {k: v for k, v in (kw or {}).items() if v is not None}
        if iid not in CHECKERS:
            results.append({"instruction_id": iid, "supported": False,
                            "reason": UNSUPPORTED.get(iid, "unknown instruction id")})
            continue
        fn, fidelity = CHECKERS[iid]
        strict = bool(response.strip()) and fn(response, kw)
        loose = any(v.strip() and fn(v, kw) for v in loose_variants(response))
        results.append({"instruction_id": iid, "supported": True, "fidelity": fidelity,
                        "strict": strict, "loose": loose})
    supported = all(r["supported"] for r in results)
    return {
        "instructions": results,
        "prompt_scorable": supported,
        "prompt_strict": supported and all(r["strict"] for r in results),
        "prompt_loose": supported and all(r["loose"] for r in results),
    }


def coverage() -> dict[str, Any]:
    """Which instruction types are implemented, and how faithfully."""
    return {
        "implemented": {k: v[1] for k, v in CHECKERS.items()},
        "unsupported": UNSUPPORTED,
        "n_implemented": len(CHECKERS),
        "n_reference_types": len(CHECKERS) + len(UNSUPPORTED),
    }
