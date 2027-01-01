"""Agreement between ``llmlab.evals.ifeval`` and the official reference evaluator.

The reference (vendored unmodified in ``third_party/instruction_following_eval``)
is run through its own ``evaluation_lib.test_instruction_following_strict`` and
``..._loose`` functions. Both evaluators score the same (instructions, kwargs,
response) cases, and every per-instruction disagreement is listed.

Case sources:
* ``--synthetic``: a deterministic edge-case suite built here, covering all 25 types.
* ``--responses FILE.jsonl``: rows in the official input format
  (key, prompt, instruction_id_list, kwargs) plus a ``response`` field, for example
  model outputs from the IFEval pilot.
* ``--official INPUT.jsonl RESPONSES.jsonl``: the official repository's input data and its
  example response file ({prompt, response}), joined on the prompt text.

**Pass rule.** Validation passes for a case set when every instruction check is scorable (no
missing optional dependency, no kwargs the reference answers at random) and strict and loose results
agree with the reference for 100% of instructions and prompts, and when this port declines every
probe in ``NONDETERMINISTIC_PROBES``. Any disagreement is a failure. It is reported, never averaged away.

**What is deliberately not compared.** The reference substitutes a random value for an instruction
argument that is missing, ``None`` or outside its domain (``instructions.py`` has 23 such fallbacks), so
its own verdict on such a case is not reproducible. Those cases are not agreement cases. This port
declines to score them and says why (``ifeval.validate_kwargs``); ``probe_nondeterministic`` asserts that
it does, and ``scan_dataset_kwargs`` reports how many real dataset prompts are affected and in which pool.

Requires the optional ``ifeval`` dependency group (absl-py, langdetect, nltk with
punkt, immutabledict). The vendored reference directory is added to ``sys.path``
explicitly; only its ``instruction_following_eval`` package is imported.

Usage::

    uv run python -m llmlab.evals.ifeval_validate --synthetic --out results/evals/ifeval_validation
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable

from llmlab.evals import ifeval

THIRD_PARTY = Path(__file__).resolve().parents[3] / "third_party"

_LONG = ("The quick brown fox jumps over the lazy dog. " * 6).strip()


def synthetic_cases() -> list[dict[str, Any]]:
    """Edge cases per instruction type. Expected values are not asserted here; the reference decides."""
    c: list[tuple[str, dict, str]] = []
    add = c.append
    for text in ("I love Python and java", "PYTHON only", "nothing here", "pythonic javascript"):
        add(("keywords:existence", {"keywords": ["python", "java"]}, text))
    for text, rel, f in (("the cat the dog THE end", "at least", 3), ("the theory", "less than", 2),
                         ("a.b a+b", "at least", 2), ("theme", "at least", 1)):
        add(("keywords:frequency", {"keyword": " the ", "relation": rel, "frequency": f}, text))
        add(("keywords:frequency", {"keyword": "the", "relation": rel, "frequency": f}, text))
    for text in ("A good day", "goodness me", "Bad-good", "no match"):
        add(("keywords:forbidden_words", {"forbidden_words": ["good", "bad"]}, text))
    # 'letter' must be a single a-z character: the reference replaces anything else with a *random*
    # letter, which no port can match (see NONDETERMINISTIC_PROBES and ifeval.valid_letter).
    for text, rel, f in (("Zebra zoo", "at least", 2), ("zz", "less than", 2), ("", "less than", 1)):
        add(("keywords:letter_frequency", {"letter": "z", "let_relation": rel, "let_frequency": f}, text))
        add(("keywords:letter_frequency", {"letter": "Z", "let_relation": rel, "let_frequency": f}, text))
    for text, lang in ((_LONG, "en"), ("Ceci est une phrase en français, assez longue pour la détection.", "fr"),
                       ("Esto es una frase en español bastante larga para detectar.", "en"), ("12345", "en")):
        add(("language:response_language", {"language": lang}, text))
    for text, rel, n in (("One. Two! Three? Four.", "at least", 4), ("Dr. Smith went home. He slept.", "less than", 3),
                         ("Version 3.5 is out. Great.", "at least", 3), ("no punctuation at all", "less than", 2),
                         ("Wait... what? Yes.", "at least", 3)):
        add(("length_constraints:number_sentences", {"relation": rel, "num_sentences": n}, text))
    for text, n in (("a *** b *** c", 3), ("*** a *** b", 2), ("a ****** b", 2), ("a *** *** b", 3), ("a\n***\nb", 2),
                    ("a***b", 2)):
        add(("length_constraints:number_paragraphs", {"num_paragraphs": n}, text))
    for text, rel, n in (("don't stop believing", "at least", 4), ("e-mail me", "less than", 3),
                         ("naïve café über", "at least", 3), ("a_b c", "at least", 3), ("", "less than", 1)):
        add(("length_constraints:number_words", {"relation": rel, "num_words": n}, text))
    for text, num, nth, word in (("Intro.\n\nSecond para.\n\nThird.", 3, 2, "second"),
                                 ('A\n\n"Quoted, start\n\nC', 3, 2, "quoted"),
                                 ("A\n\n\n\nB\n\nC", 3, 2, "b"), ("A\n\n\n\nB\n\nC", 3, 3, "b"),
                                 ("Only one", 1, 1, "only"), ("A\n\nB", 2, 2, "b"),
                                 ("x\n\n'it's\n\ny", 3, 2, "it"),
                                 ("A\n\n  \n\nB", 2, 2, "b"), ("A\n\nWord-final! tail", 2, 2, "word-final")):
        add(("length_constraints:nth_paragraph_first_word",
             {"num_paragraphs": num, "nth_paragraph": nth, "first_word": word}, text))
    for text in ("[name] and [address]", "[a] [b] [c]", "no placeholders", "[x][y]", "[ multi\nline ]"):
        add(("detectable_content:number_placeholders", {"num_placeholders": 2}, text))
    for text, marker in (("Hi.\nP.S. bye", "P.S."), ("Hi.\np. s. bye", "P.S."), ("Hi.\nP.P.S more", "P.P.S"),
                         ("Hi. PS bye", "P.S."), ("hi\nNote: x", "Note:"), ("hi P.S.", " P.S. ")):
        add(("detectable_content:postscript", {"postscript_marker": marker}, text))
    for text, n in (("* a\n* b", 2), ("- a\n- b\n- c", 3), ("* a\n- b", 2), ("** bold\n* a", 1), ("*a\n*b", 2),
                    ("--- rule\n- a", 1), ("text", 0)):
        add(("detectable_format:number_bullet_lists", {"num_bullets": n}, text))
    for text in ("My answer is yes.", "  My answer is no.  ", "My answer is Yes.", "Well, My answer is maybe. ok",
                 "My answer is yes"):
        add(("detectable_format:constrained_response", {}, text))
    for text, n in (("*one* and *two*", 2), ("**bold** text", 1), ("* *", 1), ("*a* **b**", 3), ("***x***", 1),
                    ("*multi\nline*", 1)):
        add(("detectable_format:number_highlighted_sections", {"num_highlights": n}, text))
    for text, sp, n in (("SECTION 1\na\nSECTION 2\nb", "SECTION", 2), ("Section 1 a Section 2 b", "Section", 3),
                        ("SECTION1 x", " SECTION ", 1), ("PARAGRAPH 1 a", "SECTION", 1)):
        add(("detectable_format:multiple_sections", {"section_spliter": sp, "num_sections": n}, text))
    for text in ('{"a": 1}', '```json\n{"a": 1}\n```', "```\n[1, 2]\n```", "not json", '```JSON\n{"a":1}```',
                 "Here: {\"a\": 1}", '"just a string"'):
        add(("detectable_format:json_format", {}, text))
    for text in ("<<My Title>>\nbody", "<< >>", "<<multi\nline>>", "no title", "<<<a>>>"):
        add(("detectable_format:title", {}, text))
    for text in ("first******second", "******a******b******", "same******same", "a******\n******b", "a******b******c",
                 "only one"):
        add(("combination:two_responses", {}, text))
    for text in ("Write a poem. Here it is.", "  write A POEM. sure", "Sure! Write a poem."):
        add(("combination:repeat_prompt", {"prompt_to_repeat": "Write a poem."}, text))
    for text, end in (("Thanks. Any other questions?", "Any other questions?"), ('"... is there anything else?"',
                      "Is there anything else?"), ("Any other questions? ok", "Any other questions?"),
                      ("x any other questions?  ", " Any other questions? ")):
        add(("startend:end_checker", {"end_phrase": end}, text))
    for text in ('"quoted"', ' "padded" ', '"', "'single'", '"a" b'):
        add(("startend:quotation", {}, text))
    for text, rel, n in (("THE BIG dog", "at least", 2), ("NASA and U.S.A. and FBI", "at least", 3),
                         ("WELL-KNOWN fact", "less than", 1), ("I am OK", "at least", 2), ("A1 B2", "at least", 2)):
        add(("change_case:capital_word_frequency", {"capital_relation": rel, "capital_frequency": n}, text))
    for text in (_LONG.upper(), "HELLO 123", "BONJOUR TOUT LE MONDE, COMMENT ALLEZ-VOUS AUJOURD'HUI?", "Mixed Case",
                 "123"):
        add(("change_case:english_capital", {}, text))
    for text in (_LONG.lower(), "hello 123", "bonjour tout le monde, comment allez-vous aujourd'hui?", "Mixed", "123"):
        add(("change_case:english_lowercase", {}, text))
    for text in ("no commas", "one, two", "full-width，comma", "Sure,\nthing"):
        add(("punctuation:no_comma", {}, text))
    # Loose-mode specific: preambles, trailing lines and markdown asterisks.
    add(("punctuation:no_comma", {}, "Sure, here it is:\nno commas here"))
    add(("startend:quotation", {}, 'Here you go:\n"quoted"\nHope this helps!'))
    add(("detectable_format:json_format", {}, "Sure:\n{\"a\": 1}"))
    add(("startend:end_checker", {"end_phrase": "Peace."}, "body\nPeace.\n**Note:** extra"))
    add(("change_case:english_lowercase", {}, "**title**\nall lowercase english words in this sentence"))
    add(("keywords:existence", {"keywords": ["rain"]}, "*rain* falls\n"))
    return [{"key": i, "prompt": f"synthetic-{i}", "instruction_id_list": [iid], "kwargs": [kw], "response": r}
            for i, (iid, kw, r) in enumerate(c)]


# Kwargs the reference evaluator randomizes, so its own verdict is not reproducible. These are *not*
# agreement cases: the only thing asserted is that this port declines to score them and says why.
NONDETERMINISTIC_PROBES: list[tuple[str, dict, str]] = [
    ("keywords:letter_frequency", {"letter": " Z ", "let_relation": "at least", "let_frequency": 2}, "Zebra zoo"),
    ("keywords:letter_frequency", {"letter": "#", "let_relation": "less than", "let_frequency": 2}, "no hash here"),
    ("keywords:letter_frequency", {"letter": "!", "let_relation": "at least", "let_frequency": 1}, "wow!"),
    ("keywords:letter_frequency", {"letter": "", "let_relation": "at least", "let_frequency": 1}, "anything"),
    ("keywords:letter_frequency", {"letter": "z", "let_relation": "at least"}, "zz"),
    ("keywords:frequency", {"keyword": "the", "relation": "at least"}, "the the"),
    ("keywords:frequency", {"keyword": "", "relation": "at least", "frequency": 1}, "anything"),
    ("keywords:existence", {"keywords": []}, "anything"),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 3, "first_word": "b"}, "A\n\nB"),
    ("length_constraints:nth_paragraph_first_word",
     {"num_paragraphs": 2, "nth_paragraph": 0, "first_word": "b"}, "A\n\nB"),
    ("length_constraints:number_words", {"relation": "at least", "num_words": -1}, "a b c"),
    ("length_constraints:number_words", {"relation": "at least"}, "a b c"),
    ("detectable_content:number_placeholders", {}, "[a] [b]"),
    ("startend:end_checker", {}, "the end"),
    ("language:response_language", {}, "hello world"),
]


def probe_nondeterministic() -> dict[str, Any]:
    """Check that this port declines every case the reference would answer at random."""
    rows = []
    for iid, kw, response in NONDETERMINISTIC_PROBES:
        result = ifeval.check_prompt(response, [iid], [kw])["instructions"][0]
        rows.append({"instruction_id": iid, "kwargs": kw, "declined": not result["supported"],
                     "reason": result.get("reason"),
                     "flagged_nondeterministic": bool(result.get("reference_nondeterministic"))})
    return {"n_probes": len(rows), "all_declined": all(r["declined"] for r in rows), "probes": rows}


def scan_dataset_kwargs(key: str = "ifeval") -> dict[str, Any]:
    """Prompts in the fetched IFEval split whose kwargs the reference randomizes, and their pools."""
    from llmlab.evals import pools  # noqa: PLC0415
    from llmlab.evals.data import load_split  # noqa: PLC0415
    from llmlab.evals.registry import load_dataset_registry  # noqa: PLC0415

    entry = load_dataset_registry()[key]
    rows = load_split(key, entry["eval_split"])
    pool_of: dict[int, str] = {}
    try:
        for pool, items in pools.manifest(key)["pools"].items():
            for e in items:
                pool_of[e["index"]] = pool
    except pools.PoolError:
        pool_of = {}
    affected = []
    for i, row in enumerate(rows):
        for iid, kw in zip(row["instruction_id_list"], row["kwargs"]):
            kw = {k: v for k, v in dict(kw).items() if v is not None}
            reason = ifeval.validate_kwargs(iid, kw)
            if reason:
                affected.append({"index": i, "key": row.get("key"), "instruction_id": iid, "kwargs": kw,
                                 "reason": reason, "pool": pool_of.get(i, "unallocated")})
    by_pool: dict[str, int] = {}
    for a in affected:
        by_pool[a["pool"]] = by_pool.get(a["pool"], 0) + 1
    return {"dataset": key, "split": entry["eval_split"], "revision": entry["revision"], "n_rows": len(rows),
            "n_affected_instructions": len(affected), "by_pool": by_pool, "affected": affected}


def read_official(input_path: Path, response_path: Path) -> list[dict[str, Any]]:
    inputs = [json.loads(x) for x in input_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    responses = {}
    for x in response_path.read_text(encoding="utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            responses[r["prompt"]] = r["response"]
    rows = [{**i, "response": responses[i["prompt"]]} for i in inputs if i["prompt"] in responses]
    missing = len(inputs) - len(rows)
    if missing:
        print(f"warning: {missing} input prompts have no official response and are not compared")
    return rows


def read_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                row = json.loads(line)
                if "response" not in row:
                    raise ValueError(f"row {row.get('key')} has no 'response' field")
                rows.append(row)
    return rows


def _load_reference():
    if str(THIRD_PARTY) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY))
    from instruction_following_eval import evaluation_lib  # noqa: PLC0415

    return evaluation_lib


def compare(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    ev = _load_reference()
    per_instruction: dict[str, dict[str, int]] = {}
    disagreements: list[dict[str, Any]] = []
    prompt_disagreements: list[dict[str, Any]] = []
    unscorable: list[dict[str, Any]] = []
    prompt_agree = {"strict": 0, "loose": 0}
    n_scorable_prompts = 0
    n_rows = 0
    for row in rows:
        n_rows += 1
        inp = ev.InputExample(key=row["key"], instruction_id_list=row["instruction_id_list"],
                              prompt=row["prompt"], kwargs=row["kwargs"])
        p2r = {row["prompt"]: row["response"]}
        ref = {"strict": ev.test_instruction_following_strict(inp, p2r),
               "loose": ev.test_instruction_following_loose(inp, p2r)}
        ours = ifeval.check_prompt(row["response"], row["instruction_id_list"], row["kwargs"])
        if not ours["prompt_scorable"]:
            unscorable.append({"key": row["key"], "reasons": [
                {"instruction_id": i["instruction_id"], "reason": i["reason"]}
                for i in ours["instructions"] if not i["supported"]]})
        else:
            n_scorable_prompts += 1
            for mode in ("strict", "loose"):
                ref_all = bool(ref[mode].follow_all_instructions)
                if ours[f"prompt_{mode}"] == ref_all:
                    prompt_agree[mode] += 1
                else:
                    prompt_disagreements.append({"key": row["key"], "mode": mode, "reference": ref_all,
                                                 "ours": ours[f"prompt_{mode}"],
                                                 "instruction_id_list": row["instruction_id_list"]})
        for idx, (iid, mine) in enumerate(zip(row["instruction_id_list"], ours["instructions"])):
            stats = per_instruction.setdefault(iid, {"n": 0, "agree_strict": 0, "agree_loose": 0, "unsupported": 0})
            stats["n"] += 1
            if not mine["supported"]:
                stats["unsupported"] += 1
                continue
            for mode in ("strict", "loose"):
                r = bool(ref[mode].follow_instruction_list[idx])
                if mine[mode] == r:
                    stats[f"agree_{mode}"] += 1
                else:
                    disagreements.append({"key": row["key"], "instruction_id": iid, "mode": mode,
                                          "reference": r, "ours": mine[mode], "kwargs": row["kwargs"][idx],
                                          "response": row["response"][:300]})
    n_instr = sum(s["n"] for s in per_instruction.values())
    n_scored_instr = n_instr - sum(s["unsupported"] for s in per_instruction.values())
    covered = sorted(per_instruction)
    passed = (not unscorable and not disagreements and not prompt_disagreements and n_rows > 0)
    return {
        "n_prompts": n_rows,
        "n_prompts_scorable": n_scorable_prompts,
        "n_instruction_checks": n_instr,
        "n_instruction_checks_scored": n_scored_instr,
        "instruction_types_covered": len(covered),
        "instruction_types_not_covered": sorted(set(ifeval.CHECKERS) - set(covered)),
        "prompt_level_agreement": {m: prompt_agree[m] / n_scorable_prompts if n_scorable_prompts else None
                                   for m in prompt_agree},
        "instruction_level_agreement": {
            m: (sum(s[f"agree_{m}"] for s in per_instruction.values()) / n_scored_instr) if n_scored_instr else None
            for m in ("strict", "loose")},
        "n_disagreements": len(disagreements),
        "n_prompt_disagreements": len(prompt_disagreements),
        "passed": passed,
        "per_instruction": dict(sorted(per_instruction.items())),
        "disagreements": disagreements,
        "prompt_disagreements": prompt_disagreements,
        "unscorable_prompts": unscorable,
        "coverage": ifeval.coverage(),
    }


def _environment() -> dict[str, Any]:
    import importlib.metadata as md  # noqa: PLC0415

    versions = {}
    for pkg in ("langdetect", "nltk", "absl-py", "immutabledict"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            versions[pkg] = None
    sums = (THIRD_PARTY / "instruction_following_eval" / "SHA256SUMS").read_text(encoding="utf-8")
    return {"package_versions": versions, "reference_sha256": sums.strip().splitlines(),
            "python": sys.version.split()[0]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", action="store_true")
    src.add_argument("--responses", type=Path)
    src.add_argument("--official", type=Path, nargs=2, metavar=("INPUT", "RESPONSES"))
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--scan-dataset", action="store_true",
                    help="also report fetched IFEval prompts whose kwargs the reference randomizes")
    args = ap.parse_args(argv)
    if args.synthetic:
        rows, name, source = synthetic_cases(), "synthetic", "synthetic edge cases"
    elif args.official:
        rows, name = read_official(*args.official), "official_" + args.official[1].stem
        source = [str(p) for p in args.official]
    else:
        rows, name, source = read_rows(args.responses), args.responses.stem, str(args.responses)
    result = compare(rows)
    probe = probe_nondeterministic()
    result["reference_nondeterministic_probe"] = probe
    result["passed"] = bool(result["passed"] and probe["all_declined"])
    if args.scan_dataset:
        try:
            result["dataset_scan"] = scan_dataset_kwargs()
        except Exception as error:  # noqa: BLE001
            result["dataset_scan"] = {"error": f"{type(error).__name__}: {error}"[:300]}
    result["source"] = source
    result["environment"] = _environment()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"agreement_{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({**{k: result[k] for k in ("n_prompts", "n_prompts_scorable", "n_instruction_checks",
                                                "n_instruction_checks_scored", "instruction_types_covered",
                                                "prompt_level_agreement", "instruction_level_agreement",
                                                "n_disagreements", "n_prompt_disagreements")},
                      "n_unscorable_prompts": len(result["unscorable_prompts"]),
                      "nondeterministic_probes_declined": probe["all_declined"],
                      "passed": result["passed"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
