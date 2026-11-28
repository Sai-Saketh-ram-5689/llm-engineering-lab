
import re
import unicodedata
from decimal import Decimal, InvalidOperation


def normalize(text):

    text = unicodedata.normalize(
        "NFKC",
        str(text),
    )

    text = text.strip().casefold()

    text = re.sub(r"\s+", " ", text)

    return text.rstrip(".!?").strip()


def parse_number(text):

    text = str(text).strip()

    pattern = (
        r"[+-]?"
        r"(?:\d{1,3}(?:,\d{3})+|\d+)"
        r"(?:\.\d+)?"
        r"(?:[eE][+-]?\d+)?"
    )

    if not re.fullmatch(pattern, text):

        return None

    try:

        value = Decimal(
            text.replace(",", "")
        )

        return value if value.is_finite() else None

    except InvalidOperation:

        return None


def extract_choice(text):

    text = str(text).strip()

    match = re.fullmatch(
        r"(?:answer:\s*)?\(?([A-D])\)?[.)]?",
        text,
        flags=re.IGNORECASE,
    )

    if match:

        return match.group(1).upper()

    return None


def score_response(response, expected, method):

    response = str(response).strip()
    expected = str(expected).strip()

    if method == "exact":

        correct = (
            normalize(response)
            == normalize(expected)
        )

    elif method == "case_sensitive":

        correct = response == expected

    elif method == "numeric":

        predicted = parse_number(response)
        target = parse_number(expected)

        correct = (
            predicted is not None
            and target is not None
            and predicted == target
        )

    elif method == "choice":

        correct = (
            extract_choice(response)
            == expected.upper()
        )

    else:

        raise ValueError(
            f"Unknown scoring method: {method}"
        )

    return {
        "correct": bool(correct),
        "score": int(correct),
        "scoring": method,
    }


def self_test():

    cases = [
        ("Tokyo", "Tokyo", "exact", True),
        ("TOKYO.", "Tokyo", "exact", True),
        ("Osaka", "Tokyo", "exact", False),
        ("30.0", "30", "numeric", True),
        ("1,000,000,000", "1000000000", "numeric", True),
        ("1e9", "1000000000", "numeric", True),
        ("30 and 40", "30", "numeric", False),
        ("The answer is 30", "30", "numeric", False),
        ("B", "B", "choice", True),
        ("Answer: B", "B", "choice", True),
        ("A", "B", "choice", False),
        ("B or C", "B", "choice", False),
        ("HELLO", "HELLO", "case_sensitive", True),
        ("hello", "HELLO", "case_sensitive", False),
        ("007", "007", "case_sensitive", True),
        ("7", "007", "case_sensitive", False),
    ]

    for response, expected, method, target in cases:

        result = score_response(
            response,
            expected,
            method,
        )

        assert result["correct"] == target, (
            f"Failed: {response}, "
            f"{expected}, {method}"
        )

    print(f"All {len(cases)} scorer tests passed.")


if __name__ == "__main__":

    self_test()
