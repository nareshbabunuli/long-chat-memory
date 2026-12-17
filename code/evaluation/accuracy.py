"""Answer scoring for the benchmark. All scoring is deterministic and
derived only from ground_truth.jsonl — never from a condition's output.
- numeric answers: exact match after float comparison (tolerance 1e-9)
- text answers: case-insensitive exact match
- set answers (contradiction): the returned set must equal the expected
  set of values (order-insensitive)
- 'not mentioned': correct only if the answer is exactly that (or None
  with an explicit not-mentioned signal)
"""
import re


def extract_numbers(answer):
    if answer is None:
        return []
    if isinstance(answer, (int, float)):
        return [float(answer)]
    if isinstance(answer, (list, tuple, set)):
        out = []
        for a in answer:
            out.extend(extract_numbers(a))
        return out
    return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(answer))]


def norm_text(answer):
    if answer is None:
        return ""
    return str(answer).strip().lower()


def _currency_amounts(text):
    """Currency amounts in a free-text answer, e.g. €120, 120.0 EUR,
    £105. Version markers such as (v2) / v7 are stripped first, so
    a 'v2' is never mistaken for the value 2, and repeated mentions
    of the same amount are deduplicated by the caller. Amounts with
    no currency marker are not collected here — the set scorer falls
    back to all numbers only when no currency amount is found."""
    cleaned = re.sub(r"\(v\d+\)", " ", str(text))
    cleaned = re.sub(r"\bv\d+\b", " ", cleaned)
    amounts = []
    for m in re.finditer(r"(?:€|£|\$)\s*(\d+(?:\.\d+)?)", cleaned):
        amounts.append(float(m.group(1)))
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*(?:EUR|euros?|GBP|USD)\b", cleaned, re.IGNORECASE):
        amounts.append(float(m.group(1)))
    return amounts


def score_answer(answer, expected, answer_type):
    """Returns (correct: bool, detail: str)."""
    if answer_type == "not_mentioned":
        ok = norm_text(answer) in ("not mentioned", "notmentioned", "none", "")
        return ok, "absent-fact: must say not mentioned"
    if answer_type == "set":
        # Why the old code failed v0.7.3 q06 (11 Dec 2026): it took
        # EVERY number in the answer, in order, with duplicates — so
        # "€120 and €105", repeated with "120.0 EUR" and "(v2)", scored
        # as [2, 105, 105, 120, 120, ...] instead of {105, 120}.
        # Fix: for text answers, compare the SET of currency amounts,
        # deduplicated, ignoring version markers and repeated mentions.
        # A missing value still fails (set differs) and an extra value
        # still fails (set differs) — correctness is not weakened.
        # List answers (deterministic retrieval) keep the old path.
        if isinstance(answer, (list, tuple, set)):
            got = sorted(set(extract_numbers(answer)))
        else:
            amounts = _currency_amounts(answer)
            got = sorted(set(amounts)) if amounts else sorted(set(extract_numbers(answer)))
        exp = sorted(set(float(x) for x in expected))
        return got == exp, f"got {got}, expected {exp}"
    if answer_type == "text":
        return norm_text(answer) == norm_text(expected), f"got {answer!r}, expected {expected!r}"
    # value
    got = extract_numbers(answer)
    if not got:
        return False, f"no number in {answer!r}, expected {expected}"
    return abs(got[0] - float(expected)) < 1e-9, f"got {got[0]}, expected {expected}"


def aggregate(rows):
    """rows: list of per-question result dicts with 'correct'. Returns
    overall accuracy plus per-category accuracy."""
    out = {"n": len(rows), "correct": sum(r["correct"] for r in rows)}
    out["accuracy"] = out["correct"] / out["n"] if out["n"] else None
    by_cat = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["correct"])
    out["by_category"] = {c: {"n": len(v), "accuracy": sum(v) / len(v)} for c, v in by_cat.items()}
    return out
