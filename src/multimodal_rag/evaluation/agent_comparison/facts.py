"""Deterministic key-fact matching -- the part of "precision" that doesn't
depend on an LLM judge.

Shared by the dataset audit (is the fact findable in the index at all?) and
the scoring (did the final answer state it?), so both apply exactly the same
notion of "contains this value".
"""

from __future__ import annotations

import re

_THOUSANDS = re.compile(r"(?<=\d)[,   ](?=\d{3}\b)")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    text = text.lower()
    text = text.replace("−", "-").replace("–", "-").replace("—", "-")
    text = _THOUSANDS.sub("", text)
    return _SPACES.sub(" ", text)


def contains_fact(text: str, fact: str) -> bool:
    haystack = normalize(text)
    needle = normalize(fact)
    if re.fullmatch(r"[-+]?\d+(\.\d+)?", needle):
        # A bare number must match as a whole number: "3" must not match
        # inside "300" or "0.35", and "-51.2" must not match "-51.25".
        if needle.startswith("-"):
            pattern = rf"(?<![\d.]){re.escape(needle)}(?![\d]|\.\d)"
        else:
            # An unsigned fact must not match a negative value's digits --
            # "56" is not "-56".
            pattern = rf"(?<![-\d.]){re.escape(needle)}(?![\d]|\.\d)"
        return re.search(pattern, haystack) is not None
    return needle in haystack


def fact_recall(text: str | None, facts: list[str]) -> float | None:
    if not facts:
        return None
    if not text:
        return 0.0
    return sum(contains_fact(text, f) for f in facts) / len(facts)
