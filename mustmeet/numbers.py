"""Comparing numbers with fixed rules: is "£3 million" enough for "at least £5 million"?

Language models are unreliable at this, and it needs no understanding. The rules
only speak when the case is clear: one limit in the requirement, and the same
kind of number in the proof. Otherwise they say nothing.
"""

import re
from dataclasses import dataclass

NUMBER_WORDS = {
    word: value
    for value, word in enumerate(
        "one two three four five six seven eight nine ten eleven twelve".split(), start=1
    )
} | {"fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "ninety": 90}
_NUMBER = rf"(?:\d+(?:[.,]\d+)*|{'|'.join(NUMBER_WORDS)})"
_HOURS = {"second": 1 / 3600, "minute": 1 / 60, "hour": 1, "day": 24, "week": 168, "month": 730, "quarter": 2190, "year": 8760}
_UNIT = "|".join(_HOURS)
_TIMES = {"once": 1, "twice": 2}
_ADVERBS = {"hourly": 1, "daily": 24, "weekly": 168, "monthly": 730, "quarterly": 2190, "yearly": 8760, "annually": 8760}

_MONEY = re.compile(rf"(?P<sign>[£€$])\s?(?P<n>\d+(?:[.,]\d+)*)\s*(?P<scale>million|thousand|billion|[mk]\b)?", re.I)
_PERCENT = re.compile(r"(?P<n>\d+(?:[.,]\d+)?)\s?(?:%|per ?cent)", re.I)
_EVERY = re.compile(
    rf"\bevery (?:(?P<n>{_NUMBER}) )?(?P<unit>{_UNIT})s?\b"
    rf"|\b(?:(?P<times>once|twice)|(?P<count>{_NUMBER}) times) (?:a|per|each|every|in) (?P<unit2>{_UNIT})\b"
    rf"|\b(?P<adverb>{'|'.join(_ADVERBS)})\b",
    re.I,
)
_DURATION = re.compile(rf"\b(?P<n>{_NUMBER}) (?P<work>working |business )?(?P<unit>{_UNIT})s?\b", re.I)
_COUNT = re.compile(rf"\b(?P<n>{_NUMBER}) (?P<noun>[a-z]{{3,}}s)\b", re.I)

_MIN = re.compile(r"\b(at least|no less than|not less than|minimum of|a minimum|more than|above|or more)\W*$", re.I)
_MAX = re.compile(
    r"\b(within|at most|no more than|not more than|(?:not|no) (?:be )?(?:longer|later|older|higher|larger) than|maximum of"
    r"|below|under|less than|up to|in under)\W*$",
    re.I,
)


@dataclass(frozen=True)
class Amount:
    kind: str  # numbers are only compared within one kind
    value: float
    text: str
    start: int


def _value(text: str) -> float:
    if text.lower() in NUMBER_WORDS:
        return NUMBER_WORDS[text.lower()]
    text = re.sub(r"[.,](?=\d{3}\b)", "", text)  # 10,000 and 10.000
    return float(text.replace(",", "."))


def find_amounts(text: str) -> list[Amount]:
    found, used = [], []

    def add(match: re.Match, kind: str, value: float) -> None:
        if not any(start < match.end() and match.start() < end for start, end in used):
            used.append(match.span())
            found.append(Amount(kind, value, match.group().strip(), match.start()))

    for match in _MONEY.finditer(text):
        scale = {"t": 1e3, "k": 1e3, "m": 1e6, "b": 1e9}.get((match["scale"] or " ")[0].lower(), 1)
        add(match, f"money {match['sign']}", _value(match["n"]) * scale)
    for match in _PERCENT.finditer(text):
        add(match, "percent", _value(match["n"]))
    for match in _EVERY.finditer(text):
        if match["adverb"]:
            hours = _ADVERBS[match["adverb"].lower()]
        elif match["unit"]:
            hours = _HOURS[match["unit"].lower()] * _value(match["n"] or "1")
        else:
            times = _TIMES.get((match["times"] or "").lower()) or _value(match["count"])
            hours = _HOURS[match["unit2"].lower()] / times
        add(match, "interval", hours)
    for match in _DURATION.finditer(text):
        kind = "working time" if match["work"] else "time"
        add(match, kind, _value(match["n"]) * _HOURS[match["unit"].lower()])
    for match in _COUNT.finditer(text):
        add(match, f"number of {match['noun'].lower()}", _value(match["n"]))
    return sorted(found, key=lambda amount: amount.start)


def _limit(text: str) -> tuple[Amount, str] | None:
    """The one limit in a requirement, as (amount, "min" or "max")."""
    limits, intervals = [], []
    for amount in find_amounts(text):
        before = text[: amount.start]
        if amount.kind == "interval":
            intervals.append((amount, "max"))  # "at least every three months" is a longest interval
        elif _MIN.search(before):
            limits.append((amount, "min"))
        elif _MAX.search(before):
            limits.append((amount, "max"))
    limits = limits or intervals
    kinds = [amount.kind for amount, _ in limits]
    clear = [limit for limit in limits if kinds.count(limit[0].kind) == 1]
    return clear[0] if len(clear) == 1 else None


def compare(requirement: str, proof: str) -> tuple[bool, str, str] | None:
    """(fits, asked, found), or None when the rules cannot tell."""
    limit = _limit(requirement)
    if not limit:
        return None
    asked, side = limit
    found = [amount for amount in find_amounts(proof) if amount.kind == asked.kind]
    if not found:
        return None
    fits = {amount.value >= asked.value if side == "min" else amount.value <= asked.value for amount in found}
    if len(fits) != 1:
        return None  # some fit and some do not: a person must read it
    words = "at least " if side == "min" and asked.kind != "interval" else "" if asked.kind == "interval" else "at most "
    return fits.pop(), f"{words}{asked.text}", " and ".join(amount.text for amount in found)
