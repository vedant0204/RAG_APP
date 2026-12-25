"""Judging whether the company's documents prove a requirement.

The model never writes a quote. It reads numbered sentences and answers with
numbers, and the app looks the sentences up. So every quote on screen is word
for word in the company's own file, with its page.
"""

import re
from dataclasses import dataclass, field
from datetime import date

from mustmeet.documents import Sentence
from mustmeet.llm import LanguageModel, read_json
from mustmeet.numbers import NUMBER_WORDS, compare
from mustmeet.requirements import Requirement
from mustmeet.search import EvidenceIndex

# What the model may answer, and "check" for when the app does not trust the answer.
VERDICTS = {
    "met": "Proven",
    "partly": "Partly proven",
    "conflict": "Conflict",
    "missing": "No evidence",
    "check": "Check by hand",
}

PROMPT = """You check whether a company's documents prove that it meets one requirement of a tender. A wrong "met" can cost the company the contract, so be strict.

Verdicts:
- "met": the sentences show that every part of the requirement is met. A higher level than required is also met.
- "partly": the sentences show that some part is met, but another part is not shown.
- "conflict": the sentences show that the company does not meet it. Examples: the amount is too low, the time is too long, the certificate has expired, something else is used.
- "missing": the sentences do not say anything about what is required.

Compare numbers, dates, names of standards and how often something happens. Do not guess. Do not count plans or intentions as proof.

Reply with JSON only:
{{"needed": "what must be shown, in a few words", "sentences": [numbers of the sentences that decide it, at most 3], "reason": "one short sentence that compares what is needed with what the documents say, without sentence numbers", "verdict": "met, partly, conflict or missing"}}

Requirement: {requirement}

Sentences from the company's documents:
{sentences}
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "needed": {"type": "string"},
        "sentences": {"type": "array", "items": {"type": "integer"}, "maxItems": 3},
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["met", "partly", "conflict", "missing"]},
    },
    "required": ["needed", "sentences", "reason", "verdict"],
}


@dataclass
class Finding:
    verdict: str
    reason: str
    quotes: list[Sentence] = field(default_factory=list)
    warning: str = ""  # added by the date rule, not by the model


# --- Dates --------------------------------------------------------------

_MONTHS = "january february march april may june july august september october november december"
_MONTH = {name[:3]: number for number, name in enumerate(_MONTHS.split(), 1)}
_DATE = re.compile(
    r"\b(\d{1,2})(?:st|nd|rd|th)? (" + "|".join(_MONTHS.split()) + r"|[a-z]{3}) (\d{4})\b"
    r"|\b(\d{4})-(\d{2})-(\d{2})\b|\b(\d{1,2})/(\d{1,2})/(\d{4})\b",
    re.I,
)
_ENDS = re.compile(r"\b(expir\w*|valid (until|to|till)|valid through|renewal date|ends?( on)?|until)\b", re.I)


def find_dates(text: str) -> list[date]:
    """Dates such as 3 March 2027, 2027-03-03 and 03/03/2027 (day first)."""
    dates = []
    for match in _DATE.finditer(text):
        day, month, year, iso_year, iso_month, iso_day, d, m, y = match.groups()
        try:
            if year:
                dates.append(date(int(year), _MONTH[month[:3].lower()], int(day)))
            elif iso_year:
                dates.append(date(int(iso_year), int(iso_month), int(iso_day)))
            else:
                dates.append(date(int(y), int(m), int(d)))
        except (KeyError, ValueError):
            continue  # not a real date
    return dates


def end_date(text: str, header: str = "") -> date | None:
    """The date on which something stops being valid, if the text gives one.

    In a table the words "valid until" are in the header, so the last date of
    the row is used.
    """
    ends = _ENDS.search(text)
    if ends:
        return next(iter(find_dates(text[ends.end() :])), None)
    if _ENDS.search(header):
        return max(find_dates(text), default=None)
    return None


_EXPIRES = re.compile(r"\b(expir\w*|valid (until|to|till|through)|renewal date)\b", re.I)


def find_expiries(sentences: list[Sentence]) -> list[dict]:
    """Every paper in the company's documents that has an end date, earliest first."""
    found = []
    for sentence in sentences:
        if _EXPIRES.search(sentence.text) or _EXPIRES.search(sentence.header):
            if end := end_date(sentence.text, sentence.header):
                found.append({"date": end.isoformat(), **vars(sentence)})
    return sorted(found, key=lambda item: item["date"])


# --- Verdict ------------------------------------------------------------


def judge(
    requirement: Requirement,
    index: EvidenceIndex,
    llm: LanguageModel,
    deadline: date | None = None,
    start: date | None = None,
) -> Finding:
    passages = index.search(requirement.full_text)
    if not passages:
        return Finding("missing", "There are no company documents to check.")

    numbered: list[Sentence] = []
    lines = []
    for passage in passages:
        first = passage.sentences[0]
        lines.append(f"\n{first.file}, {first.section or 'no heading'}:")
        for sentence in passage.sentences:
            numbered.append(sentence)
            lines.append(f"[{len(numbered)}] {sentence.text}")

    reply = read_json(
        llm.generate(
            PROMPT.format(requirement=requirement.full_text, sentences="\n".join(lines).strip()),
            SCHEMA,
        )
    )
    finding = check_reply(reply, numbered, deadline, start)
    check_numbers(finding, requirement.full_text)
    check_age(finding, requirement.full_text, deadline)
    return finding


def check_reply(
    reply, numbered: list[Sentence], deadline: date | None = None, start: date | None = None
) -> Finding:
    """Turn the model's answer into a finding, or into "check by hand" if it cannot be trusted."""
    if not isinstance(reply, dict) or reply.get("verdict") not in ("met", "partly", "conflict", "missing"):
        return Finding("check", "The model did not give a usable answer.")
    verdict = reply["verdict"]
    reason = str(reply.get("reason") or "").strip()
    chosen = reply.get("sentences")
    numbers = [n for n in chosen if isinstance(n, int)] if isinstance(chosen, list) else []
    quotes = [numbered[n - 1] for n in dict.fromkeys(numbers) if 1 <= n <= len(numbered)][:3]

    if verdict == "missing":
        return Finding("missing", reason)
    if not quotes:
        return Finding("check", f"The model said “{VERDICTS[verdict]}” but pointed to no sentence.")
    finding = Finding(verdict, reason, quotes)
    if verdict in ("met", "partly"):
        finding.quotes = with_end_dates(quotes, numbered)
        _apply_dates(finding, deadline, start)
    return finding


def check_numbers(finding: Finding, requirement: str) -> None:
    """The model may not say "Proven" when the numbers do not fit."""
    if finding.verdict != "met" or not finding.quotes:
        return
    proof = " ".join(f"{quote.header} {quote.text}" for quote in finding.quotes)
    result = compare(requirement, proof)
    if result and not result[0]:
        finding.verdict = "check"
        finding.warning = f"The numbers do not fit. Asked: {result[1]}. Found: {result[2]}."


_RECENT = re.compile(
    r"\b(?:(?:last|past|previous)|(?:not|no) (?:be )?(?:older|more) than) (?P<n>\d+|[a-z]+) (?P<unit>month|year)s?\b", re.I
)


_YEARLY = re.compile(r"\b(once a year|(every|each) (year|12 months|twelve months)|yearly|annual(ly)?)\b", re.I)
_LAST_TIME = re.compile(rf"\blast\b[^.;|]{{0,40}}?\b({'|'.join(_MONTHS.split())}) (\d{{4}})\b", re.I)


def too_old(requirement: str, quotes: list[Sentence], deadline: date | None) -> str:
    """What is wrong if something had to happen "in the last 12 months" or "once a year".

    Counted back from the deadline. For a yearly duty the document has to say
    itself that this was the last time, as in "last tested in March 2024".
    """
    if not deadline:
        return ""
    if limit := _RECENT.search(requirement):
        number, unit = limit["n"].lower(), limit["unit"].lower()
        count = int(number) if number.isdigit() else NUMBER_WORDS.get(number)
        dates = [day for quote in quotes for day in find_dates(quote.text) if day <= deadline]
    elif _YEARLY.search(requirement):
        number, unit, count = "a", "year", 1
        last_times = [match for quote in quotes for match in _LAST_TIME.finditer(quote.text)]
        dates = [date(int(year), _MONTH[month[:3].lower()], 28) for month, year in (m.groups() for m in last_times)]
    else:
        return ""
    if not count or not dates:
        return ""
    months = deadline.year * 12 + deadline.month - 1 - count * (12 if unit == "year" else 1)
    latest = max(dates)
    if latest >= date(months // 12, months % 12 + 1, min(deadline.day, 28)):
        return ""
    day = f"{latest:%B %Y}" if number == "a" else f"{latest.day} {latest:%B %Y}"
    return f"{day} is more than {number} {unit}{'' if count == 1 else 's'} before the deadline."


def check_age(finding: Finding, requirement: str, deadline: date | None) -> None:
    if finding.verdict == "met" and (problem := too_old(requirement, finding.quotes, deadline)):
        finding.verdict, finding.warning = "conflict", problem


_REFERS_BACK = re.compile(r"(this|it|these|the (cover|policy|certificate|licence|accreditation))\b", re.I)


def with_end_dates(quotes: list[Sentence], numbered: list[Sentence]) -> list[Sentence]:
    """Add the next sentence if it says when the quoted thing ends: "It is valid until ..."."""
    result = []
    for quote in quotes:
        result.append(quote)
        after = numbered[numbered.index(quote) + 1 :][:1]
        if after and after[0] not in quotes and _REFERS_BACK.match(after[0].text) and end_date(after[0].text):
            result.append(after[0])
    return result


def _apply_dates(finding: Finding, deadline: date | None, start: date | None) -> None:
    """Dates are compared by code, because small models are unreliable at it."""
    ends = [end for quote in finding.quotes if (end := end_date(quote.text, quote.header))]
    if not ends:
        return
    end = min(ends)
    shown = f"{end.day} {end:%B %Y}"
    if deadline and end < deadline:
        finding.verdict = "conflict"
        finding.warning = f"Expires on {shown}, before the deadline."
    elif not deadline and end < date.today():
        finding.verdict = "conflict"
        finding.warning = f"Expired on {shown}."
    elif start and end < start:
        finding.warning = f"Expires on {shown}, before the contract starts. Plan the renewal."
