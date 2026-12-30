"""The quick check: no language model, only rules and word search.

It lists the requirements, shows sentences that may prove them, compares numbers
and finds papers that expire too early. It never says "Proven", because matching
words are not proof. It takes seconds and runs in the browser.
"""

import re
from datetime import date

from mustmeet.documents import Block
from mustmeet.evidence import Finding, end_date, too_old, with_end_dates
from mustmeet.numbers import compare
from mustmeet.requirements import FACTS, Requirement, short_title
from mustmeet.search import WordIndex

NAME = "Quick check, no AI"

_BUYER = r"the (council|university|bank|foundation|authority|agency|commission|client|customer|buyer|purchaser|school|trust|ministry|department|contracting authority)"
_BUYER_ACTS = re.compile(rf"^({_BUYER}|we|you) (will|shall|must|may|does not|do not|can|reserves?)\b", re.I)
_SEND = re.compile(
    r"\b(submit|submitted|submission|attach|include|enclose|signed|sent|send its|send the completed|form of|annex"
    r"|pages|questions must|tenders? must|bids? must|proposals? must|applications? must|cover letter)\b",
    re.I,
)
_GATE = re.compile(
    r"\b(conditions? (of|for|before)|eligib|qualif|selection|participation|who can apply|minimum|capacity|exclusion|standing"
    r"|experience|insurance|certificat)",
    re.I,
)
_SEND_SECTION = re.compile(r"\b(how to (bid|apply)|sending|submi|what to send|proof|application)", re.I)

_FACTS = {
    "buyer": r"(buyer|issued by|funder|contracting authority|client|customer|purchaser)",
    "reference": r"(reference( number)?|tender number|call number|document|ref\.?)",
    "deadline": r"(bids must arrive by|closing date|deadline|answers due by|due by|submission date|.*\bdue by)",
    "start": r"(contract start|start of the contract|planned start|projects start on|start date|valid from)",
    "value": r"(estimated value|contract value|budget|grants|value)",
}


def quick_facts(blocks: list[Block]) -> dict[str, str]:
    """Facts from the table or list at the start of a tender, such as "Closing date 15 March 2027"."""
    facts = dict.fromkeys(FACTS, "")
    first = next((i for i, block in enumerate(blocks) if block.kind == "heading"), None)
    if first is not None:
        facts["title"] = blocks[first].text
        after = blocks[first + 1].text if first + 1 < len(blocks) else ""
        # The title went on in the next line, or it is only "Invitation to Tender".
        label = any(re.match(rf"{pattern}\b", after, re.I) for pattern in _FACTS.values())
        if after and len(after) < 80 and not re.search(r"[|:]|\.$", after) and not label:
            facts["title"] += f" {after}" if after[0].islower() else f": {after}"
    for block in blocks[:40]:
        text = block.text.replace(" | ", " ")
        if "?" in text or "....." in text:  # a table of contents
            continue
        for name, label in _FACTS.items():
            match = re.match(rf"{label}:?\s+(?=\S)", text, re.I)
            if match and not facts[name] and len(text) < 120:
                facts[name] = text[match.end() :].strip()
    return facts


def quick_sort(item: Requirement) -> None:
    """Fill in kind and title with rules."""
    item.title = short_title(item.text)
    place = f"{item.chapter} {item.section}"
    if _BUYER_ACTS.match(item.text):
        item.kind = "none"
    elif _SEND_SECTION.search(place) or _SEND.search(item.full_text):
        item.kind = "submit"
    elif _GATE.search(place):
        item.kind = "qualify"
    else:
        item.kind = "deliver"


def quick_judge(item: Requirement, index: WordIndex, deadline: date | None) -> Finding:
    """Sentences to look at. Only dates and numbers are judged, because they need no understanding."""
    quotes = index.best_sentences(item.full_text)
    if not quotes:
        return Finding("check", "No sentence in your documents uses the same words.")
    best = quotes[0]
    number = compare(item.full_text, f"{best.header} {best.text}")
    ends = [end for quote in with_end_dates([best], index.sentences) if (end := end_date(quote.text, quote.header))]
    finding = Finding("check", "These sentences use the same words. Read them and set the status.", quotes)
    if number:
        fits, asked, found = number
        if fits:
            finding.reason = f"The numbers fit (asked: {asked}, found: {found}). Read the sentence and set the status."
        else:
            finding.verdict = "conflict"
            finding.warning = f"Asked: {asked}. Found: {found}."
            finding.reason = "Check that this is the right sentence."
    if old := too_old(item.full_text, [best], deadline):
        finding.verdict, finding.warning = "conflict", old
        finding.reason = "Check that this is the right sentence."
    if ends and deadline and min(ends) < deadline:
        finding.verdict = "conflict"
        finding.warning = f"Expires on {min(ends).day} {min(ends):%B %Y}, before the deadline."
        finding.reason = "Check that this is the paper that is asked for."
    return finding
