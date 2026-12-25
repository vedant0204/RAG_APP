"""Finding the requirements in a tender.

Two steps. Rules find every sentence that could be a requirement, because a
missed requirement is the expensive mistake and rules never get tired on page
40. The language model then sorts them: what the bidder must prove, deliver or
hand in, and what is not a requirement for the bidder at all.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace

from mustmeet.documents import Block, split_sentences
from mustmeet.llm import LanguageModel, read_json

BATCH = 8  # sentences per call to the model

KINDS = {
    "qualify": "what the company must already be, have, hold or have done",
    "deliver": "what the company must do, provide or achieve during the contract",
    "submit": "what the company must write, attach, sign or send with its bid",
    "none": "not something the bidder must do: background, or a duty of the buyer",
}

_OBLIGATION = re.compile(
    r"\b(must|shall|should|mandatory|requires?|required to|(is|are|will be) required|needs? to"
    r"|ha(s|ve) to|comply|complies|compliance|reject(ed|ion)|disqualif\w+|excluded"
    r"|may only|undertakes?|eligib\w+|participation|will not be (considered|accepted|evaluated)"
    r"|(is|are) expected to|expects?|minimum|maximum(?! \d+ points)|at least|no later than|desirable|preferabl[ey]"
    r"|advantageous|(supplier|contractor|bidder|tenderer|provider|applicant|company)s? (will|may not))\b",
    re.I,
)
_STRICT = re.compile(r"\b(must|shall|mandatory)\b", re.I)
_SOFT = re.compile(
    r"\b(should|desirable|preferabl[ey]|preferred|advantageous|an advantage|nice to have|optional"
    r"|ideally|encouraged|welcome)\b",
    re.I,
)
# Questionnaires ask instead of demanding: "Do you encrypt stored data?"
_ASKS_YOU = re.compile(
    r"^(please (describe|provide|confirm|explain|list|state|attach|give|specify)\b.*"
    r"|(do|does|did|are|is|have|has|can|will|which|what|how|when|where|who)\b.*\b(you|your)\b.*\?)$",
    re.I,
)
_NUMBER_CELL = re.compile(r"[A-Z]{0,5}[-. ]?\d{1,4}([.-]\d{1,3})*[a-z]?\.?", re.I)
# A line inside a list that only groups its items, such as "Part A: signed documents:"
_LABEL = re.compile(r"(part|section|lot|annex|envelope|for)\b", re.I)


@dataclass
class Requirement:
    id: str
    text: str  # the exact words of the tender
    context: str  # the line that introduces a list, if any
    page: int | None
    section: str
    chapter: str
    ref: str  # clause number in the tender, if it has one
    mandatory: bool
    kind: str = "deliver"
    title: str = ""

    @property
    def full_text(self) -> str:
        return f"{self.context} {self.text}".strip()


def _is_mandatory(text: str, context: str) -> bool:
    """The sentence's own words decide; a list item without any follows its introduction."""
    for part in (text, context):
        if _STRICT.search(part):
            return True
        if _SOFT.search(part):
            return False
    return True


def _merge_sub_bullets(blocks: list[Block]) -> list[Block]:
    """Join the points of an inner list to the point that introduces them."""
    merged: list[Block] = []
    parent: Block | None = None
    for block in blocks:
        if block.kind != "bullet":
            parent = None
        elif parent and block.marker != parent.marker:
            parent.text += f" {block.text}"
            continue
        elif block.text.rstrip().endswith(":"):
            parent = block = Block(**vars(block))
        else:
            parent = None
        merged.append(block)
    return merged


def _cells(block: Block) -> list[Block]:
    """The cells of a table row, each with the number from the first cell."""
    cells = block.text.split(" | ")
    ref = cells.pop(0) if _NUMBER_CELL.fullmatch(cells[0]) else block.ref
    return [replace(block, text=cell, ref=ref) for cell in cells]


def _asks(sentence: str, in_table: bool) -> bool:
    if _OBLIGATION.search(sentence) or _ASKS_YOU.match(sentence):
        return True
    return in_table and "?" in sentence


def find_candidates(blocks: list[Block]) -> list[Requirement]:
    """Every sentence that could be a requirement, found with rules only."""
    found: list[Requirement] = []
    lead_in = ""

    def add(block: Block, text: str, context: str = "") -> None:
        found.append(
            Requirement(
                id=f"R{len(found) + 1}",
                text=text,
                context=context,
                page=block.page,
                section=block.section,
                chapter=block.chapter,
                ref=block.ref,
                mandatory=_is_mandatory(text, context),
            )
        )

    after_lead_in = False  # is this the first thing below the introduction?
    for block in _merge_sub_bullets(blocks):
        if block.kind == "heading":
            lead_in = ""
            continue
        if " | " in block.text:
            lead_in, after_lead_in = "", False
            for cell in _cells(block):
                # "How often do you test? Please describe it." is one question.
                whole = "?" in cell.text and not _OBLIGATION.search(cell.text)
                for sentence in [cell.text] if whole else split_sentences(cell.text):
                    if len(sentence.split()) > 3 and _asks(sentence, in_table=True):
                        add(cell, sentence)
            continue
        in_list = block.kind == "bullet" or block.ref.isdigit() or after_lead_in
        after_lead_in = False
        sentences = split_sentences(block.text)
        introduces_list = block.kind != "bullet" and sentences[-1].endswith(":")
        if introduces_list:
            intro = sentences.pop()
            if _OBLIGATION.search(intro) or _SOFT.search(intro):
                lead_in, after_lead_in, in_list = intro, True, False
            elif not lead_in or not in_list and not _LABEL.match(intro):
                lead_in = ""
        elif not in_list:
            lead_in = ""

        if in_list and lead_in and not introduces_list:
            add(block, block.text, lead_in)
        else:
            for sentence in [block.text] if block.kind == "bullet" else sentences:
                if _asks(sentence, in_table=False):
                    add(block, sentence)
    return found


def find_rest(blocks: list[Block], listed: list[Requirement]) -> list[dict]:
    """Every sentence that find_candidates did not pick, so that a person can check for a miss."""
    rest = []
    after = ""  # the last listed requirement before this sentence
    position = 0
    for block in blocks:
        if block.kind == "heading":
            continue
        parts = _cells(block) if " | " in block.text else [block]
        for sentence in (sentence for part in parts for sentence in split_sentences(part.text)):
            here = next(
                (i for i in range(position, len(listed)) if sentence in listed[i].full_text),
                None,
            )
            if here is not None:
                position, after = here, listed[here].id
            elif len(sentence.split()) > 3:
                rest.append(
                    {
                        "id": f"S{len(rest) + 1}",
                        "text": sentence,
                        "page": block.page,
                        "section": block.section,
                        "chapter": block.chapter,
                        "ref": block.ref,
                        "after": after,
                    }
                )
    return rest


SORT_PROMPT = """You read a tender for a company that wants to bid. Sort each numbered text into one kind:

- "qualify": the company must already be, have, hold or have done this before it bids. Examples: insurance, certificates, turnover, past contracts, qualified staff.
- "deliver": the company must do, provide or achieve this during the contract. Examples: opening hours, response times, reports, security measures, training.
- "submit": an instruction for the bid itself. Examples: forms to sign, page limits, documents to attach, deadline, language of the bid.
- "none": not about the bidder. Examples: something the buyer itself does, pays, approves or may do, background, how bids are scored.

A wish with "should" or "desirable" is a requirement too, so it is never "none".

Also write a short title of 3 to 7 words that names the subject and keeps numbers.

Reply with JSON only:
{{"items": [{{"number": 1, "kind": "qualify", "title": "Public liability insurance of £5 million"}}]}}

Texts:
{texts}
"""

SORT_SCHEMA = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "number": {"type": "integer"},
                    "kind": {"type": "string", "enum": list(KINDS)},
                    "title": {"type": "string"},
                },
                "required": ["number", "kind", "title"],
            },
        }
    },
    "required": ["items"],
}


_SUBJECT = re.compile(
    r"^(the |each |every )?(\w+ )?(supplier|bidder|tenderer|applicant|contractor|provider|caterer|vendor|consultant)s? "
    r"(must|shall|should) (?P<negative>not )?",
    re.I,
)


def short_title(text: str) -> str:
    """A title without a model: "The Supplier must hold a valid ISO 27001 ..." gives "Hold a valid ISO 27001 ..."."""
    if subject := _SUBJECT.match(text):
        text = ("do not " if subject["negative"] else "") + text[subject.end() :]
    words = text.split()
    title = " ".join(words[:10]).rstrip(",;:. ")
    return title[:1].upper() + title[1:] + ("…" if len(words) > 10 else "")


def sort_batch(batch: list[Requirement], llm: LanguageModel) -> None:
    """Fill in `kind` and `title`. A sentence the model skips stays in the list."""
    texts = "\n".join(
        f"{number}. [{item.section or 'no heading'}] {item.full_text}"
        for number, item in enumerate(batch, 1)
    )
    reply = read_json(llm.generate(SORT_PROMPT.format(texts=texts), SORT_SCHEMA))
    items = reply.get("items") if isinstance(reply, dict) else None
    for item in batch:
        item.title = short_title(item.text)
    for row in items if isinstance(items, list) else []:
        if not isinstance(row, dict):
            continue
        number, kind, title = row.get("number"), row.get("kind"), row.get("title")
        if isinstance(number, int) and 1 <= number <= len(batch) and kind in KINDS:
            item = batch[number - 1]
            item.kind = kind
            if isinstance(title, str) and title.strip():
                # Small models sometimes repeat the number of the text.
                item.title = re.sub(r"^\d+\. ", "", title.strip()).rstrip(".")[:90]
    # Sometimes they give the whole batch one title. That helps nobody.
    titles = Counter(item.title.lower() for item in batch)
    for item in batch:
        if titles[item.title.lower()] > 1:
            item.title = short_title(item.text)


# --- Key facts ----------------------------------------------------------

FACTS_PROMPT = """Copy these facts from the start of a tender. Copy the exact words. Use "" if a fact is not in the text.

- "title": the name of the contract
- "buyer": the organisation that is buying
- "reference": the tender's reference number
- "deadline": the last date for sending a bid
- "start": the date the contract starts
- "value": the value of the contract

Reply with JSON only:
{{"title": "", "buyer": "", "reference": "", "deadline": "", "start": "", "value": ""}}

Text:
{text}
"""

FACTS = ["title", "buyer", "reference", "deadline", "start", "value"]
FACTS_SCHEMA = {
    "type": "object",
    "properties": {name: {"type": "string"} for name in FACTS},
    "required": FACTS,
}


def _squash(text: str) -> str:
    return re.sub(r"\W+", "", text).lower()


def find_facts(blocks: list[Block], llm: LanguageModel) -> dict[str, str]:
    """Title, buyer, deadline and so on. A fact that is not in the text word for word is dropped."""
    text = "\n".join(block.text for block in blocks)[:5000]
    reply = read_json(llm.generate(FACTS_PROMPT.format(text=text), FACTS_SCHEMA))
    facts = dict.fromkeys(FACTS, "")
    source = _squash(text)
    for name in FACTS:
        value = reply.get(name) if isinstance(reply, dict) else None
        if isinstance(value, str) and value.strip() and _squash(value) in source:
            facts[name] = value.strip()
    return facts
