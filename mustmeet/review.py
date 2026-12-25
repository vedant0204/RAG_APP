"""One review from start to finish: tender and company documents in, matrix out."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone

from mustmeet.answers import draft_answer
from mustmeet.documents import DocumentError, Sentence, read_blocks, read_sentences, safe_file_name
from mustmeet.evidence import Finding, find_dates, find_expiries, judge
from mustmeet.llm import LanguageModel
from mustmeet.quick import NAME, quick_facts, quick_judge, quick_sort
from mustmeet.requirements import BATCH, Requirement, find_candidates, find_facts, find_rest, sort_batch
from mustmeet.search import EvidenceIndex, WordIndex

MAX_SENTENCES = 10_000  # of company documents; limits memory and waiting time


@dataclass
class Review:
    """Everything the screen needs. It is plain data, so it can be saved as JSON."""

    tender: str
    evidence: list[dict]
    model: str
    created: str
    facts: dict[str, str] = field(default_factory=dict)
    requirements: list[dict] = field(default_factory=list)
    rest: list[dict] = field(default_factory=list)  # sentences that were not listed
    expiries: list[dict] = field(default_factory=list)  # company papers with an end date
    dates: dict[str, str] = field(default_factory=dict)  # deadline and start as 2027-02-26
    finished: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Progress:
    message: str
    done: int
    total: int
    review: Review


def _row(item: Requirement) -> dict:
    # "todo" is for bid instructions, "none" for sentences that are left out,
    # "waiting" for requirements that have not been checked yet.
    verdict = {"submit": "todo", "none": "none"}.get(item.kind, "waiting")
    return {**vars(item), "verdict": verdict, "reason": "", "warning": "", "quotes": [], "answer": ""}


def _open(
    tender: tuple[str, bytes], evidence: list[tuple[str, bytes]], model: str
) -> tuple[Review, list, list[Requirement], list[Sentence]]:
    """Read all files. Everything that needs no model is filled in already."""
    name = safe_file_name(tender[0])
    blocks = read_blocks(name, tender[1])
    items = find_candidates(blocks)
    if not items:
        raise DocumentError(f"{name}: no requirements found. Is this the document with the requirements?")

    sentences: list[Sentence] = []
    files = []
    for file_name, content in evidence:
        found = read_sentences(file_name, content)
        sentences += found
        files.append({"name": safe_file_name(file_name), "sentences": len(found)})
    if len(sentences) > MAX_SENTENCES:
        raise DocumentError("Your documents are too long together. Remove some files.")

    review = Review(
        tender=name,
        evidence=files,
        model=model,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        rest=find_rest(blocks, items),
        expiries=find_expiries(sentences),
    )
    return review, blocks, items, sentences


def _set_facts(review: Review, facts: dict[str, str], given: dict[str, str]) -> tuple[date | None, date | None]:
    """Facts from the document. What the person typed in goes first."""
    if given.get("title"):
        facts["title"] = given["title"]
    if given.get("deadline"):
        day = date.fromisoformat(given["deadline"])
        facts["deadline"] = f"{day.day} {day:%B %Y}"
    review.facts = facts
    dates = [next(iter(find_dates(facts[key])), None) for key in ("deadline", "start")]
    review.dates = {key: day.isoformat() if day else "" for key, day in zip(("deadline", "start"), dates)}
    return dates[0], dates[1]


def _set_finding(row: dict, finding: Finding) -> None:
    row.update(
        verdict=finding.verdict,
        reason=finding.reason,
        warning=finding.warning,
        quotes=[asdict(quote) for quote in finding.quotes],
    )


def run_review(
    tender: tuple[str, bytes],
    evidence: list[tuple[str, bytes]],
    llm: LanguageModel,
    make_index=EvidenceIndex,
    answers: bool = True,
    given: dict[str, str] | None = None,
) -> Iterator[Progress]:
    """Yields after every step, so the matrix can fill up while the user watches.

    "given" can hold a title and a deadline (2027-02-26) for a document that does not say them.
    """
    review, blocks, items, sentences = _open(tender, evidence, llm.model)
    total = 1 + -(-len(items) // BATCH) + len(items)
    done = 0
    yield Progress("Reading the tender", done, total, review)

    deadline, start = _set_facts(review, find_facts(blocks, llm), given or {})
    done += 1

    for first in range(0, len(items), BATCH):
        yield Progress("Sorting the requirements", done, total, review)
        batch = items[first : first + BATCH]
        sort_batch(batch, llm)
        review.requirements += [_row(item) for item in batch]
        done += 1

    # Pass-or-fail conditions first: they decide whether to bid at all.
    to_check = [item for item in items if item.kind in ("qualify", "deliver")]
    to_check.sort(key=lambda item: (item.kind != "qualify", not item.mandatory))
    total = done + len(to_check)
    rows = {row["id"]: row for row in review.requirements}
    index = make_index(sentences)
    for item in to_check:
        yield Progress(f"Checking: {item.title}", done, total, review)
        _set_finding(rows[item.id], judge(item, index, llm, deadline, start))
        done += 1

    if answers:
        proven = [row for row in review.requirements if row["verdict"] in ("met", "partly")]
        total = done + len(proven)
        for row in proven:
            yield Progress(f"Drafting the answer: {row['title']}", done, total, review)
            row["answer"] = draft_answer(f"{row['context']} {row['text']}".strip(), row["quotes"], llm)
            done += 1
    review.finished = True
    yield Progress("Done", total, total, review)


def run_quick(tender: tuple[str, bytes], evidence: list[tuple[str, bytes]], given: dict[str, str] | None = None) -> Review:
    """The check without a language model."""
    review, blocks, items, sentences = _open(tender, evidence, NAME)
    deadline, _ = _set_facts(review, quick_facts(blocks), given or {})
    index = WordIndex(sentences)
    for item in items:
        quick_sort(item)
        row = _row(item)
        if item.kind in ("qualify", "deliver"):
            _set_finding(row, quick_judge(item, index, deadline))
        review.requirements.append(row)
    review.finished = True
    return review
