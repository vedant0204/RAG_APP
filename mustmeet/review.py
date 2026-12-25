"""One review from start to finish: tender and company documents in, matrix out."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone

from mustmeet.documents import DocumentError, Sentence, read_blocks, read_sentences, safe_file_name
from mustmeet.evidence import find_dates, judge
from mustmeet.llm import LanguageModel
from mustmeet.requirements import BATCH, Requirement, find_candidates, find_facts, find_rest, sort_batch
from mustmeet.search import EvidenceIndex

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
    return {**vars(item), "verdict": verdict, "reason": "", "warning": "", "quotes": []}


def run_review(
    tender: tuple[str, bytes],
    evidence: list[tuple[str, bytes]],
    llm: LanguageModel,
    make_index=EvidenceIndex,
) -> Iterator[Progress]:
    """Yields after every step, so the matrix can fill up while the user watches."""
    name = safe_file_name(tender[0])
    blocks = read_blocks(name, tender[1])
    items = find_candidates(blocks)
    if not items:
        raise DocumentError(f"{name}: no requirements found. Is this a tender document?")

    sentences: list[Sentence] = []
    files = []
    for file_name, content in evidence:
        found = read_sentences(file_name, content)
        sentences += found
        files.append({"name": safe_file_name(file_name), "sentences": len(found)})
    if len(sentences) > MAX_SENTENCES:
        raise DocumentError("The company documents are too long together. Remove some files.")

    review = Review(
        tender=name,
        evidence=files,
        model=llm.model,
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        rest=find_rest(blocks, items),
    )
    total = 1 + -(-len(items) // BATCH) + len(items)
    done = 0
    yield Progress("Reading the tender", done, total, review)

    review.facts = find_facts(blocks, llm)
    deadline, start = (next(iter(find_dates(review.facts[key])), None) for key in ("deadline", "start"))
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
        finding = judge(item, index, llm, deadline, start)
        rows[item.id].update(
            verdict=finding.verdict,
            reason=finding.reason,
            warning=finding.warning,
            quotes=[asdict(quote) for quote in finding.quotes],
        )
        done += 1
    review.finished = True
    yield Progress("Done", total, total, review)
