import json

import pytest
from conftest import FakeLLM, make_pdf

from mustmeet.documents import DocumentError
from mustmeet.review import run_review
from eval.run import grade

TENDER = make_pdf(
    "Cleaning contract\n\nBids by 26 February 2027\n\n1 Conditions\n\n1.1 The Bidder must have liability insurance.\n\n"
    "1.2 The Supplier should use green products.\n\n1.3 The Council shall pay within 30 days.\n\n1.4 The bid must be signed."
)
COMPANY = [("insurance.txt", "Liability insurance: £10 million. Valid until 1 January 2027.".encode())]


def llm():
    return FakeLLM(
        verdicts={"insurance": {"verdict": "met", "sentences": [1, 2], "reason": "Enough cover."}},
        kinds={"insurance": "qualify", "Council": "none", "signed": "submit"},
        facts={"deadline": "26 February 2027"},
    )


def test_a_full_review(fake_models):
    steps = list(run_review(("tender.pdf", TENDER), COMPANY, llm()))
    review = steps[-1].review.to_dict()
    rows = {row["ref"]: row for row in review["requirements"]}
    assert rows["1.1"]["verdict"] == "conflict"  # the date rule beats the model
    assert "before the bid deadline" in rows["1.1"]["warning"]
    assert rows["1.1"]["quotes"][0]["file"] == "insurance.txt"
    assert rows["1.2"]["verdict"] == "missing" and not rows["1.2"]["mandatory"]
    assert rows["1.3"]["verdict"] == "none"  # still in the data, so it can be put back
    assert rows["1.4"]["verdict"] == "todo"
    assert [r["text"] for r in review["rest"]] == ["Bids by 26 February 2027"]  # shown in its own tab
    assert review["finished"] and steps[-1].done == steps[-1].total
    json.dumps(review)  # plain data


def test_proven_requirements_get_a_draft_answer(fake_models):
    model = llm()
    model.verdicts["green"] = {"verdict": "met", "sentences": [1], "reason": "Yes."}
    model.answer = "We are insured for £10 million."
    review = list(run_review(("tender.pdf", TENDER), COMPANY, model))[-1].review
    answers = {row["ref"]: row["answer"] for row in review.requirements}
    assert answers["1.2"] == "We are insured for £10 million."
    assert answers["1.1"] == answers["1.3"] == ""  # nothing is drafted for a conflict
    assert review.expiries[0]["date"] == "2027-01-01"
    assert review.dates == {"deadline": "2027-02-26", "start": ""}


def test_progress_only_goes_up_and_conditions_are_checked_first(fake_models):
    steps = list(run_review(("tender.pdf", TENDER), COMPANY, llm()))
    assert [s.done for s in steps] == sorted(s.done for s in steps)
    assert all(s.done <= s.total for s in steps)
    checks = [s.message for s in steps if s.message.startswith("Checking")]
    assert checks == ["Checking: Title 1", "Checking: Title 2"]


def test_a_file_without_requirements_is_refused(fake_models):
    with pytest.raises(DocumentError, match="no requirements found"):
        list(run_review(("letter.txt", b"Dear all, the weather is nice."), COMPANY, llm()))


def test_grading_counts_false_proven():
    def row(text, verdict, kind="qualify", quotes=()):
        return {"id": text, "text": text, "context": "", "kind": kind, "mandatory": True, "verdict": verdict, "reason": "", "quotes": [{"text": q} for q in quotes]}

    review = {"requirements": [row("a", "met", quotes=["proof A"]), row("b", "met"), row("c", "none", "none"), row("extra", "met")]}
    gold = {
        "requirements": [
            {"text": "a", "kind": "qualify", "verdict": ["met"], "quote": "Proof A"},
            {"text": "b", "kind": "deliver", "verdict": ["conflict"], "quote": "x"},
            {"text": "c", "kind": "submit"},
            {"text": "zzz", "kind": "submit"},
        ]
    }
    scores = grade(review, gold)
    assert scores["false_proven"] == ["b"]
    assert scores["lost"] == ["zzz", "c"] and scores["found"] == 2
    assert scores["extra"] == ["extra"]
    assert (scores["verdict_right"], scores["judged"], scores["quote_right"], scores["quote_expected"]) == (1, 2, 1, 2)
