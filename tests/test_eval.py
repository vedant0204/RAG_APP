import json
import sys
from pathlib import Path

import pytest

EVAL = Path(__file__).parent.parent / "eval"
sys.path.insert(0, str(EVAL))

from run import evidence_rank, is_correct  # noqa: E402

from rag_logic import load_document  # noqa: E402

FACT = {"answer": [r"\b25\b"]}
UNANSWERABLE = {"answerable": False}


@pytest.mark.parametrize(
    "question, reply, correct",
    [
        (FACT, "It is 25 MB.", True),
        (FACT, "It is 25 MB. The context does not specify any other limit.", True),
        (FACT, "It is 30 MB.", False),
        (FACT, "The context does not say whether it is 25 MB.", False),
        (UNANSWERABLE, "I don’t know.", True),
        (UNANSWERABLE, "It is 25 MB.", False),
    ],
)
def test_grading(question, reply, correct):
    assert is_correct(question, reply) is correct


@pytest.mark.parametrize("name", ["questions.json", "tuning_questions.json"])
def test_every_answerable_question_has_its_evidence_in_the_named_file(name):
    for question in json.loads((EVAL / name).read_text()):
        if question.get("answerable", True):
            path = EVAL / "documents" / question["file"]
            docs = load_document(path.name, path.read_bytes())
            assert evidence_rank(question, docs), question["id"]


def test_tuning_and_test_questions_do_not_overlap():
    tests, tuning = (
        {q["question"] for q in json.loads((EVAL / name).read_text())}
        for name in ("questions.json", "tuning_questions.json")
    )
    assert not tests & tuning
