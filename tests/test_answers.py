import pytest
from conftest import FakeLLM

from mustmeet.answers import draft_answer

QUOTES = [{"text": "Public liability: £10,000,000 until 30 June 2028.", "header": ""}]


@pytest.mark.parametrize(
    "answer, kept",
    [
        ("We hold public liability cover of £10,000,000 until 30 June 2028.", True),
        ("We hold public liability cover of £10000000.", True),
        ("We hold public liability cover of £12,000,000.", False),  # a number that is in no quote
        ("We have had this cover for 5 years.", False),
        ("   ", False),
    ],
)
def test_a_draft_may_only_use_numbers_from_the_quotes(answer, kept):
    draft = draft_answer("Cover of at least £5 million", QUOTES, FakeLLM(answer=answer))
    assert draft == (answer if kept else "")


def test_a_broken_reply_gives_no_draft():
    class Broken:
        def generate(self, prompt, schema=None):
            return "I cannot do that"

    assert draft_answer("x", QUOTES, Broken()) == ""
