from datetime import date

import pytest
from conftest import FakeLLM, WordEmbedder, WordReranker

from mustmeet.documents import Sentence
from mustmeet.evidence import Finding, check_age, check_reply, end_date, find_dates, judge
from mustmeet.requirements import Requirement
from mustmeet.search import EvidenceIndex

DEADLINE, START = date(2027, 2, 26), date(2027, 6, 1)


def sentence(text, header=""):
    return Sentence(text, "doc.pdf", 1, "", header)


def reply(verdict, *numbers):
    return {"verdict": verdict, "sentences": list(numbers), "reason": "Because."}


SENTENCES = [sentence("First."), sentence("Second."), sentence("Third.")]


def test_quotes_are_copied_from_the_file():
    finding = check_reply(reply("met", 2, 2, 3), SENTENCES)
    assert finding.verdict == "met"
    assert finding.quotes == [SENTENCES[1], SENTENCES[2]]


@pytest.mark.parametrize("numbers", [[], [0], [99], ["two"]])
def test_a_verdict_without_a_real_sentence_goes_to_a_person(numbers):
    assert check_reply(reply("met", *numbers), SENTENCES).verdict == "check"


@pytest.mark.parametrize("bad", [None, [], "met", {}, {"verdict": "proven"}, {"verdict": "met", "sentences": 3}])
def test_an_unusable_reply_goes_to_a_person(bad):
    assert check_reply(bad, SENTENCES).verdict == "check"


def test_missing_needs_no_quote():
    finding = check_reply(reply("missing", 1), SENTENCES)
    assert finding.verdict == "missing" and finding.quotes == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Valid until 3 March 2027.", [date(2027, 3, 3)]),
        ("On 2027-03-03 and 04/03/2027", [date(2027, 3, 3), date(2027, 3, 4)]),
        ("1st May 2026", [date(2026, 5, 1)]),
        ("31 February 2027", []),
        ("Page 3 of 2027", []),
    ],
)
def test_find_dates(text, expected):
    assert find_dates(text) == expected


def test_end_date_needs_words_that_mean_an_end():
    assert end_date("The board approved it on 8 September 2026.") is None
    assert end_date("Issued 1 May 2024, expires 1 May 2027.") == date(2027, 5, 1)
    assert end_date("Cyber cover 31 January 2027", header="Cover Valid until") == date(2027, 1, 31)


def test_an_expired_certificate_is_a_conflict_even_if_the_model_says_met():
    row = sentence("Cyber Essentials Plus 31 January 2027", header="Certificate Valid until")
    finding = check_reply(reply("met", 1), [row], DEADLINE, START)
    assert finding.verdict == "conflict"
    assert finding.warning == "Expires on 31 January 2027, before the deadline."


def test_a_certificate_that_ends_before_the_contract_gets_a_warning():
    finding = check_reply(reply("met", 1), [sentence("Valid until 1 April 2027.")], DEADLINE, START)
    assert finding.verdict == "met"
    assert "before the contract starts" in finding.warning


def test_an_end_date_in_the_next_sentence_counts():
    sentences = [sentence("Public liability: £10 million."), sentence("This cover is valid until 28 January 2027.")]
    finding = check_reply(reply("met", 1), sentences, DEADLINE, START)
    assert finding.verdict == "conflict"
    assert finding.quotes == sentences


def test_an_end_date_of_something_else_does_not_count():
    sentences = [sentence("Public liability: £10 million."), sentence("Our lease ends on 28 January 2027.")]
    assert check_reply(reply("met", 1), sentences, DEADLINE, START).verdict == "met"


def test_without_a_deadline_today_is_used():
    finding = check_reply(reply("met", 1), [sentence("Valid until 1 April 2020.")])
    assert finding.verdict == "conflict" and finding.warning == "Expired on 1 April 2020."


def test_the_model_sees_the_right_sentences_with_numbers():
    index = EvidenceIndex(
        [
            Sentence("Our cover is £10 million.", "insurance.pdf", 1, "Cover"),
            Sentence("We bake bread.", "menu.pdf", 1, "Food"),
        ],
        WordEmbedder(),
        WordReranker(),
    )
    llm = FakeLLM({"insurance": reply("met", 1)})
    item = Requirement("R1", "The Bidder must have insurance cover.", "", 1, "", "", "", True)
    finding = judge(item, index, llm)
    assert "[1] Our cover is £10 million." in llm.prompts[0]
    assert finding.quotes[0].file == "insurance.pdf"


def test_no_company_documents():
    item = Requirement("R1", "The Bidder must have cover.", "", 1, "", "", "", True)
    llm = FakeLLM()
    assert judge(item, EvidenceIndex([], WordEmbedder(), WordReranker()), llm).verdict == "missing"
    assert llm.prompts == []


@pytest.mark.parametrize(
    "requirement, text, verdict",
    [
        ("passed an audit in the last 12 months", "Audit on 12 February 2026: passed", "conflict"),
        ("passed an audit in the last 12 months", "Audit on 12 June 2026: passed", "met"),
        ("a test that is not older than two years", "Tested on 3 March 2025", "conflict"),
        ("no breach in the last 24 months", "No breach since we started", "met"),  # no date, no rule
        ("must test the plan at least once a year", "The plan was last tested in March 2024.", "conflict"),
        ("must test the plan at least once a year", "The plan was last tested in June 2026.", "met"),
        ("must test the plan at least once a year", "We test it every year since March 2019.", "met"),
    ],
)
def test_age_is_counted_back_from_the_deadline(requirement, text, verdict):
    finding = Finding("met", "", [Sentence(text, "a.pdf", 1, "")])
    check_age(finding, requirement, date(2027, 4, 16))
    assert finding.verdict == verdict
    assert bool(finding.warning) == (verdict == "conflict")
