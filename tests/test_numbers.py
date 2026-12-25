import pytest

from mustmeet.documents import Sentence
from mustmeet.evidence import Finding, check_numbers
from mustmeet.numbers import compare, find_amounts


@pytest.mark.parametrize(
    "requirement, proof, fits",
    [
        ("Cover of at least £5 million", "Cyber insurance £3 million for each claim", False),
        ("Cover of at least £5 million", "Public liability: £10,000,000", True),
        ("Cover of at least €250k", "We hold € 0.2 million", False),
        ("Report an incident within 24 hours", "We inform customers within two days", False),
        ("Report an incident within 24 hours", "We inform customers within 90 minutes", True),
        ("Reviewed at least every three months", "Reviewed every six months", False),
        ("Reviewed at least once a year", "Reviewed every quarter", True),
        ("Drills at least twice a year", "We hold a drill once a year", False),
        ("A saving of at least 30%", "That is a saving of 42%", True),
        ("Yearly income must be below £500,000", "Income: £93,700", True),
        ("The board has at least five trustees", "The board has six trustees", True),
        ("Deliver within two working days", "We deliver within one working day", True),
        ("The bid must not be longer than 25 pages", "Our bid has 31 pages", False),
    ],
)
def test_clear_cases(requirement, proof, fits):
    assert compare(requirement, proof)[0] is fits


@pytest.mark.parametrize(
    "requirement, proof",
    [
        ("Cover of at least £5 million", "We are insured."),  # nothing to compare
        ("Cover of at least £5 million", "Cover of €10 million"),  # another currency
        ("Fix faults within seven days", "Critical faults within five days, others within 30 days"),  # mixed
        ("At most 48 hours a week and at most 12 hours overtime", "40 hours a week"),  # two limits
        ("Deliver within two working days", "We deliver within one day"),  # not the same kind of day
        ("The contract starts on 1 June 2027", "It started on 1 May 2020"),  # dates are not amounts
    ],
)
def test_the_rules_stay_silent_when_it_is_not_clear(requirement, proof):
    assert compare(requirement, proof) is None


def test_amounts_are_not_counted_twice():
    assert [(a.kind, a.value) for a in find_amounts("£2.5 million, 10% and every two weeks")] == [
        ("money £", 2_500_000),
        ("percent", 10),
        ("interval", 336),
    ]


def test_the_model_may_not_say_proven_against_the_numbers():
    finding = Finding("met", "Fine.", [Sentence("Cyber insurance £3 million", "a.pdf", 1, "")])
    check_numbers(finding, "Cyber insurance of at least £5 million")
    assert finding.verdict == "check" and "£3 million" in finding.warning
    finding = Finding("met", "Fine.", [Sentence("Cyber insurance £6 million", "a.pdf", 1, "")])
    check_numbers(finding, "Cyber insurance of at least £5 million")
    assert finding.verdict == "met"
